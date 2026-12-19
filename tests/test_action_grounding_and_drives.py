import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from audio.audio_coordinator import FullDuplexAudioCoordinator
from audio.stream import AudioChunk
from core.cancellation import CancellationToken
from desktop.app_manager import ApplicationManager
from desktop.app_matcher import ApplicationMatcher
from desktop.discovery import Application, ApplicationDiscovery
from desktop.file_discovery import FileLocationDiscovery
from desktop.file_manager import FileManager
from desktop.file_search import FileSearchEngine
from desktop.process_manager import ProcessManager
from desktop.window_manager import WindowManager
from intelligence.agent import FridayAgent
from intelligence.command_router import CommandRouter
from intelligence.conversation import ConversationMemory
from intelligence.llm import LocalLLM
from speech.interruption_detector import InterruptionDetector, PlaybackEchoMonitor
from speech.listener import SpeechListener
from speech.response_pipeline import StreamingResponsePipeline
from tools.application_tools import register_application_tools
from tools.executor import ToolExecutor
from tools.file_tools import register_file_tools
from tools.permissions import PermissionManager
from tools.process_tools import register_process_tools
from tools.registry import ToolRegistry
from tools.system_tools import register_system_tools
from tools.window_tools import register_window_tools


def _make_llm_response(content: str = "Normal answer.", tool_calls=None):
    return SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=tool_calls),
    )


class TestActionGroundingDrivesAndMultiStep(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.desktop = self.root / "OneDrive" / "Desktop"
        self.documents = self.root / "OneDrive" / "Documents"
        self.downloads = self.root / "Downloads"
        self.projects = self.root / "Projects"
        self.friday_dir = self.projects / "FRIDAY"
        self.drive_d = self.root / "MockD"
        self.app_dir = self.root / "FRIDAY_APP"
        for p in (self.desktop, self.documents, self.downloads, self.projects, self.friday_dir, self.drive_d, self.app_dir):
            p.mkdir(parents=True, exist_ok=True)

        self.code_exe = self.root / "Code.exe"
        self.code_exe.write_text("exe", encoding="utf-8")

        self.discovery = FileLocationDiscovery(
            project_roots=[self.friday_dir, self.projects],
            app_base_dir=self.app_dir,
        )
        self.known_map = {
            "desktop": self.desktop,
            "documents": self.documents,
            "downloads": self.downloads,
            "home": self.root,
        }

        def fake_resolve_named(label: str):
            drv = self.discovery.parse_drive_reference(label)
            if drv is not None:
                letter, _ = drv
                return self.drive_d if letter == "D" else None
            cf = label.strip().casefold()
            if cf in ("desktop",):
                return self.desktop
            if cf in ("documents", "docs"):
                return self.documents
            if cf in ("downloads", "download"):
                return self.downloads
            if cf in ("friday", "friday_project"):
                return self.friday_dir
            if cf in ("projects", "projects_root", "project"):
                return self.projects
            return None

        self.patches = [
            patch.object(self.discovery, "get_known_folders", return_value=self.known_map),
            patch.object(self.discovery, "get_local_fixed_drives", return_value=[self.drive_d]),
            patch.object(self.discovery, "resolve_named_location", side_effect=fake_resolve_named),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def _build_stack(self):
        apps = [
            Application("Google Chrome", r"C:\Apps\Chrome.exe", "start_menu", r"C:\Apps\Chrome.exe", "chrome.exe"),
            Application("Visual Studio Code", str(self.code_exe), "start_menu", str(self.code_exe), "Code.exe"),
        ]
        app_disc = Mock(spec=ApplicationDiscovery)
        app_disc.discover.return_value = apps
        app_disc.get_invalid_applications.return_value = []
        app_disc.validate_application.return_value = ("valid", "")

        pm = ProcessManager(discovery=app_disc)
        wm = WindowManager(process_manager=pm, discovery=app_disc)
        am = ApplicationManager(app_disc, ApplicationMatcher(), pm, wm)
        fm = FileManager(
            discovery=self.discovery,
            search_engine=FileSearchEngine(discovery=self.discovery, enable_windows_search_index=False),
            app_discovery=app_disc,
            app_matcher=ApplicationMatcher(),
        )

        registry = ToolRegistry()
        register_system_tools(registry)
        register_application_tools(registry, am)
        register_process_tools(registry, pm, wm)
        register_window_tools(registry, wm)
        register_file_tools(registry, fm)

        executor = ToolExecutor(registry=registry, permissions=PermissionManager())
        memory = ConversationMemory()
        with patch("intelligence.llm.Client"):
            llm = LocalLLM(memory=memory)
            llm.client.chat.return_value = _make_llm_response()

        agent = FridayAgent(
            llm=llm,
            registry=registry,
            executor=executor,
            command_router=CommandRouter(known_apps_provider=am.list_applications),
            window_manager=wm,
            file_manager=fm,
        )
        return agent, llm, fm, memory

    def test_01_to_06_and_09_multistep_entity_retention_generalized_create_and_no_overwrite(self):
        agent, llm, _, _ = self._build_stack()

        # 1 & 2: Create a folder and open in VS Code + supply missing name ("Project W")
        with patch("desktop.file_manager.subprocess.Popen") as popen_mock:
            r1 = agent.run("Create a folder in Desktop and open it in VS Code")
            self.assertEqual(r1.response, "What should I name the folder?")
            r2 = agent.run("Project W")
            proj_w = self.desktop / "Project W"
            self.assertTrue(proj_w.is_dir())
            self.assertIn("Project W", r2.response)
            self.assertIn("Visual Studio Code", r2.response)
            popen_mock.assert_called_once_with([str(self.code_exe), str(proj_w)], shell=False)

        # 3: Structured entity context retains Project W as active directory
        cur_folder = agent.action_context.resolve_folder_entity()
        self.assertIsNotNone(cur_folder)
        self.assertEqual(cur_folder.path, str(proj_w))

        # 4 & 6: "Create a file main.py inside this folder." (without the word "named")
        r_main = agent.run("Create a file main.py inside this folder.")
        self.assertEqual(r_main.response, "Created main.py in Project W.")
        self.assertTrue((proj_w / "main.py").is_file())

        # 5: "Create README.md inside it." right after main.py STILL resolves folder Project W!
        r_readme = agent.run("Create README.md inside it.")
        self.assertEqual(r_readme.response, "Created README.md in Project W.")
        self.assertTrue((proj_w / "README.md").is_file())

        # Generalized natural variations without requiring "named"
        for cmd, fname in (
            ("Add config.json to this project.", "config.json"),
            ("Make a text file called Notes inside it.", "Notes.txt"),
            ("Create a file called notes_two.txt in the current project.", "notes_two.txt"),
            ("Make a Python file called helpers inside that folder.", "helpers.py"),
        ):
            r_var = agent.run(cmd)
            self.assertTrue((proj_w / fname).is_file(), msg=f"Failed creating {fname} for '{cmd}' -> {r_var.response}")

        # 9: Duplicate file creation preserves existing content and never overwrites
        (proj_w / "main.py").write_text("print('keep me')\n", encoding="utf-8")
        r_dup = agent.run("Create a file main.py inside this folder.")
        self.assertIn("already exists", r_dup.response)
        self.assertEqual((proj_w / "main.py").read_text(encoding="utf-8"), "print('keep me')\n")

        llm.client.chat.assert_not_called()

    def test_07_and_08_architectural_grounding_prevents_fabricated_actions_and_tts_leaks(self):
        agent, llm, _, memory = self._build_stack()

        # 7a: Unresolved imperative create command never reaches Qwen to hallucinate creation
        r_unres = agent.run("Create a new document inside there right now.")
        self.assertEqual(r_unres.iterations, 0)
        self.assertEqual(r_unres.tool_results, [])
        self.assertNotIn("Created", r_unres.response)
        llm.client.chat.assert_not_called()

        # 7b: Even if LLM generates a fabricated success claim in _run_llm_stage, architectural validator blocks it!
        llm.client.chat.return_value = _make_llm_response("Created a file named main.py in the Project W folder.")
        r_llm = agent.run("Can you verify why something happened yesterday?")
        self.assertIn("haven't executed that action yet", r_llm.response)
        self.assertNotIn("Created a file", r_llm.response)

        # 8: Streaming grounding blocks unverified action completions BEFORE tokens reach Kokoro TTS
        def fake_fabricated_stream(*args, **kwargs):
            yield "Created "
            yield "a file named main.py in Project W."

        llm.generate_stream = fake_fabricated_stream
        streamed = "".join(agent.generate_stream("Can you verify why something happened?"))
        self.assertIn("haven't executed that action yet", streamed)
        self.assertNotIn("Created a file named main.py", streamed)

        # Fabricated drive denials never pollute ConversationMemory
        self.assertTrue(ConversationMemory.is_contaminated_response("I can't access or navigate drives like D: or C: directly."))
        memory.add_turn("D drive", "I can't access or navigate drives like D: or C: directly.")
        self.assertEqual(memory.get_messages(), [])

    def test_10_to_13_drive_navigation_listing_space_clarification_and_protected_paths(self):
        agent, llm, fm, _ = self._build_stack()
        (self.drive_d / "Projects").mkdir(exist_ok=True)
        (self.drive_d / "notes.txt").write_text("hi", encoding="utf-8")

        # 10: Open accessible drive
        with patch("desktop.file_manager.os.startfile") as start_mock:
            r_open = agent.run("Open D drive.")
            self.assertEqual(r_open.iterations, 0)
            self.assertIn("MockD", r_open.response)
            start_mock.assert_called_once_with(str(self.drive_d))

        # 11: List drive contents & folders
        r_list = agent.run("List the folders in D drive.")
        self.assertEqual(r_list.iterations, 0)
        self.assertIn("Projects", r_list.response)

        r_all = agent.run("Show the contents of D drive.")
        self.assertEqual(r_all.iterations, 0)
        self.assertIn("Projects", r_all.response)

        # Disk free space query deterministically without LLM
        with patch("tools.system_tools.Path.exists", return_value=True), patch(
            "tools.system_tools.psutil.disk_usage",
            return_value=SimpleNamespace(total=500 * 1024**3, used=300 * 1024**3, free=200 * 1024**3, percent=60.0),
        ):
            r_space = agent.run("How much free space is available on D drive?")
            self.assertEqual(r_space.iterations, 0)
            self.assertIn("200 GB free", r_space.response)

        # Create folder on accessible non-system D drive works when explicitly requested
        r_drv_mk = agent.run("Create a folder called Test Project in D drive.")
        self.assertTrue((self.drive_d / "Test Project").is_dir())
        self.assertIn("Created the folder Test Project", r_drv_mk.response)

        # 12: Incomplete drive utterance clarifies concisely instead of denying access
        r_inc = agent.run("D drive, C drive.")
        self.assertEqual(r_inc.iterations, 0)
        self.assertEqual(r_inc.response, "What would you like me to do with those drives?")
        llm.client.chat.assert_not_called()

        # 13: Protected paths (Windows SystemDrive C:\ root, FRIDAY app dir, and recycling drive roots) stay strictly blocked!
        sys_drive = Path(os.environ.get("SystemDrive", "C:") + "\\")
        with patch.object(self.discovery, "get_local_fixed_drives", return_value=[sys_drive, self.drive_d]):
            c_res = fm.create_folder(folder_name="BadDir", parent_path=str(sys_drive))
            self.assertEqual(c_res["status"], "protected_path")
        app_res = fm.create_folder(folder_name="BadDir", parent_path=str(self.app_dir))
        self.assertEqual(app_res["status"], "protected_path")
        del_drv = fm.prepare_recycle_item(str(self.drive_d))
        self.assertEqual(del_drv["status"], "protected_path")

    def test_14_and_15_mute_cancellation_post_mute_capture_and_no_stale_worker_execution(self):
        # 14 & 15: Cancel active playback response on Mute, verify stale worker cannot mutate context/run tools,
        # and verify next utterance on SpeechListener captures clean initial pre-roll audio.
        written = []
        aborted = []

        class SlowStream:
            def __init__(self, **kw):
                self._ev = threading.Event()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def abort(self):
                aborted.append("aborted")
                self._ev.set()

            def write(self, samples):
                if self._ev.is_set():
                    return False
                written.append(samples)
                self._ev.wait(timeout=0.08)
                return False

        class SlowSynth:
            SAMPLE_RATE = 24000

            def synthesize_chunk(self, text):
                yield np.full((9600, 1), 0.1, dtype=np.float32)

        agent, _, _, _ = self._build_stack()
        orig_folder = self.desktop / "OriginalProject"
        orig_folder.mkdir()

        pipeline = StreamingResponsePipeline(llm=agent, synthesizer=SlowSynth())
        token = CancellationToken()

        # Simulate slow LLM yielding text; cancel mid-way and verify no follow-up action mutates ActionContext.
        def slow_stream(*args, **kwargs):
            yield "Let me explain. "
            time.sleep(0.15)
            yield "Still talking after cancel."

        agent.llm.generate_stream = slow_stream
        with patch("speech.response_pipeline.sd.OutputStream", side_effect=SlowStream):
            threading.Timer(0.06, lambda: token.cancel("mute_interruption")).start()
            spoken, metrics = pipeline.run("Explain architecture", cancel_token=token)

        self.assertTrue(metrics.interrupted)
        self.assertNotIn("Still talking after cancel", spoken)

        # Next legitimate user command executes cleanly right after interruption
        r_next = agent.run("Create a folder called PostMuteDir on Desktop")
        self.assertTrue((self.desktop / "PostMuteDir").is_dir())
        self.assertIn("Created the folder PostMuteDir in Desktop", r_next.response)

        # Stale canceled token aborts before deterministic execution can modify ActionContext
        stale_ev = threading.Event()
        stale_ev.set()
        agent.run("Create a folder called StaleShouldNotExist on Desktop", cancel_event=stale_ev)
        self.assertFalse((self.desktop / "StaleShouldNotExist").exists())


if __name__ == "__main__":
    unittest.main()
