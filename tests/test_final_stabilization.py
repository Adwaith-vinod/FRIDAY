import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from core.cancellation import CancellationToken
from core.session import ConversationSession, ExecutionState
from desktop.discovery import Application, ApplicationDiscovery
from desktop.app_manager import ApplicationManager
from desktop.app_matcher import ApplicationMatcher
from desktop.file_discovery import FileLocationDiscovery
from desktop.file_manager import FileManager
from desktop.file_search import FileSearchEngine
from desktop.process_manager import ProcessManager
from desktop.window_manager import WindowManager
from intelligence.agent import FridayAgent
from intelligence.command_router import CommandRouter
from intelligence.context_manager import ContextBudgetManager
from intelligence.conversation import ConversationMemory
from intelligence.llm import LocalLLM
from speech.interruption_detector import InterruptionDetector, PlaybackEchoMonitor
from speech.response_pipeline import StreamingResponsePipeline
from tools.application_tools import register_application_tools
from tools.executor import ToolExecutor
from tools.file_tools import register_file_tools
from tools.permissions import PermissionManager
from tools.process_tools import register_process_tools
from tools.registry import ToolRegistry
from tools.system_tools import register_system_tools
from tools.window_tools import register_window_tools


def _make_llm_response(content: str = "Machine learning uses data to improve predictions.", tool_calls=None):
    return SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=tool_calls),
    )


class TestFinalStabilization(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.desktop = self.root / "OneDrive" / "Desktop"
        self.documents = self.root / "OneDrive" / "Documents"
        self.downloads = self.root / "Downloads"
        self.projects = self.root / "Projects"
        self.friday_dir = self.projects / "FRIDAY"
        for p in (self.desktop, self.documents, self.downloads, self.projects, self.friday_dir):
            p.mkdir(parents=True, exist_ok=True)

        self.discovery = FileLocationDiscovery(
            project_roots=[self.friday_dir, self.projects],
            app_base_dir=self.root / "FRIDAY_APP",
        )
        self.known_map = {
            "desktop": self.desktop,
            "documents": self.documents,
            "downloads": self.downloads,
            "home": self.root,
        }
        self.patch_known = patch.object(self.discovery, "get_known_folders", return_value=self.known_map)
        self.patch_drives = patch.object(self.discovery, "get_local_fixed_drives", return_value=[self.root])
        self.patch_known.start()
        self.patch_drives.start()

    def tearDown(self):
        self.patch_drives.stop()
        self.patch_known.stop()
        self.tmp.cleanup()

    def _build_stack(self):
        self.code_exe = self.root / "Code.exe"
        self.code_exe.write_text("exe", encoding="utf-8")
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
        return agent, llm, fm, memory, registry

    def test_multi_step_task_execution_slot_filling_and_dependency_failure_guard(self):
        agent, llm, _, _, _ = self._build_stack()

        # 1. Exact reported failing command: "Create a folder in desktop and open in VS Code."
        with patch("desktop.file_manager.subprocess.Popen") as popen_mock:
            r1 = agent.run("Create a folder in desktop and open in VS Code.")
            self.assertEqual(r1.response, "What should I name the folder?")
            r2 = agent.run("Project X")
            expected_path = self.desktop / "Project X"
            self.assertTrue(expected_path.is_dir())
            self.assertIn("Created the folder Project X in Desktop", r2.response)
            self.assertIn("Visual Studio Code", r2.response)
            popen_mock.assert_called_once_with([str(self.code_exe), str(expected_path)], shell=False)

        # 2. Failed dependency: if folder already exists, DO NOT overwrite and DO NOT launch editor!
        with patch("desktop.file_manager.subprocess.Popen") as popen_mock:
            r_dup = agent.run("Create a folder named Project X on Desktop and open it in VS Code.")
            self.assertIn("already exists", r_dup.response)
            popen_mock.assert_not_called()

        # 3. Direct complete two-step command ("Create a folder named WorkspaceOne on Desktop and open it in VS Code")
        with patch("desktop.file_manager.subprocess.Popen") as popen_mock:
            r_direct = agent.run("Create a folder named WorkspaceOne on Desktop and open it in VS Code.")
            ws_dir = self.desktop / "WorkspaceOne"
            self.assertTrue(ws_dir.is_dir())
            self.assertIn("WorkspaceOne", r_direct.response)
            popen_mock.assert_called_once_with([str(self.code_exe), str(ws_dir)], shell=False)

        # 4. Unsafe compound commands remain strictly blocked
        for unsafe_cmd in (
            "Open Chrome and delete my files",
            "Close Chrome and Notepad",
            "Copy this file and delete the original",
        ):
            res_unsafe = agent.run(unsafe_cmd)
            self.assertEqual(res_unsafe.tool_results, [])

        llm.client.chat.assert_not_called()

    def test_browser_vs_filesystem_vs_coding_domain_classification(self):
        agent, llm, _, _, _ = self._build_stack()
        ml_doc = self.desktop / "Machine_Learning_Notes.pdf"
        ml_doc.write_text("ml", encoding="utf-8")

        # Browser/YouTube searches NEVER call search_files or treat Chrome as a folder!
        for b_cmd in (
            "Can you search for machine learning in Chrome?",
            "Search for Python tutorials on YouTube",
            "Google neural networks",
        ):
            r = agent.run(b_cmd)
            self.assertEqual(r.iterations, 0)
            self.assertEqual(r.tool_results, [])
            self.assertIn("Browser", r.response)

        # Real filesystem search on Desktop still works cleanly
        r_fs = agent.run("Search for machine learning on Desktop")
        self.assertEqual(r_fs.iterations, 0)
        self.assertIn("Machine_Learning_Notes.pdf", r_fs.response)

        # Unsupported coding/file-editing commands explain limitation without hitting LLM or writing files
        for code_cmd in (
            "Write calculator code inside main.py",
            "Add a divide function to app.py",
            "Edit notes.txt to add a todo list",
        ):
            r_c = agent.run(code_cmd)
            self.assertEqual(r_c.iterations, 0)
            self.assertEqual(r_c.tool_results, [])
            self.assertIn("empty files", r_c.response)

        llm.client.chat.assert_not_called()

        # Conceptual conversational question hits Qwen cleanly
        r_conv = agent.run("Explain machine learning")
        self.assertEqual(r_conv.iterations, 1)
        self.assertIn("Machine learning", r_conv.response)

    def test_natural_language_variations_ambiguous_asr_cancellation_and_standby(self):
        agent, llm, _, _, _ = self._build_stack()

        # Preposition variations
        for cmd, name in (
            ("Create a folder on Desktop called DirOne", "DirOne"),
            ("Create a folder inside Desktop called DirTwo", "DirTwo"),
            ("Create a folder named DirThree in the Desktop", "DirThree"),
        ):
            res = agent.run(cmd)
            self.assertTrue((self.desktop / name).is_dir(), msg=f"Failed: {cmd}")
            self.assertIn(name, res.response)

        # Leading continuation "And create a folder"
        r_and = agent.run("And create a folder")
        self.assertEqual(r_and.response, "What should I name the folder?")
        r_name = agent.run("DirFour")
        self.assertEqual(r_name.response, "Where should I create it?")
        r_loc = agent.run("Desktop")
        self.assertTrue((self.desktop / "DirFour").is_dir())
        self.assertIn("Created the folder DirFour in Desktop", r_loc.response)

        # Direct filename creation without "file called" ("Create main.py inside this folder")
        r_py = agent.run("Create main.py inside this folder")
        self.assertTrue((self.desktop / "DirFour" / "main.py").is_file())
        self.assertEqual(r_py.response, "Created main.py in DirFour.")

        # Open that folder in VS Code
        with patch("desktop.file_manager.subprocess.Popen") as popen_mock:
            r_ed = agent.run("Open that folder in VS Code")
            self.assertEqual(r_ed.response, "Opening DirFour in Visual Studio Code.")
            popen_mock.assert_called_once()

        # Uncertain ASR "create a folder and desktop" clarifies instead of failing or corrupting destructive cmds
        r_asr = agent.run("create a folder and desktop")
        self.assertEqual(r_asr.response, "Did you mean create a folder in Desktop?")
        r_yes = agent.run("Yes")
        self.assertEqual(r_yes.response, "What should I name the folder?")
        r_cancel = agent.run("Cancel")
        self.assertIn("cancel", r_cancel.response.lower())

        # Standby reset clears pending tasks and entity context
        agent.run("Create a folder in Desktop")
        agent.reset_session()
        self.assertIsNone(agent.pending_actions.get_active())
        self.assertIsNone(agent.action_context.resolve_folder_entity())

    def test_streaming_grounding_and_context_budget_within_4096_tokens(self):
        agent, llm, _, memory, registry = self._build_stack()

        # Even in zero-schema streaming conversation mode, fabricated denials/actions are blocked before TTS!
        def fake_stream(*args, **kwargs):
            yield "I couldn't find "
            yield "Project X on your desktop."

        llm.generate_stream = fake_stream
        streamed = "".join(agent.generate_stream("Why can't you answer?"))
        self.assertIn("haven't checked your files", streamed)
        self.assertNotIn("couldn't find Project X", streamed)

        # Verify ContextBudgetManager strictly keeps total prompt + schemas + reserve <= 4096
        long_history = [{"role": "system", "content": "You are FRIDAY."}]
        for i in range(40):
            long_history.append({"role": "user", "content": f"Question {i}: " + ("word " * 80)})
            long_history.append({"role": "assistant", "content": f"Answer {i}: " + ("reply " * 80)})
        schemas = [t.to_schema() for t in registry.list_tools()[:6]]
        budgeted = ContextBudgetManager.budget_messages(
            long_history,
            schemas=schemas,
            num_ctx=4096,
            num_predict=256,
            safety_margin=320,
        )
        total_est = ContextBudgetManager.estimate_total_tokens(budgeted, schemas=schemas)
        self.assertLessEqual(total_est, 4096 - 256)

    def test_interruption_echo_stt_cooldown_and_mute_isolation(self):
        # During active TTS playback with correlated echo/non-Mute noise, cooldown throttles repeat Whisper calls!
        echo_monitor = PlaybackEchoMonitor(playback_sample_rate=24000, mic_sample_rate=16000)
        speaker_chunk = 0.2 * np.ones(24000, dtype=np.float32)  # 1.0s active playback window
        echo_monitor.record_playback(speaker_chunk)

        fake_vad = MagicMock()
        fake_vad.is_speech.return_value = True
        stt = MagicMock(return_value="ordinary sentence")
        detector = InterruptionDetector(
            vad=fake_vad,
            keyword_transcriber=stt,
            echo_monitor=echo_monitor,
            min_speech_frames=4,
            silence_tail_frames=4,
            max_segment_frames=8,
            min_segment_rms=0.004,
            diagnostics=False,
        )
        t = np.linspace(0, 512 / 16000.0, 512, endpoint=False, dtype=np.float32)
        uncorr_voice = (0.04 * np.sin(2 * np.pi * 195.0 * t) * 32767).astype(np.int16)

        for _ in range(18):
            detector.process_frame(uncorr_voice)
        # First segment hits max_segment_frames=8 -> 1 Whisper check; cooldown blocks immediate repeat during next 10 frames!
        self.assertEqual(stt.call_count, 1)

        # Genuine standalone Mute NEVER goes to conversational LLM via CommandRouter
        agent, llm, _, _, _ = self._build_stack()
        self.assertEqual(agent.run("Mute").response, "")
        llm.client.chat.assert_not_called()


if __name__ == "__main__":
    unittest.main()
