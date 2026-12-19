import io
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from audio.audio_coordinator import FullDuplexAudioCoordinator
from audio.stream import AudioChunk
from core.cancellation import CancellationToken
from core.session import ConversationSession, ExecutionState
from desktop.discovery import Application, ApplicationDiscovery
from desktop.app_manager import ApplicationManager
from desktop.app_matcher import ApplicationMatcher
from desktop.file_discovery import FileLocationDiscovery
from desktop.file_manager import FileManager
from desktop.file_search import FileSearchEngine
from desktop.process_manager import ProcessManager
from desktop.window_manager import WindowInfo, WindowManager
from intelligence.agent import FridayAgent
from intelligence.command_router import CommandRouter
from intelligence.conversation import ConversationMemory
from intelligence.llm import LocalLLM
from intelligence.pending_actions import ActionContext
from speech.interruption_detector import InterruptionDetector, PlaybackEchoMonitor
from speech.recognizer import SpeechRecognizer
from speech.response_pipeline import StreamingResponsePipeline
from tools.application_tools import register_application_tools
from tools.executor import ToolExecutor
from tools.file_tools import register_file_tools
from tools.permissions import PermissionManager
from tools.process_tools import register_process_tools
from tools.registry import ToolRegistry
from tools.system_tools import register_system_tools
from tools.window_tools import register_window_tools


def _make_llm_response(content: str = "Okay.", tool_calls=None):
    return SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=tool_calls),
    )


class TestCriticalContextualFileAndEditorRepairs(unittest.TestCase):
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
        self.patch_known = patch.object(
            self.discovery,
            "get_known_folders",
            return_value=self.known_map,
        )
        self.patch_drives = patch.object(
            self.discovery,
            "get_local_fixed_drives",
            return_value=[self.root],
        )
        self.patch_known.start()
        self.patch_drives.start()

    def tearDown(self):
        self.patch_drives.stop()
        self.patch_known.stop()
        self.tmp.cleanup()

    def _build_stack(self, extra_apps=()):
        apps = [
            Application("Google Chrome", r"C:\Apps\Chrome.exe", "start_menu", r"C:\Apps\Chrome.exe", "chrome.exe"),
            Application("Visual Studio Code", r"C:\Apps\VSCode\Code.exe", "start_menu", r"C:\Apps\VSCode\Code.exe", "Code.exe"),
            Application("Antigravity IDE", r"C:\Apps\Antigravity IDE\Antigravity IDE.exe", "start_menu", r"C:\Apps\Antigravity IDE\Antigravity IDE.exe", "Antigravity IDE.exe"),
            *extra_apps,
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
            llm.client.chat.return_value = _make_llm_response("Normal answer.")

        agent = FridayAgent(
            llm=llm,
            registry=registry,
            executor=executor,
            command_router=CommandRouter(known_apps_provider=am.list_applications),
            window_manager=wm,
            file_manager=fm,
        )
        return agent, llm, fm, wm, memory

    def test_01_to_05_entity_context_creation_file_types_and_no_nesting_into_file(self):
        agent, llm, _, wm, _ = self._build_stack()
        chrome_win = WindowInfo(101, 201, "New Tab", "chrome.exe", False, False)

        # Scenario 1 & 3: Open Chrome -> Create Project X on Desktop -> "Open it" opens Project X, NOT Chrome.
        with (
            patch.object(wm, "find_application_windows", return_value=[chrome_win]),
            patch.object(wm, "_validate_window", return_value=True),
            patch("desktop.window_manager.win32gui.IsIconic", return_value=False),
            patch("desktop.window_manager.win32gui.SetForegroundWindow"),
            patch("desktop.window_manager.win32gui.GetForegroundWindow", return_value=101),
            patch.object(wm, "get_active_window", return_value=None),
        ):
            r_chrome = agent.run("Open Chrome")
            self.assertIn("Chrome", r_chrome.response)

        r_dir = agent.run("Create a folder called Project X on Desktop")
        self.assertEqual(r_dir.response, "Created the folder Project X in Desktop.")
        project_x = self.desktop / "Project X"
        self.assertTrue(project_x.is_dir())

        with patch("desktop.file_manager.os.startfile") as start_mock:
            r_open_it = agent.run("Open it")
            self.assertEqual(r_open_it.response, "Opening the Project X folder.")
            start_mock.assert_called_once_with(str(project_x))

        # Scenario 4: Open Chrome AFTER Project X -> "Create a text file inside that folder" resolves Project X!
        with (
            patch.object(wm, "find_application_windows", return_value=[chrome_win]),
            patch.object(wm, "_validate_window", return_value=True),
            patch("desktop.window_manager.win32gui.IsIconic", return_value=False),
            patch("desktop.window_manager.win32gui.SetForegroundWindow"),
            patch("desktop.window_manager.win32gui.GetForegroundWindow", return_value=101),
            patch.object(wm, "get_active_window", return_value=None),
        ):
            agent.run("Open Chrome")

        r_slot = agent.run("Create a text file inside that folder")
        self.assertEqual(r_slot.response, "What should I name the file?")
        r_notes = agent.run("Notes")
        self.assertEqual(r_notes.response, "Created Notes.txt in Project X.")
        self.assertTrue((project_x / "Notes.txt").is_file())

        # Scenario 5: Creating a Python file then a text file inside "that folder" NEVER nests inside main.py!
        r_py = agent.run("Create a Python file called main inside it")
        self.assertEqual(r_py.response, "Created main.py in Project X.")
        self.assertTrue((project_x / "main.py").is_file())

        r_md = agent.run("Create a Markdown file called README inside that folder")
        self.assertEqual(r_md.response, "Created README.md in Project X.")
        self.assertTrue((project_x / "README.md").is_file())

        # Extended formats & no double extension
        r_py_ext = agent.run("Create a Python file called helpers.py inside Project X")
        self.assertEqual(r_py_ext.response, "Created helpers.py in Project X.")
        self.assertTrue((project_x / "helpers.py").is_file())
        self.assertFalse((project_x / "helpers.py.py").exists())

        for cmd, expected_name in (
            ("Create a JSON file called config inside Project X", "config.json"),
            ("Create a CSV file called metrics inside Project X", "metrics.csv"),
            ("Create an HTML file called index inside Project X", "index.html"),
        ):
            r_ext = agent.run(cmd)
            self.assertEqual(r_ext.response, f"Created {expected_name} in Project X.")
            self.assertTrue((project_x / expected_name).is_file())

        # Binary document creation safely declined rather than faked
        r_pdf = agent.run("Create a PDF file called report inside Project X")
        self.assertIn("plain-text and code files", r_pdf.response)
        self.assertFalse((project_x / "report.pdf").exists())

        llm.client.chat.assert_not_called()

    def test_06_to_16_folder_routing_compound_location_editor_and_clarification(self):
        agent, llm, _, _, _ = self._build_stack()

        # Scenario 2: Slot-filling folder creation
        r1 = agent.run("Can you create a folder in my desktop?")
        self.assertEqual(r1.response, "What should I name the folder?")
        r2 = agent.run("Project X")
        self.assertEqual(r2.response, "Created the folder Project X in Desktop.")
        project_x = self.desktop / "Project X"
        self.assertTrue(project_x.is_dir())

        # Scenario 7: Multi-turn file creation missing BOTH location and name
        r_m1 = agent.run("Create a Python file")
        self.assertEqual(r_m1.response, "Where should I create it?")
        r_m2 = agent.run("Inside Project X")
        self.assertEqual(r_m2.response, "What should I name the file?")
        r_m3 = agent.run("app")
        self.assertEqual(r_m3.response, "Created app.py in Project X.")
        self.assertTrue((project_x / "app.py").is_file())

        # Scenario 6 & 15: Prefix and suffix folder variants route deterministically (0 LLM calls, fast Entity reuse!)
        with patch("desktop.file_manager.os.startfile") as start_mock:
            for cmd in (
                "Open the folder Project X",
                "Open folder Project X",
                "Open the folder called Project X",
                "Open Project X folder",
                "Open the Project X folder",
                "Open my new folder",
                "Open the folder you just created",
                "Open Project X",
                "Project X is inside the Desktop. Open that folder.",
            ):
                res = agent.run(cmd)
                self.assertEqual(res.iterations, 0, msg=f"Command fell back to LLM: {cmd}")
                self.assertEqual(res.response, "Opening the Project X folder.", msg=f"Unexpected response for {cmd}")
            self.assertEqual(start_mock.call_count, 9)

        # Scenario 10 & 11: Contextual & explicit editor opening with Pathlib/Popen(shell=False) & spaces in path
        with (
            patch("desktop.file_manager.Path.exists", return_value=True),
            patch("desktop.file_manager.subprocess.Popen") as popen_mock,
        ):
            r_ed1 = agent.run("Open it in VS Code")
            self.assertEqual(r_ed1.response, "Opening Project X in Visual Studio Code.")
            r_ed2 = agent.run("Open that folder in Antigravity")
            self.assertEqual(r_ed2.response, "Opening Project X in Antigravity IDE.")
            r_ed3 = agent.run("Open Project X in VS Code")
            self.assertEqual(r_ed3.response, "Opening Project X in Visual Studio Code.")
            self.assertEqual(popen_mock.call_count, 3)
            self.assertEqual(popen_mock.call_args_list[0].args[0], [r"C:\Apps\VSCode\Code.exe", str(project_x)])
            self.assertFalse(popen_mock.call_args_list[0].kwargs.get("shell", False))

        # Scenario 12 & 13: Partial ASR fragment asks clarification & Yes executes it cleanly
        with (
            patch("desktop.file_manager.Path.exists", return_value=True),
            patch("desktop.file_manager.subprocess.Popen") as popen_mock,
        ):
            r_frag = agent.run("and that folder in VS Code")
            self.assertEqual(r_frag.response, "Do you want me to open Project X in VS Code?")
            r_yes = agent.run("Yes")
            self.assertEqual(r_yes.response, "Opening Project X in Visual Studio Code.")
            popen_mock.assert_called_once()

        with patch("desktop.file_manager.os.startfile") as start_mock:
            r_frag2 = agent.run("and the folder Project X")
            self.assertEqual(r_frag2.response, "Do you want me to open Project X?")
            r_yes2 = agent.run("Yes")
            self.assertEqual(r_yes2.response, "Opening the Project X folder.")
            start_mock.assert_called_once()

        # Scenario 14: Contextual contents listing
        r_list = agent.run("Show its contents")
        self.assertEqual(r_list.iterations, 0)
        self.assertIn("app.py", r_list.response)

        llm.client.chat.assert_not_called()

    def test_16_to_24_ambiguity_guards_invalidation_and_grounding(self):
        # Scenario 16: Target matching both an installed app and a contextual folder asks clarification.
        shadow_app = Application("Project X", r"C:\Apps\ProjectX.exe", "start_menu", r"C:\Apps\ProjectX.exe", "ProjectX.exe")
        agent, llm, fm, _, memory = self._build_stack(extra_apps=(shadow_app,))
        agent.run("Create a folder called Project X on Desktop")
        r_ambig = agent.run("Open Project X")
        self.assertIn("application", r_ambig.response)
        self.assertIn("folder", r_ambig.response)

        # Scenario 18: Deleting folder invalidates entity context cleanly
        import shutil
        shutil.rmtree(self.desktop / "Project X")
        r_gone = agent.run("Open the folder you just created")
        self.assertIn("No folder is currently selected", r_gone.response)

        # Scenario 19 & 20: Rename/Move sync & Recycle invalidation
        target = self.downloads / "OldDoc.txt"
        target.write_text("hi", encoding="utf-8")
        agent.run("Find OldDoc.txt")
        r_rn = agent.run("Rename it to NewDoc.txt")
        self.assertIn("Should I rename", r_rn.response)
        agent.run("Yes")
        self.assertEqual(agent.action_context.get_selected_file()["name"], "NewDoc.txt")
        self.assertTrue((self.downloads / "NewDoc.txt").is_file())

        r_del = agent.run("Delete it")
        self.assertIn("Should I move", r_del.response)
        def fake_sh_file_op(op_tuple):
            Path(op_tuple[2]).unlink()
            return (0, False)

        with patch("win32com.shell.shell.SHFileOperation", side_effect=fake_sh_file_op):
            r_del_yes = agent.run("Yes")
            self.assertIn("Recycle Bin", r_del_yes.response)
        self.assertIsNone(agent.action_context.get_selected_file())

        # Scenario 21 & 22: Negative, hypothetical, compound & unrelated 'and' sentences stay blocked/conversational
        for phrase in (
            "Don't open Project X",
            "What happens if I open Project X?",
            "Explain how to open VS Code",
            "Open Project X and delete it",
            "Open Project X after closing Chrome",
        ):
            r = agent.run(phrase)
            self.assertEqual(r.tool_results, [], msg=f"Unsafe execution on: {phrase}")

        r_conv = agent.run("and I like building desktop assistants in Python")
        self.assertEqual(r_conv.tool_results, [])
        self.assertEqual(r_conv.response, "Normal answer.")

        # Scenario 23: Session reset clears structured context
        agent.action_context.record_entity("folder", "Temp", "create_folder", path=str(self.downloads))
        agent.reset_session()
        self.assertIsNone(agent.action_context.resolve_folder_entity())

        # Scenario 24: Grounding guard blocks fabricated filesystem denials & keeps ConversationMemory clean
        grounded = agent._enforce_response_grounding("I couldn't find Project X on your desktop.", [])
        self.assertIn("haven't checked your files", grounded)
        grounded2 = agent._enforce_response_grounding("I can't create folders inside VS Code directly.", [])
        self.assertIn("haven't checked your files", grounded2)
        self.assertTrue(ConversationMemory.is_contaminated_response("I can't create folders inside VS Code directly."))
        memory.add_turn("Test", "I can't create folders inside VS Code directly.")
        self.assertEqual(memory.get_messages(), [])


class TestCriticalMuteDiagnosticsAndHandoverRepairs(unittest.TestCase):
    def test_25_to_31_quiet_mic_mute_long_clip_echo_timeline_handover_and_diag(self):
        # Scenario 25: Quiet mic RMS (~0.0055, below old 0.012 cutoff) MUST trigger interruption cleanly!
        fake_vad = MagicMock()
        # 5 voiced + 4 silent tail frames
        fake_vad.is_speech.side_effect = [True, True, True, True, True, False, False, False, False]
        stt = MagicMock(return_value="Mute")
        detector = InterruptionDetector(
            vad=fake_vad,
            keyword_transcriber=stt,
            echo_monitor=PlaybackEchoMonitor(),
            diagnostics=True,
        )
        t = np.linspace(0, 512 / 16000.0, 512, endpoint=False, dtype=np.float32)
        quiet_frame = (0.008 * np.sin(2 * np.pi * 240.0 * t) * 32767).astype(np.int16)  # ~0.0056 RMS

        buf = io.StringIO()
        detected = None
        with redirect_stdout(buf):
            for _ in range(9):
                res = detector.process_frame(quiet_frame)
                if res.detected:
                    detected = res
                    break
        self.assertIsNotNone(detected)
        self.assertEqual(detected.keyword, "mute")
        self.assertIn("[MUTE-DIAG] STT ACCEPT 'mute'", buf.getvalue())

        # Scenario 30: Diagnostics can be toggled OFF cleanly
        detector_silent = InterruptionDetector(
            vad=MagicMock(is_speech=MagicMock(side_effect=[True, True, True, True, False, False, False, False])),
            keyword_transcriber=MagicMock(return_value="Mute"),
            diagnostics=False,
        )
        buf_off = io.StringIO()
        with redirect_stdout(buf_off):
            for _ in range(8):
                detector_silent.process_frame(quiet_frame)
        self.assertEqual(buf_off.getvalue(), "")

        # Scenario 26: Longer 'FRIDAY, mute' (~25 frames = 800 ms) accepted within max_segment_frames=28
        long_vad = MagicMock(is_speech=MagicMock(side_effect=[True] * 25 + [False] * 4))
        long_det = InterruptionDetector(
            vad=long_vad,
            keyword_transcriber=MagicMock(return_value="FRIDAY, mute"),
            diagnostics=False,
        )
        triggered_long = False
        for _ in range(29):
            if long_det.process_frame(quiet_frame).detected:
                triggered_long = True
                break
        self.assertTrue(triggered_long)

        # Scenario 27: Long >2.0s TTS chunk timeline still suppresses speaker echo (doesn't expire at 1.5s)
        echo_mon = PlaybackEchoMonitor(playback_sample_rate=24000, mic_sample_rate=16000)
        t_long = np.linspace(0, 2.2, int(24000 * 2.2), endpoint=False, dtype=np.float32)
        sig_long = 0.20 * np.sin(2 * np.pi * 440.0 * t_long)
        echo_mon.record_playback(sig_long)
        self.assertTrue(echo_mon.is_playback_active())

        # Scenario 28 & 29: Non-interrupted handover preserves pre_roll frames in coordinator; Mute followup stored cleanly
        stream = MagicMock()
        stream.is_running = True
        coord = FullDuplexAudioCoordinator(stream=stream, pre_roll_blocks=10)
        seq = [0]

        def fake_read(timeout=0.04):
            seq[0] += 1
            if seq[0] <= 2:
                return AudioChunk(samples=quiet_frame, sequence=seq[0], input_overflow=False)
            stop_ev.set()
            return None

        stream.read.side_effect = fake_read
        stop_ev = threading.Event()
        token = CancellationToken()
        # No active playback -> frames are preserved into coordinator pre_roll for SPEAKING->LISTENING handover!
        echo_mon.clear()
        mon_det = InterruptionDetector(
            vad=MagicMock(is_speech=MagicMock(return_value=False)),
            keyword_transcriber=MagicMock(return_value=""),
            echo_monitor=echo_mon,
            diagnostics=False,
        )
        mon_det.monitor_coordinator(coord, token, stop_ev)
        drained = coord.drain_pre_roll()
        self.assertEqual(len(drained), 2)

        # Scenario 31: False activation prevention + repetition collapse
        for bad in ("stop", "okay", "mute button", "what is mute"):
            self.assertIsNone(InterruptionDetector.parse_mute_command(bad))
        self.assertEqual(
            SpeechRecognizer.collapse_pathological_repetitions("FRIDAY mute, FRIDAY mute, FRIDAY mute, FRIDAY mute"),
            "FRIDAY mute",
        )


if __name__ == "__main__":
    unittest.main()
