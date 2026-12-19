import tempfile
import threading
import time
import unittest
from pathlib import Path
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
from intelligence.context_manager import ContextBudgetManager, ContextToolSelector
from intelligence.conversation import ConversationMemory
from intelligence.llm import LLMStreamMetrics, LocalLLM
from speech.recognizer import SpeechRecognizer
from tools.application_tools import register_application_tools
from tools.executor import ToolExecutor
from tools.file_tools import register_file_tools
from tools.permissions import PermissionManager
from tools.process_tools import register_process_tools
from tools.registry import ToolRegistry
from tools.system_tools import register_system_tools
from tools.window_tools import register_window_tools


def _make_llm_response(text="", tool_calls=None):
    message = MagicMock()
    message.content = text
    message.tool_calls = tool_calls or []
    message.model_dump.return_value = {"role": "assistant", "content": text}
    resp = MagicMock()
    resp.message = message
    return resp


def _make_stream_chunk(content="", done=False):
    msg = MagicMock()
    msg.content = content
    chunk = MagicMock()
    chunk.message = msg
    chunk.done = done
    chunk.load_duration = 0
    chunk.prompt_eval_duration = 0
    chunk.eval_duration = 0
    chunk.eval_count = 1
    return chunk


class TestCommandUnderstandingAndSlotFilling(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.drive_d = self.root / "DriveD"
        self.projects = self.drive_d / "Projects"
        self.friday_dir = self.projects / "FRIDAY"
        self.downloads = self.drive_d / "Downloads"
        self.documents = self.drive_d / "Documents"
        self.desktop = self.drive_d / "Desktop"
        for d in (self.projects, self.friday_dir, self.downloads, self.documents, self.desktop):
            d.mkdir(parents=True, exist_ok=True)

        # Sample arbitrary files (no hardcoding needed by parser).
        self.aiml_pdf = self.documents / "AIML_Unit1.pdf"
        self.aiml_pdf.write_text("aiml notes", encoding="utf-8")
        self.quantum_pdf = self.downloads / "QuantumDraft.pdf"
        self.quantum_pdf.write_text("quantum", encoding="utf-8")
        self.expenses_xlsx = self.documents / "expenses.xlsx"
        self.expenses_xlsx.write_text("100", encoding="utf-8")
        self.report_docx = self.documents / "Report.docx"
        self.report_docx.write_text("doc", encoding="utf-8")
        self.resume_pdf = self.documents / "Resume.pdf"
        self.resume_pdf.write_text("resume", encoding="utf-8")

        self.discovery = FileLocationDiscovery(
            project_roots=[self.projects],
            app_base_dir=self.root / "APP_RUNTIME",
        )
        self.known_map = {
            "desktop": self.desktop,
            "documents": self.documents,
            "downloads": self.downloads,
            "pictures": self.root / "Pictures",
            "videos": self.root / "Videos",
            "music": self.root / "Music",
            "home": self.root,
            "friday_project": self.friday_dir,
            "projects_root": self.projects,
        }

        def fake_resolve(label: str):
            drv = self.discovery.parse_drive_reference(label)
            if drv is not None:
                letter, _ = drv
                return self.drive_d if letter == "D" else None
            cf = label.strip().casefold()
            if cf in ("downloads", "download"):
                return self.downloads
            if cf in ("documents", "docs"):
                return self.documents
            if cf == "desktop":
                return self.desktop
            if cf in ("friday", "friday_project"):
                return self.friday_dir
            if cf in ("projects", "projects_root", "project"):
                return self.projects
            return None

        self.patches = [
            patch.object(self.discovery, "get_known_folders", return_value=self.known_map),
            patch.object(self.discovery, "get_local_fixed_drives", return_value=[self.drive_d]),
            patch.object(self.discovery, "resolve_named_location", side_effect=fake_resolve),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def _build_agent(self):
        app_disc = Mock(spec=ApplicationDiscovery)
        app_disc.discover.return_value = [
            Application("Google Chrome", r"C:\Apps\Chrome.exe", "start_menu", r"C:\Apps\Chrome.exe", "chrome.exe"),
            Application("Visual Studio Code", r"C:\Apps\Code.exe", "start_menu", r"C:\Apps\Code.exe", "Code.exe"),
        ]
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
        with patch("intelligence.llm.Client"):
            llm = LocalLLM(memory=ConversationMemory())
            llm.client.chat.return_value = _make_llm_response("Normal answer.")

        agent = FridayAgent(
            llm=llm,
            registry=registry,
            executor=executor,
            command_router=CommandRouter(known_apps_provider=am.list_applications),
            window_manager=wm,
            file_manager=fm,
        )
        return agent, llm, fm

    def test_document_drive_folder_listing_and_precedence_routing(self):
        agent, llm, fm = self._build_agent()

        with patch("desktop.file_manager.os.startfile") as start_mock:
            # 1. Arbitrary PDF / Excel / Word docs route to File Manager, NOT open_application.
            r_aiml = agent.run("Open the AIML PDF")
            self.assertEqual(r_aiml.iterations, 0)
            self.assertEqual(r_aiml.response, "Opening AIML_Unit1.pdf.")

            r_q = agent.run("Open QuantumDraft.pdf")
            self.assertEqual(r_q.response, "Opening QuantumDraft.pdf.")

            r_xls = agent.run("Open the Excel file called expenses")
            self.assertEqual(r_xls.response, "Opening expenses.xlsx.")

            r_doc = agent.run("Open the Word document called Report")
            self.assertEqual(r_doc.response, "Opening Report.docx.")

            # 2. Drive root & singular/plural folder inside drive ("Project" -> "Projects").
            r_drv = agent.run("Open D drive")
            self.assertEqual(r_drv.iterations, 0)
            self.assertIn("Opening", r_drv.response)

            r_proj = agent.run("Open Project folder in D drive")
            self.assertEqual(r_proj.iterations, 0)
            self.assertEqual(r_proj.response, "Opening the Projects folder.")

            self.assertGreaterEqual(start_mock.call_count, 5)

        # Unavailable drive V: reports cleanly without substituting D:.
        r_v = agent.run("Open V drive")
        self.assertEqual(r_v.iterations, 0)
        self.assertIn("V:", r_v.response)

        # 3. Deterministic directory listings execute with 0 LLM calls.
        r_list_dirs = agent.run("List folders in D drive")
        self.assertEqual(r_list_dirs.iterations, 0)
        self.assertIn("folders", r_list_dirs.response.lower())

        r_list_dl = agent.run("List files in Downloads")
        self.assertEqual(r_list_dl.iterations, 0)
        self.assertIn("QuantumDraft.pdf", r_list_dl.response)

        llm.client.chat.assert_not_called()

        # Chrome still routes to open_application.
        self.assertEqual(agent.command_router.route("Open Chrome").tool_name, "open_application")

    def test_multi_turn_slot_filling_default_naming_collisions_and_security(self):
        agent, llm, _ = self._build_agent()

        # 1. Explicit folder name
        r_exp = agent.run("Create a folder called AI Projects in Downloads")
        self.assertEqual(r_exp.response, "Created the folder AI Projects in Downloads.")
        self.assertTrue((self.downloads / "AI Projects").is_dir())

        # 2. Missing name -> "Use a default name" -> atomic "New Folder", then collision -> "New Folder (2)"
        r1 = agent.run("Create a new folder inside Downloads")
        self.assertEqual(r1.response, "What should I name the folder?")
        r2 = agent.run("You can use a default name")
        self.assertEqual(r2.response, "Created the folder New Folder in Downloads.")
        self.assertTrue((self.downloads / "New Folder").is_dir())

        # Collision creates "New Folder (2)"
        r3 = agent.run("Create a default folder in Downloads")
        self.assertEqual(r3.response, "Created the folder New Folder (2) in Downloads.")
        self.assertTrue((self.downloads / "New Folder (2)").is_dir())

        # 3. Missing name supplied manually
        agent.run("Create a folder inside Downloads")
        r_named = agent.run("FRIDAY Test")
        self.assertEqual(r_named.response, "Created the folder FRIDAY Test in Downloads.")
        self.assertTrue((self.downloads / "FRIDAY Test").is_dir())

        # 4. Missing copy destination ("Copy my resume" -> "Downloads")
        r_cp1 = agent.run("Copy my resume")
        self.assertEqual(r_cp1.response, "Where should I copy it?")
        r_cp2 = agent.run("Downloads")
        self.assertIn("copied Resume.pdf to Downloads", r_cp2.response)
        self.assertTrue((self.downloads / "Resume.pdf").is_file())

        # 5. Missing rename target ("Rename this file" -> "Final Resume") preserves extension + REQUIRES Yes!
        target_doc = self.documents / "NoteOne.pdf"
        target_doc.write_text("n1", encoding="utf-8")
        agent.run("Find NoteOne.pdf")
        r_rn1 = agent.run("Rename this file")
        self.assertEqual(r_rn1.response, "What should I rename it to?")
        r_rn2 = agent.run("Final Note")
        # Collecting missing name does NOT bypass confirmation!
        self.assertEqual(r_rn2.response, "Should I rename NoteOne.pdf to Final Note.pdf?")
        self.assertTrue(target_doc.exists())
        r_rn3 = agent.run("Yes")
        self.assertEqual(r_rn3.response, "Renamed NoteOne.pdf to Final Note.pdf.")
        self.assertTrue((self.documents / "Final Note.pdf").is_file())

        # 6. Pending task cancellation & replacement command
        agent.run("Create a folder inside Downloads")
        r_can = agent.run("Forget that request")
        self.assertIn("cancel", r_can.response.lower())

        agent.run("Create a folder inside Downloads")
        r_exp_t = agent.run("What time is it")
        self.assertNotIn("Created", r_exp_t.response)
        llm.client.chat.assert_not_called()


class TestInterruptionContextBudgetAndStreaming(unittest.TestCase):
    def _build_full_agent(self):
        registry = ToolRegistry()
        register_system_tools(registry)
        app_disc = Mock(spec=ApplicationDiscovery)
        app_disc.discover.return_value = [Application("Google Chrome", r"C:\Apps\Chrome.exe", "start_menu")]
        app_disc.get_invalid_applications.return_value = []
        app_disc.validate_application.return_value = ("valid", "")
        pm = ProcessManager(discovery=app_disc)
        wm = WindowManager(pm, app_disc)
        am = ApplicationManager(app_disc, ApplicationMatcher(), pm, wm)
        register_application_tools(registry, am)
        register_process_tools(registry, pm, wm)
        register_window_tools(registry, wm)
        with tempfile.TemporaryDirectory() as tmp:
            fm = FileManager(FileLocationDiscovery(project_roots=[Path(tmp)]))
            register_file_tools(registry, fm)

        memory = ConversationMemory(max_turns=6, max_history_chars=2400)
        with patch("intelligence.llm.Client"):
            llm = LocalLLM(memory=memory)
        agent = FridayAgent(
            llm=llm,
            registry=registry,
            executor=ToolExecutor(registry=registry, permissions=PermissionManager()),
            command_router=CommandRouter(known_apps_provider=am.list_applications),
            window_manager=wm,
        )
        return agent, llm, registry, memory

    def test_mute_control_repetition_collapse_and_questions_preserved(self):
        agent, llm, _, _ = self._build_full_agent()

        # Standalone Mute / FRIDAY mute / repeated Mute never hit Qwen.
        for phrase in (
            "Mute",
            "FRIDAY mute",
            "Friday, mute",
            "FRIDAY mute, FRIDAY mute, FRIDAY mute, FRIDAY mute",
        ):
            res = agent.run(phrase)
            self.assertEqual(res.response, "")
            self.assertEqual(res.iterations, 0)
        llm.client.chat.assert_not_called()

        # Repetition collapse shrinks 5x hallucinated phrase cleanly while keeping 2x speech.
        self.assertEqual(
            SpeechRecognizer.collapse_pathological_repetitions(
                "FRIDAY mute, FRIDAY mute, FRIDAY mute, FRIDAY mute, FRIDAY mute"
            ),
            "FRIDAY mute",
        )
        self.assertEqual(
            SpeechRecognizer.collapse_pathological_repetitions("very very helpful"),
            "very very helpful",
        )

        # Follow-up preserved after Mute.
        llm.client.chat.return_value = _make_llm_response("Linear regression models lines.")
        res_follow = agent.run("Friday mute, explain linear regression")
        self.assertEqual(res_follow.response, "Linear regression models lines.")

        # Questions containing 'mute' remain conversational questions.
        llm.client.chat.return_value = _make_llm_response("Mute silences audio.")
        res_q = agent.run("Explain what mute means")
        self.assertEqual(res_q.response, "Mute silences audio.")
        res_q2 = agent.run("Why is my microphone muted?")
        self.assertEqual(res_q2.response, "Mute silences audio.")

    def test_cancelled_worker_cannot_run_followup_tools_and_coordinator_dedups_frames(self):
        agent, llm, _, _ = self._build_full_agent()

        # Simulate cancellation arriving DURING first LLM call so iteration 1 tool call must NOT execute!
        cancel_ev = threading.Event()

        def delayed_tool_response(**kwargs):
            cancel_ev.set()
            tc = MagicMock()
            tc.function.name = "get_current_time"
            tc.function.arguments = {}
            return _make_llm_response(tool_calls=[tc])

        llm.client.chat.side_effect = delayed_tool_response
        res = agent.run("Check disk storage and time", cancel_event=cancel_ev)
        self.assertEqual(res.response, "")
        self.assertEqual(res.tool_results, [])

        # Duplicate / stale mic sequence frames rejected by coordinator.
        fake_stream = MagicMock()
        fake_stream.is_running = True
        f1 = AudioChunk(np.zeros(512, dtype=np.int16), sequence=10, input_overflow=False)
        f_dup = AudioChunk(np.zeros(512, dtype=np.int16), sequence=10, input_overflow=False)
        f2 = AudioChunk(np.zeros(512, dtype=np.int16), sequence=11, input_overflow=False)
        fake_stream.read.side_effect = [f1, f_dup, f2]
        coord = FullDuplexAudioCoordinator(fake_stream)
        self.assertEqual(coord.read_block().sequence, 10)
        self.assertIsNone(coord.read_block())  # Duplicate dropped!
        self.assertEqual(coord.read_block().sequence, 11)

    def test_dynamic_tool_selection_context_budget_and_true_streaming(self):
        agent, llm, registry, memory = self._build_full_agent()

        # 1. Pure conceptual question selects 0 tools -> uses TRUE token streaming (stream=True)!
        llm.client.chat.return_value = iter([
            _make_stream_chunk("Machine learning "),
            _make_stream_chunk("finds patterns.", done=True),
        ])
        metrics = LLMStreamMetrics()
        tokens = list(agent.generate_stream("Explain machine learning.", metrics=metrics))
        self.assertEqual(tokens, ["Machine learning ", "finds patterns."])
        _, call_kwargs = llm.client.chat.call_args
        self.assertTrue(call_kwargs["stream"])
        self.assertNotIn("tools", call_kwargs)
        self.assertLess(ContextBudgetManager.estimate_total_tokens(call_kwargs["messages"], []), 3800)

        # 2. Domain query ("How much RAM is Chrome using?") picks ONLY small relevant schemas (not all 38).
        proc_schemas = ContextToolSelector.select_read_only_schemas("How much RAM is Chrome using?", registry)
        self.assertTrue(0 < len(proc_schemas) < registry.tool_count)

        # 3. Context budgeting prevents >4096 overflow even with oversized history + huge directory listing + large user query!
        for i in range(6):
            memory.add_turn(f"Question {i} " + ("x" * 180), f"Answer {i} " + ("y" * 180))

        huge_dir_payload = {
            "success": True,
            "tool_name": "list_directory",
            "data": {
                "status": "listed",
                "entries": [{"name": f"file_{i}.txt", "is_dir": False, "size_bytes": i * 100} for i in range(40)],
            },
        }
        compacted = ContextBudgetManager.compact_tool_result("list_directory", huge_dir_payload)
        self.assertLessEqual(len(compacted["data"]["entries"]), 8)
        self.assertTrue(compacted["data"]["truncated_for_context"])

        oversized_msgs = [
            {"role": "system", "content": "System " + ("s" * 2000)},
            *memory.get_messages(),
            {"role": "user", "content": "Huge prompt " + ("u" * 12000)},
        ]
        all_schemas = [t.to_schema() for t in registry.list_tools()]
        budgeted = ContextBudgetManager.budget_messages(oversized_msgs, schemas=all_schemas[:6], num_ctx=4096, num_predict=256)
        self.assertLessEqual(ContextBudgetManager.estimate_total_tokens(budgeted, all_schemas[:6]), 4096 - 256)


if __name__ == "__main__":
    unittest.main()
