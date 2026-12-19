import os
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, Mock, patch

from desktop.app_matcher import ApplicationMatcher
from desktop.discovery import Application, ApplicationDiscovery
from desktop.file_discovery import FileLocationDiscovery
from desktop.file_manager import FileManager
from desktop.file_search import FileSearchEngine
from desktop.window_manager import WindowInfo, WindowManager
from desktop.process_manager import ProcessManager
from intelligence.agent import FridayAgent
from intelligence.command_router import CommandRouter
from intelligence.conversation import ConversationMemory
from intelligence.llm import LocalLLM
from tools.application_tools import register_application_tools
from tools.executor import ToolExecutor
from tools.file_tools import register_file_tools
from tools.permissions import PermissionManager
from tools.registry import ToolRegistry
from tools.window_tools import register_window_tools


def _make_llm_response(text="", tool_calls=None):
    message = MagicMock()
    message.content = text
    message.tool_calls = tool_calls or []
    message.model_dump.return_value = {"role": "assistant", "content": text}
    resp = MagicMock()
    resp.message = message
    return resp


class TestFileDiscoveryAndSearch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.desktop = self.root / "OneDrive" / "Desktop"
        self.documents = self.root / "OneDrive" / "Documents"
        self.downloads = self.root / "Downloads"
        self.projects = self.root / "Projects"
        self.friday_dir = self.projects / "FRIDAY"
        self.portfolio_dir = self.projects / "Portfolio"
        for d in (self.desktop, self.documents, self.downloads, self.friday_dir, self.portfolio_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Excluded folders should be skipped cleanly.
        git_dir = self.friday_dir / ".git"
        venv_dir = self.friday_dir / ".venv"
        git_dir.mkdir()
        venv_dir.mkdir()
        (git_dir / "config.py").write_text("# ignored git", encoding="utf-8")
        (venv_dir / "site.py").write_text("# ignored venv", encoding="utf-8")

        # Create realistic sample files with controlled modification timestamps.
        self.resume_old = self.documents / "Resume_old.docx"
        self.resume_pdf = self.documents / "Resume.pdf"
        self.resume_dl = self.downloads / "Adwaith_Resume.pdf"
        self.notes = self.documents / "Notes.txt"
        self.excel = self.desktop / "Budget.xlsx"
        self.py_file = self.friday_dir / "main.py"

        for f in (self.resume_old, self.resume_pdf, self.resume_dl, self.notes, self.excel, self.py_file):
            f.write_text("sample content", encoding="utf-8")

        os.utime(self.resume_old, (1000.0, 1000.0))
        os.utime(self.resume_pdf, (2000.0, 2000.0))
        os.utime(self.resume_dl, (3000.0, 3000.0))

        self.discovery = FileLocationDiscovery(
            project_roots=[self.projects],
            app_base_dir=self.root / "FakeAppInstall" / "FRIDAY",
        )
        # Patch known folders to temporary OneDrive-redirected directories.
        self.known_patch = patch.object(
            self.discovery,
            "get_known_folders",
            return_value={
                "desktop": self.desktop,
                "documents": self.documents,
                "downloads": self.downloads,
                "pictures": self.root / "Pictures",
                "videos": self.root / "Videos",
                "music": self.root / "Music",
                "home": self.root,
                "friday_project": self.friday_dir,
                "projects_root": self.projects,
            },
        )
        self.known_patch.start()
        self.search = FileSearchEngine(
            discovery=self.discovery,
            cache_seconds=30.0,
            enable_windows_search_index=False,
        )

    def tearDown(self):
        self.known_patch.stop()
        self.tmp.cleanup()

    def test_redirected_known_folders_and_safety_checks(self):
        resolved_desk = self.discovery.resolve_named_location("my desktop folder")
        resolved_docs = self.discovery.resolve_named_location("Documents")
        self.assertEqual(resolved_desk, self.desktop)
        self.assertEqual(resolved_docs, self.documents)

        # Reserved names, traversal, ADS, system and profile roots must be rejected.
        self.assertFalse(self.discovery.validate_safe_filename("CON.txt")[0])
        self.assertFalse(self.discovery.validate_safe_filename("bad?.txt")[0])
        self.assertTrue(self.discovery.has_unsafe_path_syntax(r"..\secret.txt")[0])
        self.assertTrue(self.discovery.has_unsafe_path_syntax(r"C:\test\a.txt:hidden")[0])
        self.assertTrue(self.discovery.is_protected_path(Path(r"C:\Windows\System32"))[0])
        self.assertTrue(self.discovery.is_protected_path(Path("C:\\"))[0])
        self.assertTrue(self.discovery.is_protected_path(self.root)[0])

    def test_exact_partial_extension_latest_and_skipped_dirs(self):
        exact = self.search.search(query="Resume.pdf")
        self.assertEqual(exact.status, "found")
        self.assertEqual(exact.entries[0].path, str(self.resume_pdf))

        partial_multi = self.search.search(query="resume")
        self.assertEqual(partial_multi.status, "multiple_matches")
        self.assertEqual(len(partial_multi.entries), 3)

        latest = self.search.search(query="resume", sort_by="latest")
        self.assertEqual(latest.status, "found")
        self.assertEqual(latest.entries[0].path, str(self.resume_dl))

        py_files = self.search.search(query="", location="projects", file_category="python", item_type="file")
        names = [e.name for e in py_files.entries]
        self.assertIn("main.py", names)
        self.assertNotIn("config.py", names)
        self.assertNotIn("site.py", names)

    def test_cache_revalidation_deadline_limits_cancellation_and_errors(self):
        r1 = self.search.search(query="Budget.xlsx")
        self.assertFalse(r1.from_cache)
        r2 = self.search.search(query="Budget.xlsx")
        self.assertTrue(r2.from_cache)

        # Disappearing cached file invalidates cache hit and triggers fresh search.
        self.excel.unlink()
        r3 = self.search.search(query="Budget.xlsx")
        self.assertFalse(r3.from_cache)
        self.assertEqual(r3.status, "not_found")

        # Cancel event stops search safely.
        ev = Event()
        ev.set()
        canceled = self.search.search(query="Budget", cancel_event=ev, use_cache=False)
        self.assertEqual(canceled.status, "canceled")

        # Tight deadline/limit marks search partial.
        limited = self.search.search(query="", max_visited=1, use_cache=False)
        self.assertTrue(limited.partial)

        # Result limit marks partial.
        capped = self.search.search(query="", max_results=1, use_cache=False)
        self.assertTrue(capped.partial)
        self.assertEqual(len(capped.entries), 1)

        # Inaccessible directory handled gracefully without crashing.
        with patch("desktop.file_search.os.scandir", side_effect=PermissionError("Access denied")):
            inacc = self.search.search(query="anything", use_cache=False)
            self.assertEqual(inacc.status, "partial_not_found")
            self.assertTrue(inacc.partial)

    def test_symlink_or_junction_loop_never_followed(self):
        link_path = self.downloads / "loop_link"
        with patch.object(FileLocationDiscovery, "is_reparse_or_symlink", side_effect=lambda p: p == link_path):
            res = self.search.search(query="loop_link", location="downloads", use_cache=False)
            self.assertEqual(res.status, "not_found")


class TestFileOperationsSecurityAndIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.desktop = self.root / "Desktop"
        self.documents = self.root / "Documents"
        self.downloads = self.root / "Downloads"
        self.projects = self.root / "Projects"
        self.friday_dir = self.projects / "FRIDAY"
        for d in (self.desktop, self.documents, self.downloads, self.friday_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.resume_old = self.documents / "Resume_old.docx"
        self.resume_pdf = self.documents / "Resume.pdf"
        self.resume_dl = self.downloads / "Resume_latest.pdf"
        for f in (self.resume_old, self.resume_pdf, self.resume_dl):
            f.write_text("resume bytes", encoding="utf-8")
        os.utime(self.resume_old, (1000.0, 1000.0))
        os.utime(self.resume_pdf, (2000.0, 2000.0))
        os.utime(self.resume_dl, (3000.0, 3000.0))

        self.discovery = FileLocationDiscovery(
            project_roots=[self.projects],
            app_base_dir=self.root / "FRIDAY_APP_RUNTIME",
        )
        self.known_patch = patch.object(
            self.discovery,
            "get_known_folders",
            return_value={
                "desktop": self.desktop,
                "documents": self.documents,
                "downloads": self.downloads,
                "pictures": self.root / "Pictures",
                "videos": self.root / "Videos",
                "music": self.root / "Music",
                "home": self.root,
                "friday_project": self.friday_dir,
                "projects_root": self.projects,
            },
        )
        self.known_patch.start()

    def tearDown(self):
        self.known_patch.stop()
        self.tmp.cleanup()

    def _build_stack(self):
        app_disc = Mock(spec=ApplicationDiscovery)
        app_disc.discover.return_value = [
            Application(
                name="Google Chrome",
                launch_path=r"C:\Apps\Chrome\chrome.exe",
                source="start_menu",
                executable_path=r"C:\Apps\Chrome\chrome.exe",
                executable_name="chrome.exe",
            ),
            Application(
                name="Visual Studio Code",
                launch_path=r"C:\Apps\VSCode\Code.exe",
                source="start_menu",
                executable_path=r"C:\Apps\VSCode\Code.exe",
                executable_name="Code.exe",
            ),
        ]
        app_disc.get_invalid_applications.return_value = []
        app_disc.validate_application.return_value = ("valid", "")

        pm = ProcessManager(discovery=app_disc)
        wm = WindowManager(process_manager=pm, discovery=app_disc)

        from desktop.app_manager import ApplicationManager

        am = ApplicationManager(app_disc, ApplicationMatcher(), pm, wm)
        search_engine = FileSearchEngine(discovery=self.discovery, enable_windows_search_index=False)
        fm = FileManager(
            discovery=self.discovery,
            search_engine=search_engine,
            app_discovery=app_disc,
            app_matcher=ApplicationMatcher(),
        )

        registry = ToolRegistry()
        register_application_tools(registry, am)
        register_window_tools(registry, wm)
        register_file_tools(registry, fm)

        permissions = PermissionManager()
        executor = ToolExecutor(registry=registry, permissions=permissions)

        with patch("intelligence.llm.Client"):
            llm = LocalLLM(memory=ConversationMemory())
            llm.client.chat.return_value = _make_llm_response("Okay.")

        agent = FridayAgent(
            llm=llm,
            registry=registry,
            executor=executor,
            command_router=CommandRouter(known_apps_provider=am.list_applications),
            window_manager=wm,
            file_manager=fm,
        )
        return agent, llm, fm, wm, permissions, executor

    def test_app_vs_file_vs_window_routing_and_safety_guards(self):
        agent, _, _, _, _, _ = self._build_stack()
        router = agent.command_router

        self.assertEqual(router.route("Open Chrome").tool_name, "open_application")
        self.assertEqual(router.route("Close Chrome").tool_name, "prepare_close_window")
        self.assertEqual(router.route("Open Downloads").tool_name, "open_file_or_folder")
        self.assertEqual(router.route("Find Resume.pdf").tool_name, "search_files")
        self.assertEqual(router.route("Open FRIDAY in VS Code").tool_name, "open_folder_in_editor")
        self.assertEqual(router.route("Delete Resume.pdf").tool_name, "prepare_recycle_file")

        # Negative, hypothetical, bulk, and compound commands must never execute mutations.
        blocked = [
            "Don't delete my resume.",
            "How do I delete a file?",
            "What happens if I move this folder?",
            "Delete my resume if it is old.",
            "Delete all my files.",
            "Copy this file and delete the original.",
        ]
        for phrase in blocked:
            with self.subTest(phrase=phrase):
                res = agent.run(phrase)
                self.assertEqual(res.tool_results, [])

    def test_multi_file_selection_context_copy_and_info(self):
        agent, _, _, _, _, _ = self._build_stack()

        # Multiple matches -> ask user -> select latest -> open & copy & size.
        r1 = agent.run("Find resume")
        self.assertEqual(r1.iterations, 0)
        self.assertIn("Which one", r1.response)

        # Generic Yes does not pick arbitrarily.
        r_yes = agent.run("Yes")
        self.assertIn("Which one", r_yes.response)

        r2 = agent.run("The latest one")
        self.assertIn("Resume_latest.pdf", r2.response)

        with patch("desktop.file_manager.os.startfile") as start_mock:
            r3 = agent.run("Open it")
            self.assertEqual(r3.response, "Opening Resume_latest.pdf.")
            start_mock.assert_called_once_with(str(self.resume_dl))

        # Copy already selected file to Desktop.
        r4 = agent.run("Copy it to Desktop")
        self.assertIn("copied Resume_latest.pdf to Desktop", r4.response)
        self.assertTrue((self.desktop / "Resume_latest.pdf").is_file())

        # Destination conflict prevents overwrite.
        r4_dup = agent.run("Copy it to Desktop")
        self.assertIn("won't overwrite", r4_dup.response)

        r5 = agent.run("How large is this file?")
        self.assertIn("12 bytes", r5.response)

    def test_pronoun_ambiguity_between_app_and_file(self):
        agent, _, _, wm, _, _ = self._build_stack()
        chrome_win = WindowInfo(301, 401, "Home", "chrome.exe", False, False)

        with (
            patch.object(wm, "find_application_windows", return_value=[chrome_win]),
            patch.object(wm, "_validate_window", return_value=True),
            patch("desktop.window_manager.win32gui.IsIconic", return_value=False),
            patch("desktop.window_manager.win32gui.SetForegroundWindow"),
            patch("desktop.window_manager.win32gui.GetForegroundWindow", return_value=301),
            patch.object(wm, "get_active_window", return_value=None),
        ):
            agent.run("Open Chrome")

        # Now find one exact file so both Chrome AND Resume.pdf are fresh.
        single_file = self.documents / "UniqueSpec.pdf"
        single_file.write_text("spec", encoding="utf-8")
        agent.run("Find UniqueSpec.pdf")

        r_amb = agent.run("Open it")
        self.assertIn("Google Chrome", r_amb.response)
        self.assertIn("UniqueSpec.pdf", r_amb.response)

    def test_folder_and_empty_file_creation_active_file_block_and_editor(self):
        agent, _, fm, _, _, _ = self._build_stack()

        r_dir = agent.run("Create a folder called FRIDAY Test on my desktop")
        self.assertEqual(r_dir.response, "Created the folder FRIDAY Test in Desktop.")
        created_dir = self.desktop / "FRIDAY Test"
        self.assertTrue(created_dir.is_dir())

        r_file = agent.run("Create a text file called Notes.txt inside my selected folder")
        self.assertIn("Created Notes.txt", r_file.response)
        self.assertTrue((created_dir / "Notes.txt").is_file())

        # Overwrite attempt refused.
        r_dup = agent.run("Create an empty file called Notes.txt")
        self.assertIn("won't overwrite", r_dup.response)

        # Active/script extensions blocked from automatic open.
        script = self.downloads / "danger.ps1"
        script.write_text("Write-Host 1", encoding="utf-8")
        with patch("desktop.file_manager.os.startfile") as start_mock:
            blocked = fm.open_item(target_path=str(script))
            self.assertEqual(blocked["status"], "unsafe_file_type")
            start_mock.assert_not_called()

        # Opening FRIDAY project in VS Code uses validated exe and list args (no shell=True).
        with (
            patch("desktop.file_manager.Path.exists", return_value=True),
            patch("desktop.file_manager.subprocess.Popen") as popen_mock,
        ):
            r_ed = agent.run("Open FRIDAY in VS Code")
            self.assertEqual(r_ed.response, "Opening FRIDAY in Visual Studio Code.")
            popen_mock.assert_called_once()
            _, kwargs = popen_mock.call_args
            self.assertFalse(kwargs.get("shell", False))

    def test_move_rename_recycle_confirmation_security_and_failures(self):
        agent, _, fm, _, permissions, executor = self._build_stack()

        target = self.downloads / "Draft.txt"
        target.write_text("hello draft", encoding="utf-8")

        # Direct confirmation-required calls without authorization MUST fail.
        for tool_name, args in (
            ("move_file_or_folder", {"source_path": str(target), "destination_path": str(self.desktop / "Draft.txt")}),
            ("rename_file_or_folder", {"source_path": str(target), "destination_path": str(self.downloads / "New.txt")}),
            ("recycle_file_or_folder", {"source_path": str(target)}),
        ):
            self.assertFalse(executor.execute(tool_name, args).success)
            self.assertFalse(agent._execute_agent_tool(tool_name, args).success)

        # Rename with confirmation.
        r_ren1 = agent.run("Rename Draft.txt to Final.txt")
        self.assertEqual(r_ren1.response, "Should I rename Draft.txt to Final.txt?")
        self.assertTrue(target.exists())

        r_ren2 = agent.run("Yes")
        self.assertEqual(r_ren2.response, "Renamed Draft.txt to Final.txt.")
        renamed = self.downloads / "Final.txt"
        self.assertTrue(renamed.exists())
        self.assertFalse(target.exists())

        # Move to Desktop with confirmation.
        r_mv1 = agent.run("Move Final.txt to Desktop")
        self.assertIn("Should I move Final.txt to Desktop", r_mv1.response)
        r_mv2 = agent.run("Yes")
        moved = self.desktop / "Final.txt"
        self.assertTrue(moved.exists())

        # Deletion via Recycle Bin only (never os.remove / unlink / rmtree), with rejection & approval.
        r_del_prep = agent.run("Delete Final.txt")
        self.assertIn("Recycle Bin", r_del_prep.response)
        r_del_no = agent.run("No")
        self.assertEqual(r_del_no.response, "Understood. I'll leave the file unchanged.")
        self.assertTrue(moved.exists())

        # Identity change before confirmation aborts deletion.
        agent.run("Delete Final.txt")
        moved.write_text("modified externally afterwards", encoding="utf-8")
        os.utime(moved, (time.time() + 10, time.time() + 10))
        r_changed = agent.run("Yes")
        self.assertIn("changed", r_changed.response.lower())
        self.assertTrue(moved.exists())

        # Confirmation expiration, session reset, and replacement command.
        agent._CLOSE_TTL_SECONDS = 0.05
        agent.run("Delete Final.txt")
        time.sleep(0.07)
        r_exp = agent.run("Yes")
        self.assertEqual(r_exp.response, "That confirmation has expired.")

        agent._CLOSE_TTL_SECONDS = 30.0
        agent.run("Delete Final.txt")
        agent.reset_session()
        agent.run("Yes")
        self.assertTrue(moved.exists())

        agent.run("Delete Final.txt")
        agent.run("Find Resume.pdf")
        agent.run("Yes")
        self.assertTrue(moved.exists())

        # Valid confirmed Recycle Bin execution uses SHFileOperation(FO_DELETE, FOF_ALLOWUNDO), no permanent delete.
        def fake_shfileop(op_tuple):
            _, _, p, _, flags, _, _ = op_tuple
            # Emulate Recycle Bin removing source file without os.remove fallback.
            Path(p).unlink()
            return (0, False)

        with (
            patch("win32com.shell.shell.SHFileOperation", side_effect=fake_shfileop) as sh_mock,
            patch("desktop.file_manager.os.remove") as rm_mock,
        ):
            agent.run("Delete Final.txt")
            r_ok = agent.run("Yes")
            self.assertEqual(r_ok.response, "Final.txt was moved to the Recycle Bin.")
            sh_mock.assert_called_once()
            rm_mock.assert_not_called()

        # Unavailable Recycle Bin fails safely without permanently deleting file.
        protected_test_file = self.downloads / "KeepMe.txt"
        protected_test_file.write_text("safe", encoding="utf-8")
        with patch("win32com.shell.shell.SHFileOperation", side_effect=RuntimeError("Shell error")):
            fail_res = fm.recycle_item(str(protected_test_file))
            self.assertEqual(fail_res["status"], "recycle_failed")
            self.assertTrue(protected_test_file.exists())


if __name__ == "__main__":
    unittest.main()
