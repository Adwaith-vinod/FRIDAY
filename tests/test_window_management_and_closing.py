import io
import os
import time
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import win32con
import win32gui

from desktop.app_manager import ApplicationManager
from desktop.app_matcher import ApplicationMatcher
from desktop.discovery import Application, ApplicationDiscovery
from desktop.process_manager import ProcessInfo, ProcessManager
from desktop.window_manager import WindowInfo, WindowManager
from intelligence.agent import FridayAgent
from intelligence.command_router import CommandRouter
from intelligence.conversation import ConversationMemory
from intelligence.llm import LocalLLM
from intelligence.pending_actions import PendingActionManager
from tools.application_tools import register_application_tools
from tools.executor import ToolExecutor
from tools.permissions import PermissionManager
from tools.process_tools import register_process_tools
from tools.registry import ToolRegistry
from tools.window_tools import register_window_tools


def _make_llm_response(content="Okay."):
    msg = Mock()
    msg.content = content
    msg.tool_calls = []
    msg.model_dump.return_value = {"role": "assistant", "content": content}
    resp = Mock()
    resp.message = msg
    return resp


class TestWindowOperationsAndNavigation(unittest.TestCase):
    def setUp(self):
        self.process_manager = ProcessManager()
        self.manager = WindowManager(self.process_manager)
        self.win1 = WindowInfo(
            hwnd=101,
            pid=201,
            title="YouTube - Google Chrome",
            process_name="chrome.exe",
            is_minimized=False,
            is_maximized=False,
            process_create_time=1000.0,
            executable_path=r"C:\Apps\Chrome\chrome.exe",
            thread_id=301,
        )
        self.win2 = WindowInfo(
            hwnd=102,
            pid=202,
            title="Docs - Google Chrome",
            process_name="chrome.exe",
            is_minimized=False,
            is_maximized=False,
            process_create_time=1001.0,
            executable_path=r"C:\Apps\Chrome\chrome.exe",
            thread_id=302,
        )

    def test_restore_previously_maximized_window_and_explicit_normal_size(self):
        minimized_was_max = WindowInfo(
            hwnd=101,
            pid=201,
            title="Untitled - Notepad",
            process_name="notepad.exe",
            is_minimized=True,
            is_maximized=False,
        )
        with (
            patch.object(self.manager, "_select_window", return_value=(minimized_was_max, None)),
            patch.object(self.manager, "_validate_window", return_value=True),
            patch("desktop.window_manager.win32gui.ShowWindow") as show_mock,
            patch("desktop.window_manager.win32gui.IsIconic", return_value=False),
            patch(
                "desktop.window_manager.win32gui.GetWindowPlacement",
                return_value=(0, win32con.SW_SHOWMAXIMIZED, (0, 0), (0, 0), (0, 0, 800, 600)),
            ),
        ):
            res = self.manager.restore_window("Notepad", normal_size=False)
            self.assertEqual(res["status"], "restored")
            show_mock.assert_called_once_with(101, win32con.SW_RESTORE)

        # Explicit normal size uses SW_SHOWNORMAL and checks not maximized.
        maximized_win = WindowInfo(
            hwnd=101,
            pid=201,
            title="Untitled - Notepad",
            process_name="notepad.exe",
            is_minimized=False,
            is_maximized=True,
        )
        with (
            patch.object(self.manager, "_select_window", return_value=(maximized_win, None)),
            patch.object(self.manager, "_validate_window", return_value=True),
            patch("desktop.window_manager.win32gui.ShowWindow") as show_mock,
            patch("desktop.window_manager.win32gui.IsIconic", return_value=False),
            patch(
                "desktop.window_manager.win32gui.GetWindowPlacement",
                return_value=(0, win32con.SW_SHOWNORMAL, (0, 0), (0, 0), (0, 0, 800, 600)),
            ),
        ):
            res = self.manager.restore_window("Notepad", normal_size=True)
            self.assertEqual(res["status"], "restored")
            show_mock.assert_called_once_with(101, win32con.SW_SHOWNORMAL)

    def test_validate_window_rejects_create_time_and_thread_mismatch(self):
        changed_ct = WindowInfo(
            hwnd=101,
            pid=201,
            title="Different Process",
            process_name="chrome.exe",
            is_minimized=False,
            is_maximized=False,
            process_create_time=9999.0,
            executable_path=r"C:\Apps\Chrome\chrome.exe",
            thread_id=301,
        )
        with (
            patch("desktop.window_manager.win32gui.IsWindow", return_value=True),
            patch.object(self.manager, "_get_window_info", return_value=changed_ct),
        ):
            self.assertFalse(self.manager._validate_window(self.win1))

        changed_tid = WindowInfo(
            hwnd=101,
            pid=201,
            title="Different Thread",
            process_name="chrome.exe",
            is_minimized=False,
            is_maximized=False,
            process_create_time=1000.0,
            executable_path=r"C:\Apps\Chrome\chrome.exe",
            thread_id=999,
        )
        with (
            patch("desktop.window_manager.win32gui.IsWindow", return_value=True),
            patch.object(self.manager, "_get_window_info", return_value=changed_tid),
        ):
            self.assertFalse(self.manager._validate_window(self.win1))

    def test_show_desktop_and_switch_previous_window(self):
        shell_mock = Mock()
        with (
            patch("pythoncom.CoInitialize", return_value=0),
            patch("pythoncom.CoUninitialize"),
            patch("win32com.client.Dispatch", return_value=shell_mock),
            patch.object(self.manager, "capture_foreground_context"),
        ):
            self.manager._last_foreground_window = self.win1
            with (
                patch.object(self.manager, "_validate_window", return_value=True),
                patch("desktop.window_manager.win32gui.IsIconic", return_value=True),
            ):
                res = self.manager.show_desktop()
                self.assertEqual(res["status"], "desktop_shown")
                shell_mock.MinimizeAll.assert_called_once()

        # Track foreground transitions (excluding FRIDAY's own PID) and switch back.
        friday_win = WindowInfo(999, os.getpid(), "FRIDAY", "python.exe", False, False)
        with (
            patch.object(self.manager, "get_active_window", side_effect=[self.win1, friday_win, self.win2]),
            patch.object(self.manager, "_validate_window", return_value=True),
        ):
            self.manager.capture_foreground_context()
            self.manager.capture_foreground_context()  # FRIDAY's own PID ignored
            self.manager.capture_foreground_context()
            self.assertEqual(self.manager._previous_window.hwnd, self.win1.hwnd)

        with (
            patch.object(self.manager, "_validate_window", return_value=True),
            patch("desktop.window_manager.win32gui.IsIconic", return_value=False),
            patch.object(self.manager, "get_active_window", return_value=self.win2),
            patch("desktop.window_manager.win32gui.SetForegroundWindow") as fg_mock,
            patch("desktop.window_manager.win32gui.GetForegroundWindow", return_value=self.win1.hwnd),
        ):
            res_prev = self.manager.switch_previous_window()
            self.assertEqual(res_prev["status"], "focused")
            self.assertEqual(res_prev["application"], "Google Chrome")
            fg_mock.assert_called_once_with(self.win1.hwnd)


class TestCloseSecurityAndMultiTurnIntegration(unittest.TestCase):
    def _build_stack(self, apps=None):
        if apps is None:
            apps = [
                Application(
                    name="Google Chrome",
                    launch_path=r"C:\Apps\Chrome\chrome.exe",
                    source="start_menu",
                    executable_path=r"C:\Apps\Chrome\chrome.exe",
                    executable_name="chrome.exe",
                ),
                Application(
                    name="Notepad",
                    launch_path=r"C:\Windows\notepad.exe",
                    source="system_path",
                    executable_path=r"C:\Windows\notepad.exe",
                    executable_name="notepad.exe",
                ),
                Application(
                    name="Brave",
                    launch_path=r"C:\Apps\Brave\brave.exe",
                    source="start_menu",
                    executable_path=r"C:\Apps\Brave\brave.exe",
                    executable_name="brave.exe",
                ),
                Application(
                    name="Spotify",
                    launch_path=r"C:\Apps\Spotify\Spotify.exe",
                    source="start_menu",
                    executable_path=r"C:\Apps\Spotify\Spotify.exe",
                    executable_name="Spotify.exe",
                ),
                Application(
                    name="Visual Studio Code",
                    launch_path=r"C:\Apps\VSCode\Code.exe",
                    source="start_menu",
                    executable_path=r"C:\Apps\VSCode\Code.exe",
                    executable_name="Code.exe",
                ),
                Application(
                    name="Excel",
                    launch_path=r"C:\Apps\Office\EXCEL.EXE",
                    source="start_menu",
                    executable_path=r"C:\Apps\Office\EXCEL.EXE",
                    executable_name="EXCEL.EXE",
                ),
                Application(
                    name="Discord",
                    launch_path=r"C:\Apps\Discord\Discord.exe",
                    source="start_menu",
                    executable_path=r"C:\Apps\Discord\Discord.exe",
                    executable_name="Discord.exe",
                ),
            ]

        discovery = Mock(spec=ApplicationDiscovery)
        discovery.discover.return_value = apps
        discovery.get_invalid_applications.return_value = []
        discovery.validate_application.return_value = ("valid", "")

        process_manager = ProcessManager(discovery=discovery)
        window_manager = WindowManager(process_manager=process_manager, discovery=discovery)
        app_manager = ApplicationManager(
            discovery=discovery,
            matcher=ApplicationMatcher(),
            process_manager=process_manager,
            window_manager=window_manager,
        )

        registry = ToolRegistry()
        register_application_tools(registry, app_manager)
        register_process_tools(registry, process_manager, window_manager)
        register_window_tools(registry, window_manager)

        permissions = PermissionManager()
        executor = ToolExecutor(registry=registry, permissions=permissions)

        with patch("intelligence.llm.Client"):
            llm = LocalLLM(memory=ConversationMemory())
            llm.client.chat.return_value = _make_llm_response("Okay.")

        agent = FridayAgent(
            llm=llm,
            registry=registry,
            executor=executor,
            command_router=CommandRouter(known_apps_provider=app_manager.list_applications),
            window_manager=window_manager,
        )
        return agent, llm, window_manager, process_manager, permissions, executor

    def test_window_command_routing_and_safety_guards(self):
        agent, llm, wm, pm, _, _ = self._build_stack()
        router = agent.command_router

        valid = [
            ("Minimize Chrome", "minimize_window", "chrome"),
            ("Minimise Brave", "minimize_window", "brave"),
            ("Minimize, Chrome.", "minimize_window", "chrome"),
            ("Could you please minimize Chrome?", "minimize_window", "chrome"),
            ("MaximizeNotepad", "maximize_window", "notepad"),
            ("Make Brave full size", "maximize_window", "brave"),
            ("Restore Chrome", "restore_window", "chrome"),
            ("Return Brave to normal size", "restore_window", "brave"),
            ("Switch to, Brave.", "focus_window", "brave"),
            ("Bring Visual Studio Code to the front, please.", "focus_window", "visual studio code"),
            ("Go to Excel", "focus_window", "excel"),
            ("CloseChrome", "prepare_close_window", "chrome"),
            ("Exit Brave", "prepare_close_window", "brave"),
            ("Quit Discord", "prepare_close_window", "discord"),
        ]
        for phrase, expected_tool, expected_app in valid:
            with self.subTest(phrase=phrase):
                routed = router.route(phrase)
                self.assertIsNotNone(routed, f"Failed to route: {phrase}")
                self.assertEqual(routed.tool_name, expected_tool)
                self.assertEqual(routed.arguments["app_name"], expected_app)

        self.assertEqual(router.route("Show desktop").tool_name, "show_desktop")
        self.assertEqual(router.route("Switch back to the previous application").tool_name, "switch_previous_window")

        # Unsafe / negative / hypothetical / conditional / compound inputs must not execute tools.
        blocked = [
            "Don't close Chrome.",
            "Never close Notepad.",
            "How do I minimize Chrome?",
            "What happens if I close Brave?",
            "Explain how to maximize a window.",
            "Close Chrome if Spotify is running.",
            "Close Chrome and Notepad.",
            "I don't want you to close Chrome.",
        ]
        with (
            patch("desktop.window_manager.win32gui.PostMessage") as post_mock,
            patch("desktop.window_manager.win32gui.ShowWindow") as show_mock,
            patch("desktop.app_manager.os.startfile") as start_mock,
        ):
            for phrase in blocked:
                with self.subTest(blocked=phrase):
                    self.assertIsNone(router.route(phrase))
                    res = agent.run(phrase)
                    self.assertEqual(res.tool_results, [])
            post_mock.assert_not_called()
            show_mock.assert_not_called()
            start_mock.assert_not_called()

    def test_close_confirmation_workflow_and_authorization_security(self):
        agent, llm, wm, _, permissions, executor = self._build_stack()
        notepad = WindowInfo(
            hwnd=5001,
            pid=6001,
            title="Untitled - Notepad",
            process_name="notepad.exe",
            is_minimized=False,
            is_maximized=False,
            process_create_time=2000.0,
            executable_path=r"C:\Windows\notepad.exe",
            thread_id=7001,
        )

        # Direct close_window without confirmation authorization MUST fail.
        unauth = executor.execute("close_window", {"app_name": "Notepad", "hwnd": 5001, "expected_pid": 6001})
        self.assertFalse(unauth.success)

        # LLM fallback cannot call close_window or minimize_window.
        llm.client.chat.side_effect = [
            _make_llm_response(),
        ]
        blocked_res = agent._execute_agent_tool("close_window", {"app_name": "Notepad", "hwnd": 5001, "expected_pid": 6001})
        self.assertFalse(blocked_res.success)

        buf = io.StringIO()
        with (
            redirect_stdout(buf),
            patch.object(wm, "find_application_windows", return_value=[notepad]),
            patch.object(wm, "_validate_window", return_value=True) as validate_mock,
            patch("desktop.window_manager.win32gui.PostMessage") as post_mock,
            patch("desktop.window_manager.sleep"),
        ):
            # Step 1: Close Notepad -> prepares without posting WM_CLOSE.
            r1 = agent.run("Close Notepad")
            self.assertEqual(r1.response, "Should I close Notepad?")
            self.assertEqual(r1.iterations, 0)
            post_mock.assert_not_called()

            # Step 2: Yes -> posts WM_CLOSE (stays open -> close_requested, e.g. unsaved text).
            r2 = agent.run("Yes")
            self.assertEqual(r2.response, "I've requested Notepad to close.")
            self.assertEqual(r2.iterations, 0)
            post_mock.assert_called_once_with(5001, win32con.WM_CLOSE, 0, 0)
            # Bounded verification: prepare (1) + confirm revalidation (1) + pre-close (1) + <= 4 poll checks.
            self.assertLessEqual(validate_mock.call_count, 7)

            # Duplicate "Yes" cannot close again.
            agent.run("Yes")
            self.assertEqual(post_mock.call_count, 1)

        # Authorization tokens must never appear in console logs or responses.
        logs = buf.getvalue()
        self.assertNotIn("token=", logs.lower())

        # Rejection prevents closure.
        with (
            patch.object(wm, "find_application_windows", return_value=[notepad]),
            patch.object(wm, "_validate_window", return_value=True),
            patch("desktop.window_manager.win32gui.PostMessage") as post_mock,
        ):
            agent.run("Close Notepad")
            r_no = agent.run("No")
            self.assertEqual(r_no.response, "Understood. I'll leave it open.")
            post_mock.assert_not_called()

        # Reused authorization token is rejected by PermissionManager.
        snap = wm._window_snapshot(notepad)
        auth = permissions.issue_close_authorization(snap, agent.pending_actions.current_session_id)
        with (
            patch.object(wm, "_validate_window", return_value=True),
            patch("desktop.window_manager.win32gui.PostMessage"),
            patch("desktop.window_manager.sleep"),
        ):
            first = executor.execute(
                "close_window",
                {
                    "app_name": "Notepad",
                    "hwnd": 5001,
                    "expected_pid": 6001,
                    "expected_create_time": 2000.0,
                    "expected_thread_id": 7001,
                    "expected_process_name": "notepad.exe",
                },
                authorization=auth,
            )
            self.assertTrue(first.success)
            reused = executor.execute(
                "close_window",
                {
                    "app_name": "Notepad",
                    "hwnd": 5001,
                    "expected_pid": 6001,
                    "expected_create_time": 2000.0,
                    "expected_thread_id": 7001,
                    "expected_process_name": "notepad.exe",
                },
                authorization=auth,
            )
            self.assertFalse(reused.success)

    def test_close_expiration_identity_change_session_reset_and_replacement(self):
        agent, _, wm, _, _, _ = self._build_stack()
        agent._CLOSE_TTL_SECONDS = 0.05
        notepad = WindowInfo(5001, 6001, "Untitled - Notepad", "notepad.exe", False, False, 2000.0, "", 7001)

        with (
            patch.object(wm, "find_application_windows", return_value=[notepad]),
            patch.object(wm, "_validate_window", return_value=True),
            patch("desktop.window_manager.win32gui.PostMessage") as post_mock,
        ):
            agent.run("Close Notepad")
            time.sleep(0.07)
            r_exp = agent.run("Yes")
            self.assertEqual(r_exp.response, "That confirmation has expired.")
            post_mock.assert_not_called()

            # Reset session clears pending close.
            agent._CLOSE_TTL_SECONDS = 30.0
            agent.run("Close Notepad")
            agent.reset_session()
            agent.run("Yes")
            post_mock.assert_not_called()

            # Replacement command invalidates pending close without touching real desktop windows.
            agent.run("Close Notepad")
            with (
                patch("pythoncom.CoInitialize", return_value=0),
                patch("pythoncom.CoUninitialize"),
                patch("win32com.client.Dispatch") as dispatch_mock,
                patch("desktop.window_manager.win32gui.GetForegroundWindow", return_value=0),
                patch("desktop.window_manager.win32gui.IsIconic", return_value=True),
            ):
                r_rep = agent.run("Show desktop")
                self.assertEqual(r_rep.response, "Showing the desktop.")
                dispatch_mock.return_value.MinimizeAll.assert_called_once()
            agent.run("Yes")
            post_mock.assert_not_called()

            # If a previously active window remains unminimized after MinimizeAll, report desktop_action_unconfirmed.
            wm._last_foreground_window = notepad
            with (
                patch("pythoncom.CoInitialize", return_value=0),
                patch("pythoncom.CoUninitialize"),
                patch("win32com.client.Dispatch"),
                patch.object(wm, "capture_foreground_context"),
                patch("desktop.window_manager.win32gui.IsIconic", return_value=False),
            ):
                r_unconf = agent.run("Show desktop")
                self.assertIn("couldn't verify all windows minimized", r_unconf.response)

        # Window identity change between prepare and confirm aborts closure.
        changed_notepad = WindowInfo(5001, 9999, "Replaced", "notepad.exe", False, False, 9999.0, "", 8888)
        with (
            patch.object(wm, "find_application_windows", side_effect=[[notepad], [changed_notepad]]),
            patch.object(wm, "_validate_window", return_value=True),
            patch("desktop.window_manager.win32gui.PostMessage") as post_mock,
        ):
            agent.run("Close Notepad")
            r_changed = agent.run("Yes")
            self.assertIn("changed", r_changed.response.lower())
            post_mock.assert_not_called()

    def test_multiple_window_selection_and_close(self):
        agent, _, wm, _, _, _ = self._build_stack()
        c1 = WindowInfo(801, 901, "YouTube - Google Chrome", "chrome.exe", False, False, 10.0, "", 11)
        c2 = WindowInfo(802, 902, "Docs - Google Chrome", "chrome.exe", False, False, 20.0, "", 12)

        with (
            patch.object(wm, "find_application_windows", return_value=[c1, c2]),
            patch.object(wm, "get_active_window", return_value=None),
            patch.object(wm, "_validate_window", side_effect=[True, True, True, False]),
            patch("desktop.window_manager.win32gui.PostMessage") as post_mock,
            patch("desktop.window_manager.sleep"),
        ):
            r1 = agent.run("Close Chrome")
            self.assertEqual(r1.response, "There are two Google Chrome windows. Which one should I close?")
            post_mock.assert_not_called()

            # Generic Yes must not pick an arbitrary window.
            r_yes_ambig = agent.run("Yes")
            self.assertIn("Which one", r_yes_ambig.response)
            post_mock.assert_not_called()

            r2 = agent.run("The second one")
            self.assertEqual(r2.response, "Should I close the second Google Chrome window?")
            post_mock.assert_not_called()

            r3 = agent.run("Yes")
            self.assertEqual(r3.response, "Closed Google Chrome.")
            post_mock.assert_called_once_with(802, win32con.WM_CLOSE, 0, 0)

    def test_contextual_it_and_this_window_workflows(self):
        agent, _, wm, _, _, _ = self._build_stack()
        chrome_win = WindowInfo(301, 401, "Home - Google Chrome", "chrome.exe", False, False)

        with (
            patch.object(wm, "find_application_windows", return_value=[chrome_win]),
            patch.object(wm, "get_active_window", return_value=None),
            patch.object(wm, "_validate_window", return_value=True),
            patch("desktop.window_manager.win32gui.ShowWindow"),
            patch("desktop.window_manager.win32gui.IsIconic", side_effect=[False, True, True]),
            patch("desktop.window_manager.win32gui.SetForegroundWindow"),
            patch("desktop.window_manager.win32gui.GetForegroundWindow", return_value=301),
            patch(
                "desktop.window_manager.win32gui.GetWindowPlacement",
                return_value=(0, win32con.SW_SHOWMINIMIZED, (0, 0), (0, 0), (0, 0, 800, 600)),
            ),
        ):
            r1 = agent.run("Open Chrome")
            self.assertEqual(r1.response, "Bringing Google Chrome to the front.")

            r2 = agent.run("Minimize it")
            self.assertEqual(r2.response, "Google Chrome is minimized.")

            r3 = agent.run("Bring it back")
            self.assertEqual(r3.response, "Bringing Google Chrome to the front.")

            r4 = agent.run("Close it")
            self.assertEqual(r4.response, "Should I close Google Chrome?")

        # Explicit "this window" resolves to active non-FRIDAY foreground window.
        with (
            patch.object(wm, "get_active_window", return_value=chrome_win),
            patch.object(wm, "find_application_windows", return_value=[chrome_win]),
            patch.object(wm, "_validate_window", return_value=True),
            patch("desktop.window_manager.win32gui.ShowWindow"),
            patch("desktop.window_manager.win32gui.IsIconic", return_value=False),
            patch(
                "desktop.window_manager.win32gui.GetWindowPlacement",
                return_value=(0, win32con.SW_SHOWMAXIMIZED, (0, 0), (0, 0), (0, 0, 800, 600)),
            ),
        ):
            r_fg = agent.run("Maximize this window")
            self.assertEqual(r_fg.response, "Google Chrome is maximized.")

        # Without context, "Minimize it" asks concisely instead of guessing.
        agent.reset_session()
        r_no_ctx = agent.run("Minimize it")
        self.assertEqual(r_no_ctx.response, "Which application window did you mean?")

    def test_open_application_intelligent_focus_new_window_and_background(self):
        agent, _, wm, pm, _, _ = self._build_stack()
        chrome_win = WindowInfo(301, 401, "Home - Google Chrome", "chrome.exe", True, False)

        # Minimized existing window -> restored and focused instead of launching duplicate.
        with (
            patch.object(wm, "find_application_windows", return_value=[chrome_win]),
            patch.object(wm, "_validate_window", return_value=True),
            patch("desktop.window_manager.win32gui.IsIconic", return_value=True),
            patch("desktop.window_manager.win32gui.ShowWindow") as show_mock,
            patch("desktop.window_manager.win32gui.SetForegroundWindow") as fg_mock,
            patch("desktop.window_manager.win32gui.GetForegroundWindow", return_value=301),
            patch("desktop.app_manager.os.startfile") as start_mock,
        ):
            res = agent.run("Open Chrome")
            self.assertEqual(res.response, "Bringing Google Chrome to the front.")
            show_mock.assert_called_once_with(301, win32con.SW_RESTORE)
            fg_mock.assert_called_once_with(301)
            start_mock.assert_not_called()

        # Explicit new-window request still launches.
        with (
            patch("desktop.app_manager.Path.is_file", return_value=True),
            patch("desktop.app_manager.os.startfile") as start_mock,
        ):
            res_new = agent.run("Open a new Chrome window")
            self.assertEqual(res_new.response, "Opening a new Google Chrome window.")
            start_mock.assert_called_once()

        # Application running in background without window.
        with (
            patch.object(wm, "find_application_windows", return_value=[]),
            patch.object(pm, "find_processes", return_value=[ProcessInfo(555, "Spotify.exe", 0)]),
            patch("desktop.app_manager.Path.is_file", return_value=True),
            patch("desktop.app_manager.os.startfile") as start_mock,
        ):
            res_bg = agent.run("Open Spotify")
            self.assertIn("running in the background", res_bg.response)
            start_mock.assert_called_once()

    def test_open_application_focus_skips_disk_launch_but_still_validates_unlaunched_apps(self):
        agent, _, wm, _, _, _ = self._build_stack()
        chrome_win = WindowInfo(301, 401, "Home - Google Chrome", "chrome.exe", False, False)

        # Already-open window focuses cleanly even when launch path is not on disk.
        with (
            patch.object(wm, "find_application_windows", return_value=[chrome_win]),
            patch.object(wm, "get_active_window", return_value=None),
            patch.object(wm, "_validate_window", return_value=True),
            patch("desktop.app_manager.Path.is_file", return_value=False),
            patch("desktop.window_manager.win32gui.IsIconic", return_value=False),
            patch("desktop.window_manager.win32gui.SetForegroundWindow"),
            patch("desktop.window_manager.win32gui.GetForegroundWindow", return_value=301),
            patch("desktop.app_manager.os.startfile") as start_mock,
        ):
            r_focus = agent.run("Open Chrome")
            self.assertEqual(r_focus.response, "Bringing Google Chrome to the front.")
            start_mock.assert_not_called()

        # Without any open window, missing launch executable still fails safely.
        with (
            patch.object(wm, "find_application_windows", return_value=[]),
            patch("desktop.app_manager.Path.is_file", return_value=False),
            patch("desktop.app_manager.os.startfile") as start_mock,
        ):
            r_fail = agent.run("Open Chrome")
            self.assertEqual(r_fail.response, "I couldn't open Google Chrome.")
            start_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()

