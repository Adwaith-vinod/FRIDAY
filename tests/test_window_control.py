import unittest

from unittest.mock import Mock, patch

import win32con
import win32gui

from desktop.window_manager import WindowInfo, WindowManager


class TestWindowControl(unittest.TestCase):

    def setUp(self):

        self.process_manager = Mock()
        self.process_manager.discovery = None

        self.manager = WindowManager(
            self.process_manager
        )

        self.window = WindowInfo(
            hwnd=1001,
            pid=2001,
            title="Untitled - Notepad",
            process_name="notepad.exe",
            is_minimized=False,
            is_maximized=False,
        )

        self.second_window = WindowInfo(
            hwnd=1002,
            pid=2002,
            title="Notes - Notepad",
            process_name="notepad.exe",
            is_minimized=False,
            is_maximized=False,
        )

    # ==================================================
    # HELPER FUNCTION
    # ==================================================

    @staticmethod
    def _make_placement(show_state):

        return (
            0,
            show_state,
            (0, 0),
            (0, 0),
            (0, 0, 800, 600),
        )

    # ==================================================
    # WINDOW SELECTION TESTS
    # ==================================================

    def test_select_single_window(self):

        with patch.object(
            self.manager,
            "find_application_windows",
            return_value=[self.window],
        ):

            window, error = self.manager._select_window(
                "Notepad"
            )

            self.assertEqual(window, self.window)
            self.assertIsNone(error)

    def test_no_matching_window(self):

        with patch.object(
            self.manager,
            "find_application_windows",
            return_value=[],
        ):

            window, error = self.manager._select_window(
                "Notepad"
            )

            self.assertIsNone(window)

            self.assertEqual(
                error["status"],
                "window_not_found",
            )

    def test_empty_application_name(self):

        window, error = self.manager._select_window("")

        self.assertIsNone(window)

        self.assertEqual(
            error["status"],
            "invalid_request",
        )

    def test_select_active_window(self):

        with patch.object(
            self.manager,
            "find_application_windows",
            return_value=[
                self.window,
                self.second_window,
            ],
        ), patch.object(
            self.manager,
            "get_active_window",
            return_value=self.second_window,
        ):

            window, error = self.manager._select_window(
                "Notepad"
            )

            self.assertEqual(
                window,
                self.second_window,
            )

            self.assertIsNone(error)

    def test_multiple_windows_require_clarification(self):

        with patch.object(
            self.manager,
            "find_application_windows",
            return_value=[
                self.window,
                self.second_window,
            ],
        ), patch.object(
            self.manager,
            "get_active_window",
            return_value=None,
        ):

            window, error = self.manager._select_window(
                "Notepad"
            )

            self.assertIsNone(window)

            self.assertEqual(
                error["status"],
                "clarification_required",
            )

            self.assertEqual(
                error["window_count"],
                2,
            )

    # ==================================================
    # WINDOW VALIDATION TESTS
    # ==================================================

    def test_invalid_window_handle(self):

        with patch(
            "desktop.window_manager.win32gui.IsWindow",
            return_value=False,
        ):

            result = self.manager._validate_window(
                self.window
            )

            self.assertFalse(result)

    def test_window_identity_changed(self):

        with patch(
            "desktop.window_manager.win32gui.IsWindow",
            return_value=True,
        ), patch.object(
            self.manager,
            "_get_window_info",
            return_value=self.second_window,
        ):

            result = self.manager._validate_window(
                self.window
            )

            self.assertFalse(result)

    # ==================================================
    # MINIMIZE TEST
    # ==================================================

    def test_minimize_window(self):

        with patch.object(
            self.manager,
            "_select_window",
            return_value=(self.window, None),
        ), patch.object(
            self.manager,
            "_validate_window",
            return_value=True,
        ), patch(
            "desktop.window_manager.win32gui.ShowWindow",
        ) as show_window, patch(
            "desktop.window_manager.win32gui.IsIconic",
            return_value=True,
        ), patch(
            "desktop.window_manager.win32gui.GetWindowPlacement",
            return_value=self._make_placement(
                win32con.SW_SHOWMINIMIZED
            ),
        ):

            result = self.manager.minimize_window(
                "Notepad"
            )

            self.assertEqual(
                result["status"],
                "minimized",
            )

            self.assertTrue(result["minimized"])
            self.assertFalse(result["maximized"])

            show_window.assert_called_once_with(
                self.window.hwnd,
                win32con.SW_MINIMIZE,
            )

    # ==================================================
    # MAXIMIZE TEST
    # ==================================================

    def test_maximize_window(self):

        with patch.object(
            self.manager,
            "_select_window",
            return_value=(self.window, None),
        ), patch.object(
            self.manager,
            "_validate_window",
            return_value=True,
        ), patch(
            "desktop.window_manager.win32gui.ShowWindow",
        ) as show_window, patch(
            "desktop.window_manager.win32gui.IsIconic",
            return_value=False,
        ), patch(
            "desktop.window_manager.win32gui.GetWindowPlacement",
            return_value=self._make_placement(
                win32con.SW_SHOWMAXIMIZED
            ),
        ):

            result = self.manager.maximize_window(
                "Notepad"
            )

            self.assertEqual(
                result["status"],
                "maximized",
            )

            self.assertFalse(result["minimized"])
            self.assertTrue(result["maximized"])

            show_window.assert_called_once_with(
                self.window.hwnd,
                win32con.SW_MAXIMIZE,
            )

    # ==================================================
    # RESTORE TEST
    # ==================================================

    def test_restore_window(self):

        with patch.object(
            self.manager,
            "_select_window",
            return_value=(self.window, None),
        ), patch.object(
            self.manager,
            "_validate_window",
            return_value=True,
        ), patch(
            "desktop.window_manager.win32gui.ShowWindow",
        ) as show_window, patch(
            "desktop.window_manager.win32gui.IsIconic",
            return_value=False,
        ), patch(
            "desktop.window_manager.win32gui.GetWindowPlacement",
            return_value=self._make_placement(
                win32con.SW_SHOWNORMAL
            ),
        ):

            result = self.manager.restore_window(
                "Notepad"
            )

            self.assertEqual(
                result["status"],
                "restored",
            )

            self.assertFalse(result["minimized"])
            self.assertFalse(result["maximized"])

            show_window.assert_called_once_with(
                self.window.hwnd,
                win32con.SW_RESTORE,
            )

    # ==================================================
    # UNCONFIRMED STATE CHANGE TEST
    # ==================================================

    def test_state_change_unconfirmed(self):

        with patch.object(
            self.manager,
            "_select_window",
            return_value=(self.window, None),
        ), patch.object(
            self.manager,
            "_validate_window",
            return_value=True,
        ), patch(
            "desktop.window_manager.win32gui.ShowWindow",
        ), patch(
            "desktop.window_manager.win32gui.IsIconic",
            return_value=False,
        ), patch(
            "desktop.window_manager.win32gui.GetWindowPlacement",
            return_value=self._make_placement(
                win32con.SW_SHOWNORMAL
            ),
        ):

            result = self.manager.minimize_window(
                "Notepad"
            )

            self.assertEqual(
                result["status"],
                "state_change_unconfirmed",
            )

    # ==================================================
    # UNAVAILABLE WINDOW TEST
    # ==================================================

    def test_unavailable_window_prevents_action(self):

        with patch.object(
            self.manager,
            "_select_window",
            return_value=(self.window, None),
        ), patch.object(
            self.manager,
            "_validate_window",
            return_value=False,
        ), patch(
            "desktop.window_manager.win32gui.ShowWindow",
        ) as show_window:

            result = self.manager.minimize_window(
                "Notepad"
            )

            self.assertEqual(
                result["status"],
                "window_unavailable",
            )

            show_window.assert_not_called()

    # ==================================================
    # FOCUS TESTS
    # ==================================================

    def test_focus_window(self):

        with patch.object(
            self.manager,
            "_select_window",
            return_value=(self.window, None),
        ), patch.object(
            self.manager,
            "_validate_window",
            return_value=True,
        ), patch(
            "desktop.window_manager.win32gui.IsIconic",
            return_value=False,
        ), patch(
            "desktop.window_manager.win32gui.GetForegroundWindow",
            side_effect=[9999, self.window.hwnd],
        ), patch(
            "desktop.window_manager.win32gui.SetForegroundWindow",
        ) as set_foreground:

            result = self.manager.focus_window(
                "Notepad"
            )

            self.assertEqual(
                result["status"],
                "focused",
            )

            set_foreground.assert_called_once_with(
                self.window.hwnd
            )

    def test_focus_unconfirmed(self):

        with patch.object(
            self.manager,
            "_select_window",
            return_value=(self.window, None),
        ), patch.object(
            self.manager,
            "_validate_window",
            return_value=True,
        ), patch(
            "desktop.window_manager.win32gui.IsIconic",
            return_value=False,
        ), patch(
            "desktop.window_manager.win32gui.GetForegroundWindow",
            return_value=9999,
        ), patch(
            "desktop.window_manager.win32gui.SetForegroundWindow",
            side_effect=win32gui.error(
                0,
                "SetForegroundWindow",
                "Access denied",
            ),
        ):

            result = self.manager.focus_window(
                "Notepad"
            )

            self.assertEqual(
                result["status"],
                "focus_unconfirmed",
            )

    # ==================================================
    # WINDOWS ERROR HANDLING TEST
    # ==================================================

    def test_windows_operation_failure(self):

        with patch.object(
            self.manager,
            "_select_window",
            return_value=(self.window, None),
        ), patch.object(
            self.manager,
            "_validate_window",
            return_value=True,
        ), patch(
            "desktop.window_manager.win32gui.ShowWindow",
            side_effect=win32gui.error(
                5,
                "ShowWindow",
                "Access denied",
            ),
        ):

            result = self.manager.minimize_window(
                "Notepad"
            )

            self.assertEqual(
                result["status"],
                "window_action_failed",
            )


if __name__ == "__main__":
    unittest.main()