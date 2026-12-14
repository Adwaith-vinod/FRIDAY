import unittest

from unittest.mock import patch, Mock

from desktop.process_manager import (
    ProcessManager,
    ProcessInfo,
)

from desktop.window_manager import (
    WindowManager,
    WindowInfo,
)


class TestWindowManager(unittest.TestCase):

    def setUp(self):

        self.process_manager = ProcessManager()

        self.manager = WindowManager(
            process_manager=self.process_manager
        )

        self.windows = [
            WindowInfo(
                hwnd=1001,
                pid=100,
                title="YouTube - Google Chrome",
                process_name="chrome.exe",
                is_minimized=False,
                is_maximized=True,
            ),
            WindowInfo(
                hwnd=1002,
                pid=100,
                title="GitHub - Google Chrome",
                process_name="chrome.exe",
                is_minimized=True,
                is_maximized=False,
            ),
            WindowInfo(
                hwnd=1003,
                pid=200,
                title="Untitled - Notepad",
                process_name="Notepad.exe",
                is_minimized=False,
                is_maximized=False,
            ),
        ]

    def test_find_application_windows(self):

        with patch.object(
            self.manager,
            "list_windows",
            return_value=self.windows,
        ):

            result = (
                self.manager.find_application_windows(
                    "Chrome"
                )
            )

        self.assertEqual(len(result), 2)

    def test_case_insensitive_matching(self):

        with patch.object(
            self.manager,
            "list_windows",
            return_value=self.windows,
        ):

            result = (
                self.manager.find_application_windows(
                    "NOTEPAD"
                )
            )

        self.assertEqual(len(result), 1)

    def test_application_window_detected(self):

        with patch.object(
            self.manager,
            "list_windows",
            return_value=self.windows,
        ):

            result = (
                self.manager.get_application_window_status(
                    "Chrome"
                )
            )

        self.assertEqual(
            result["status"],
            "window_detected",
        )

        self.assertEqual(
            result["window_count"],
            2,
        )

    def test_background_application(self):

        processes = [
            ProcessInfo(
                pid=300,
                name="spotify.exe",
                memory_bytes=100 * 1024 ** 2,
            )
        ]

        with patch.object(
            self.manager,
            "list_windows",
            return_value=[],
        ), patch.object(
            self.process_manager,
            "find_processes",
            return_value=processes,
        ):

            result = (
                self.manager.get_application_window_status(
                    "Spotify"
                )
            )

        self.assertEqual(
            result["status"],
            "running_without_detected_window",
        )

    def test_application_not_detected(self):

        with patch.object(
            self.manager,
            "list_windows",
            return_value=[],
        ), patch.object(
            self.process_manager,
            "find_processes",
            return_value=[],
        ):

            result = (
                self.manager.get_application_window_status(
                    "Discord"
                )
            )

        self.assertEqual(
            result["status"],
            "not_detected",
        )

    def test_group_open_applications(self):

        with patch.object(
            self.manager,
            "list_windows",
            return_value=self.windows,
        ):

            result = (
                self.manager.list_open_applications()
            )

        self.assertEqual(len(result), 2)

        chrome = next(
            app
            for app in result
            if app["process_name"] == "chrome.exe"
        )

        self.assertEqual(
            chrome["window_count"],
            2,
        )

    def test_empty_application_name(self):

        result = (
            self.manager.get_application_window_status(
                ""
            )
        )

        self.assertEqual(
            result["status"],
            "invalid_request",
        )

    def test_hidden_window_ignored(self):

        with patch(
            "desktop.window_manager.win32gui.IsWindowVisible",
            return_value=False,
        ):

            result = self.manager._get_window_info(
                1001
            )

        self.assertIsNone(result)

    def test_empty_window_title_ignored(self):

        with patch(
            "desktop.window_manager.win32gui.IsWindowVisible",
            return_value=True,
        ), patch(
            "desktop.window_manager.win32gui.GetWindowText",
            return_value="",
        ):

            result = self.manager._get_window_info(
                1001
            )

        self.assertIsNone(result)

    def test_active_window(self):

        with patch(
            "desktop.window_manager.win32gui.GetForegroundWindow",
            return_value=1001,
        ), patch.object(
            self.manager,
            "_get_window_info",
            return_value=self.windows[0],
        ):

            result = self.manager.get_active_window()

        self.assertEqual(result.hwnd, 1001)

    def test_no_active_window(self):

        with patch(
            "desktop.window_manager.win32gui.GetForegroundWindow",
            return_value=0,
        ):

            result = self.manager.get_active_window()

        self.assertIsNone(result)

    def test_window_information(self):

        process = Mock()

        process.name.return_value = "chrome.exe"

        with patch(
            "desktop.window_manager.win32gui.IsWindowVisible",
            return_value=True,
        ), patch(
            "desktop.window_manager.win32gui.GetWindowText",
            return_value="Google Chrome",
        ), patch(
            "desktop.window_manager.win32process.GetWindowThreadProcessId",
            return_value=(10, 100),
        ), patch(
            "desktop.window_manager.psutil.Process",
            return_value=process,
        ), patch(
            "desktop.window_manager.win32gui.IsIconic",
            return_value=False,
        ), patch(
            "desktop.window_manager.win32gui.GetWindowPlacement",
            return_value=(0, 3, (0, 0), (0, 0), (0, 0, 100, 100)),
        ):

            result = self.manager._get_window_info(
                1001
            )

        self.assertEqual(result.pid, 100)

        self.assertEqual(
            result.process_name,
            "chrome.exe",
        )

        self.assertTrue(result.is_maximized)

        self.assertFalse(result.is_minimized)


if __name__ == "__main__":

    unittest.main()