import unittest

from unittest.mock import Mock

from desktop.process_manager import ProcessManager

from desktop.window_manager import (
    WindowManager,
    WindowInfo,
)

from tools.registry import (
    ToolRegistry,
    PermissionLevel,
)

from tools.permissions import PermissionManager
from tools.executor import ToolExecutor

from tools.process_tools import register_process_tools


class TestProcessTools(unittest.TestCase):

    def setUp(self):

        self.registry = ToolRegistry()

        self.process_manager = Mock(
            spec=ProcessManager
        )

        self.window_manager = Mock(
            spec=WindowManager
        )

        self.window_manager.DISPLAY_NAMES = (
            WindowManager.DISPLAY_NAMES
        )

        register_process_tools(
            registry=self.registry,
            process_manager=self.process_manager,
            window_manager=self.window_manager,
        )

        self.executor = ToolExecutor(
            registry=self.registry,
            permissions=PermissionManager(),
        )

    def test_all_tools_registered(self):

        expected_tools = {
            "get_application_status",
            "get_application_memory",
            "get_top_memory_processes",
            "list_open_applications",
            "get_active_window",
            "get_application_window_status",
        }

        self.assertEqual(
            self.registry.tool_count,
            6,
        )

        for name in expected_tools:

            self.assertTrue(
                self.registry.exists(name)
            )

    def test_all_tools_read_only(self):

        for tool in self.registry.list_tools():

            self.assertEqual(
                tool.permission,
                PermissionLevel.READ_ONLY,
            )

    def test_application_status(self):

        self.process_manager.get_application_status.return_value = {
            "status": "running",
            "application": "Chrome",
            "process_count": 5,
        }

        result = self.executor.execute(
            "get_application_status",
            {"app_name": "Chrome"},
        )

        self.assertTrue(result.success)

        self.assertEqual(
            result.data["status"],
            "running",
        )

        self.process_manager.get_application_status.assert_called_once_with(
            app_name="Chrome"
        )

    def test_application_memory(self):

        self.process_manager.get_application_memory.return_value = {
            "status": "running",
            "memory_mib": 500.0,
        }

        result = self.executor.execute(
            "get_application_memory",
            {"app_name": "Chrome"},
        )

        self.assertTrue(result.success)

        self.assertEqual(
            result.data["memory_mib"],
            500.0,
        )

    def test_top_memory_processes(self):

        self.process_manager.get_top_memory_processes.return_value = [
            {
                "name": "chrome.exe",
                "memory_mib": 500.0,
            }
        ]

        result = self.executor.execute(
            "get_top_memory_processes",
            {"limit": 1},
        )

        self.assertTrue(result.success)

        self.assertEqual(
            len(result.data),
            1,
        )

    def test_list_open_applications(self):

        self.window_manager.list_open_applications.return_value = [
            {
                "application": "Google Chrome",
                "process_name": "chrome.exe",
                "window_count": 1,
                "window_titles": ["Private email"],
            }
        ]

        result = self.executor.execute(
            "list_open_applications",
            {},
        )

        self.assertTrue(result.success)

        self.assertEqual(
            result.data["application_count"],
            1,
        )

        self.assertNotIn(
            "window_titles",
            result.data["applications"][0],
        )

    def test_active_window(self):

        self.window_manager.get_active_window.return_value = (
            WindowInfo(
                hwnd=1001,
                pid=100,
                title="Private document",
                process_name="Code.exe",
                is_minimized=False,
                is_maximized=True,
            )
        )

        result = self.executor.execute(
            "get_active_window",
            {},
        )

        self.assertTrue(result.success)

        self.assertEqual(
            result.data["application"],
            "Visual Studio Code",
        )

        self.assertNotIn(
            "title",
            result.data,
        )

    def test_no_active_window(self):

        self.window_manager.get_active_window.return_value = None

        result = self.executor.execute(
            "get_active_window",
            {},
        )

        self.assertTrue(result.success)

        self.assertEqual(
            result.data["status"],
            "not_detected",
        )

    def test_window_status(self):

        self.window_manager.get_application_window_status.return_value = {
            "status": "window_detected",
            "application": "Chrome",
            "window_count": 1,
            "windows": [
                {
                    "title": "Private email",
                    "minimized": True,
                    "maximized": False,
                }
            ],
        }

        result = self.executor.execute(
            "get_application_window_status",
            {"app_name": "Chrome"},
        )

        self.assertTrue(result.success)

        self.assertTrue(
            result.data["windows"][0]["minimized"]
        )

        self.assertNotIn(
            "title",
            result.data["windows"][0],
        )

    def test_missing_application_name(self):

        result = self.executor.execute(
            "get_application_status",
            {},
        )

        self.assertFalse(result.success)

        self.process_manager.get_application_status.assert_not_called()


if __name__ == "__main__":

    unittest.main()