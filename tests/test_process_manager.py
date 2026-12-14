import unittest

from unittest.mock import patch

from desktop.process_manager import (
    ProcessInfo,
    ProcessManager,
)


class TestProcessManager(unittest.TestCase):

    def setUp(self):

        self.manager = ProcessManager()

        self.processes = [
            ProcessInfo(
                pid=100,
                name="chrome.exe",
                memory_bytes=300 * 1024 ** 2,
            ),
            ProcessInfo(
                pid=101,
                name="chrome.exe",
                memory_bytes=200 * 1024 ** 2,
            ),
            ProcessInfo(
                pid=102,
                name="notepad.exe",
                memory_bytes=20 * 1024 ** 2,
            ),
        ]

    def test_normalize_chrome(self):

        self.assertEqual(
            self.manager.normalize_name(
                "Google Chrome"
            ),
            "chrome.exe",
        )

    def test_normalize_case(self):

        self.assertEqual(
            self.manager.normalize_name(
                "CHROME"
            ),
            "chrome.exe",
        )

    def test_normalize_unknown_application(self):

        self.assertEqual(
            self.manager.normalize_name(
                "ExampleApp"
            ),
            "exampleapp.exe",
        )

    def test_find_multiple_processes(self):

        with patch.object(
            self.manager,
            "list_processes",
            return_value=self.processes,
        ):

            result = self.manager.find_processes(
                "Chrome"
            )

        self.assertEqual(len(result), 2)

    def test_running_application(self):

        with patch.object(
            self.manager,
            "list_processes",
            return_value=self.processes,
        ):

            result = (
                self.manager.get_application_status(
                    "Chrome"
                )
            )

        self.assertEqual(
            result["status"],
            "running",
        )

        self.assertEqual(
            result["process_count"],
            2,
        )

    def test_application_not_detected(self):

        with patch.object(
            self.manager,
            "list_processes",
            return_value=self.processes,
        ):

            result = (
                self.manager.get_application_status(
                    "Spotify"
                )
            )

        self.assertEqual(
            result["status"],
            "not_detected",
        )

    def test_application_memory(self):

        with patch.object(
            self.manager,
            "list_processes",
            return_value=self.processes,
        ):

            result = (
                self.manager.get_application_memory(
                    "Chrome"
                )
            )

        self.assertEqual(
            result["memory_mib"],
            500.0,
        )

    def test_top_memory_processes(self):

        with patch.object(
            self.manager,
            "list_processes",
            return_value=self.processes,
        ):

            result = (
                self.manager.get_top_memory_processes(
                    limit=2
                )
            )

        self.assertEqual(len(result), 2)

        self.assertEqual(
            result[0]["pid"],
            100,
        )

    def test_invalid_limit(self):

        with self.assertRaises(ValueError):

            self.manager.get_top_memory_processes(
                limit=0
            )

    def test_empty_application_name(self):

        result = (
            self.manager.get_application_status("")
        )

        self.assertEqual(
            result["status"],
            "invalid_request",
        )


if __name__ == "__main__":

    unittest.main()