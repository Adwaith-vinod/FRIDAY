import unittest

from unittest.mock import Mock, patch

from desktop.discovery import (
    Application,
    ApplicationDiscovery,
)

from desktop.app_matcher import ApplicationMatcher
from desktop.app_manager import ApplicationManager


class TestApplicationManager(unittest.TestCase):

    def setUp(self):

        self.discovery = Mock(
            spec=ApplicationDiscovery
        )

        self.discovery.discover.return_value = [

            Application(
                name="Google Chrome",
                launch_path=r"C:\Apps\chrome.exe",
                source="registry",
            )
        ]

        self.manager = ApplicationManager(
            discovery=self.discovery,
            matcher=ApplicationMatcher(),
        )

    def test_find_application(self):

        result = self.manager.find_application(
            "Chrome"
        )

        self.assertEqual(
            result["status"],
            "found",
        )

    def test_list_applications(self):

        result = self.manager.list_applications()

        self.assertEqual(
            result,
            ["Google Chrome"],
        )

    @patch("desktop.app_manager.os.startfile")
    @patch(
        "desktop.app_manager.Path.is_file",
        return_value=True,
    )
    def test_open_application(
        self,
        mock_exists,
        mock_startfile,
    ):

        result = self.manager.open_application(
            "Chrome"
        )

        self.assertEqual(
            result["status"],
            "launch_requested",
        )

        mock_startfile.assert_called_once_with(
            r"C:\Apps\chrome.exe"
        )

    @patch("desktop.app_manager.os.startfile")
    def test_unknown_application(
        self,
        mock_startfile,
    ):

        result = self.manager.open_application(
            "UnknownApplicationXYZ"
        )

        self.assertEqual(
            result["status"],
            "not_found",
        )

        mock_startfile.assert_not_called()

    @patch("desktop.app_manager.os.startfile")
    def test_fuzzy_match_requires_clarification(
        self,
        mock_startfile,
    ):

        result = self.manager.open_application(
            "Google Chome"
        )

        self.assertEqual(
            result["status"],
            "clarification_required",
        )

        mock_startfile.assert_not_called()

    @patch("desktop.app_manager.os.startfile")
    @patch(
        "desktop.app_manager.Path.is_file",
        return_value=False,
    )
    def test_missing_executable(
        self,
        mock_exists,
        mock_startfile,
    ):

        result = self.manager.open_application(
            "Chrome"
        )

        self.assertEqual(
            result["status"],
            "failed",
        )

        mock_startfile.assert_not_called()

    @patch(
        "desktop.app_manager.os.startfile",
        side_effect=OSError("Launch failed"),
    )
    @patch(
        "desktop.app_manager.Path.is_file",
        return_value=True,
    )
    def test_launch_failure(
        self,
        mock_exists,
        mock_startfile,
    ):

        result = self.manager.open_application(
            "Chrome"
        )

        self.assertEqual(
            result["status"],
            "failed",
        )

    def test_empty_application_name(self):

        result = self.manager.open_application(
            ""
        )

        self.assertEqual(
            result["status"],
            "invalid_request",
        )


if __name__ == "__main__":

    unittest.main()