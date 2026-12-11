import unittest

from desktop.discovery import Application
from desktop.app_matcher import ApplicationMatcher


class TestApplicationMatcher(unittest.TestCase):

    def setUp(self):

        self.matcher = ApplicationMatcher()

        self.applications = [

            Application(
                name="Google Chrome",
                launch_path=r"C:\Apps\chrome.exe",
                source="registry",
            ),

            Application(
                name="Visual Studio Code",
                launch_path=r"C:\Apps\Code.exe",
                source="registry",
            ),

            Application(
                name="Spotify",
                launch_path=r"C:\Apps\Spotify.exe",
                source="start_menu",
            ),
        ]

    def test_exact_match(self):

        result = self.matcher.match(
            "Google Chrome",
            self.applications,
        )

        self.assertEqual(
            result.status,
            "matched",
        )

        self.assertEqual(
            result.application.name,
            "Google Chrome",
        )

    def test_chrome_alias(self):

        result = self.matcher.match(
            "Chrome",
            self.applications,
        )

        self.assertEqual(
            result.application.name,
            "Google Chrome",
        )

    def test_vscode_alias(self):

        result = self.matcher.match(
            "VS Code",
            self.applications,
        )

        self.assertEqual(
            result.application.name,
            "Visual Studio Code",
        )

    def test_case_insensitive(self):

        result = self.matcher.match(
            "SPOTIFY",
            self.applications,
        )

        self.assertEqual(
            result.status,
            "matched",
        )

    def test_fuzzy_match(self):

        result = self.matcher.match(
            "Visual Studo Code",
            self.applications,
        )

        self.assertEqual(
            result.status,
            "suggestion",
        )

        self.assertEqual(
            result.application.name,
            "Visual Studio Code",
        )

    def test_unknown_application(self):

        result = self.matcher.match(
            "UnknownApplicationXYZ",
            self.applications,
        )

        self.assertEqual(
            result.status,
            "not_found",
        )

    def test_empty_query(self):

        result = self.matcher.match(
            "",
            self.applications,
        )

        self.assertEqual(
            result.status,
            "not_found",
        )

    def test_ambiguous_match(self):

        applications = [

            Application(
                "Photo Editor One",
                r"C:\Apps\one.exe",
                "registry",
            ),

            Application(
                "Photo Editor Two",
                r"C:\Apps\two.exe",
                "registry",
            ),
        ]

        result = self.matcher.match(
            "Photo Editor",
            applications,
        )

        self.assertEqual(
            result.status,
            "ambiguous",
        )


if __name__ == "__main__":

    unittest.main()