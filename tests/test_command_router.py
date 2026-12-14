import unittest

from intelligence.command_router import CommandRouter


class TestCommandRouter(unittest.TestCase):

    def setUp(self):

        self.router = CommandRouter()

    def test_open_chrome(self):

        result = self.router.route("Open Chrome")

        self.assertEqual(
            result.tool_name,
            "open_application",
        )

        self.assertEqual(
            result.arguments["app_name"],
            "chrome",
        )

    def test_open_notepad(self):

        result = self.router.route("Open Notepad")

        self.assertEqual(
            result.arguments["app_name"],
            "notepad",
        )

    def test_polite_command(self):

        result = self.router.route(
            "Can you open Brave?"
        )

        self.assertEqual(
            result.arguments["app_name"],
            "brave",
        )

    def test_application_with_spaces(self):

        result = self.router.route(
            "Open Visual Studio Code"
        )

        self.assertEqual(
            result.arguments["app_name"],
            "visual studio code",
        )

    def test_case_insensitive(self):

        result = self.router.route("OPEN CHROME")

        self.assertEqual(
            result.arguments["app_name"],
            "chrome",
        )

    def test_negative_command(self):

        result = self.router.route(
            "Don't open Chrome"
        )

        self.assertIsNone(result)

    def test_hypothetical_command(self):

        result = self.router.route(
            "What happens if I open Chrome?"
        )

        self.assertIsNone(result)

    def test_multiple_actions(self):

        result = self.router.route(
            "Open Chrome and close Notepad"
        )

        self.assertIsNone(result)

    def test_conditional_command(self):

        result = self.router.route(
            "Open Chrome if Spotify is running"
        )

        self.assertIsNone(result)

    def test_arbitrary_path(self):

        result = self.router.route(
            r"Open C:\Windows\System32\cmd.exe"
        )

        self.assertIsNone(result)

    def test_battery_command(self):

        result = self.router.route(
            "What is my battery percentage?"
        )

        self.assertEqual(
            result.tool_name,
            "get_battery_status",
        )

    def test_time_command(self):

        result = self.router.route(
            "What time is it?"
        )

        self.assertEqual(
            result.tool_name,
            "get_current_time",
        )

    def test_open_applications(self):

        result = self.router.route(
            "Which applications are open?"
        )

        self.assertEqual(
            result.tool_name,
            "list_open_applications",
        )

    def test_active_application(self):

        result = self.router.route(
            "Which application am I currently using?"
        )

        self.assertEqual(
            result.tool_name,
            "get_active_window",
        )

    def test_normal_conversation(self):

        result = self.router.route(
            "Explain machine learning"
        )

        self.assertIsNone(result)

    def test_empty_command(self):

        self.assertIsNone(
            self.router.route("")
        )


if __name__ == "__main__":

    unittest.main()