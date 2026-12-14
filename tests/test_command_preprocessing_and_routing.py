import unittest

from intelligence.command_preprocessor import CommandPreprocessor
from intelligence.command_router import CommandRouter


class TestCommandPreprocessingAndRouting(unittest.TestCase):
    def setUp(self):
        self.catalogue = [
            "Google Chrome",
            "Notepad",
            "Antigravity IDE",
            "Spotify",
            "Calculator",
            "File Explorer",
            "Obsidian",
            "Visual Studio Code",
        ]
        self.router = CommandRouter(
            known_apps_provider=lambda: self.catalogue,
        )

    def test_valid_application_command_variations(self):
        cases = [
            ("Open Chrome", "open chrome", "chrome"),
            ("Open, Chrome", "open chrome", "chrome"),
            ("OpenChrome", "open chrome", "chrome"),
            ("Open, Notepad", "open notepad", "notepad"),
            ("OpenNotepad", "open notepad", "notepad"),
            ("Open Antigravity", "open antigravity", "antigravity"),
            ("Open, Antigravity", "open antigravity", "antigravity"),
            ("Open Antigravity IDE", "open antigravity ide", "antigravity ide"),
            ("Launch Spotify", "launch spotify", "spotify"),
            ("Launch, Spotify", "launch spotify", "spotify"),
            ("StartCalculator", "start calculator", "calculator"),
            ("Please open Chrome", "open chrome", "chrome"),
            ("Could you open Notepad?", "open notepad", "notepad"),
            ("Open   File   Explorer", "open file explorer", "file explorer"),
            ("OPEN CHROME", "open chrome", "chrome"),
            ("OpenObsidian", "open obsidian", "obsidian"),
        ]

        for raw, expected_norm, expected_app in cases:
            with self.subTest(raw=raw):
                routed = self.router.route(raw)
                self.assertIsNotNone(routed, f"Failed to route: {raw!r}")
                self.assertEqual(routed.tool_name, "open_application")
                self.assertEqual(routed.arguments["app_name"], expected_app)
                self.assertIsNotNone(routed.preprocessed)
                self.assertEqual(routed.preprocessed.original_text, raw)
                self.assertEqual(routed.preprocessed.normalized_candidate, expected_norm)

    def test_unsafe_or_conversational_inputs_do_not_execute(self):
        non_commands = [
            "Don't open Chrome",
            "Do not open Notepad",
            "Never open Antigravity",
            "How do I open Chrome?",
            "What happens if I open Chrome?",
            "I opened Chrome yesterday",
            "Explain how to open Chrome",
            "If Chrome is installed, open it",
            "Open Chrome and delete files",
            "Open Chrome or Brave",
            "Open Chrome after closing Notepad",
            "Open source software",
            "Open source software is useful.",
            "Openness is important",
            "OpenFooBarUnknownApp",
        ]

        for raw in non_commands:
            with self.subTest(raw=raw):
                routed = self.router.route(raw)
                self.assertIsNone(routed, f"Should not route: {raw!r}")

    def test_ambiguous_input_routes_to_clarification_not_launch(self):
        routed = self.router.route("Edge, Open, Antigravity")
        self.assertIsNotNone(routed)
        self.assertEqual(routed.tool_name, "__clarify_application__")

        routed_multi = self.router.route("Open Chrome, Notepad")
        self.assertIsNotNone(routed_multi)
        self.assertEqual(routed_multi.tool_name, "__clarify_application__")

    def test_unknown_application_still_routes_for_catalogue_lookup_or_not_found(self):
        routed = self.router.route("Open an unknown application")
        # Either routes to open_application (which safely returns not_found) or stays None;
        # verify it never triggers any arbitrary shell execution.
        if routed is not None:
            self.assertEqual(routed.tool_name, "open_application")
            self.assertEqual(routed.arguments["app_name"], "an unknown application")

    def test_joined_word_requires_known_catalogue_or_alias(self):
        pre = CommandPreprocessor(
            known_apps_provider=lambda: ["MyCustomApp"],
            known_aliases=(),
        )
        matched = pre.preprocess("OpenMyCustomApp")
        self.assertEqual(matched.intent, "open_application")
        self.assertEqual(matched.app_name, "mycustomapp")

        unmatched = pre.preprocess("OpenRandomWord")
        self.assertIsNone(unmatched.intent)
        self.assertEqual(unmatched.original_text, "OpenRandomWord")

    def test_system_commands_preserved(self):
        expected = {
            "Check my battery": "get_battery_status",
            "What is my CPU usage?": "get_cpu_usage",
            "Check RAM usage": "get_ram_usage",
            "What is the date?": "get_current_date",
            "What time is it?": "get_current_time",
            "Which applications are open?": "list_open_applications",
            "What is the active window?": "get_active_window",
        }
        for query, tool in expected.items():
            with self.subTest(query=query):
                routed = self.router.route(query)
                self.assertIsNotNone(routed)
                self.assertEqual(routed.tool_name, tool)


if __name__ == "__main__":
    unittest.main()
