import unittest
from unittest.mock import Mock, patch

from desktop.app_manager import ApplicationManager
from desktop.app_matcher import ApplicationMatcher
from desktop.discovery import Application, ApplicationDiscovery
from intelligence.agent import AGENT_INSTRUCTIONS, FridayAgent
from intelligence.command_router import CommandRouter
from intelligence.conversation import ConversationMemory
from intelligence.llm import LocalLLM
from intelligence.prompts import SYSTEM_PROMPT
from intelligence.response_formatter import ResponseFormatter
from tools.application_tools import register_application_tools
from tools.executor import ToolExecutor, ToolResult
from tools.permissions import PermissionManager
from tools.registry import ToolRegistry


class TestGroundingAndMemory(unittest.TestCase):
    def test_prompts_do_not_claim_desktop_control_unavailable(self):
        lowered_sys = SYSTEM_PROMPT.lower()
        lowered_agent = AGENT_INSTRUCTIONS.lower()

        self.assertNotIn("desktop application control is not available yet", lowered_sys)
        self.assertNotIn("desktop control isn't available yet", lowered_sys)
        self.assertIn("application discovery", lowered_agent)
        self.assertIn("conversation history never overrides", lowered_sys)
        self.assertIn("conversation history never overrides", lowered_agent)

    def test_formatter_grounds_all_launch_outcomes(self):
        cases = [
            ({"status": "launch_requested", "name": "Google Chrome"}, "Opening Google Chrome."),
            ({"status": "already_running", "name": "Spotify"}, "Spotify is already running."),
            ({"status": "not_found", "requested_name": "FooApp"}, "I couldn't find FooApp."),
            ({"status": "broken_shortcut", "name": "Antigravity"}, "The application shortcut for Antigravity appears to be broken."),
            ({"status": "clarification_required", "alternatives": ["Antigravity IDE"]}, "Did you mean Antigravity IDE?"),
            ({"status": "launch_cancelled", "name": "Chrome"}, "The application launch was canceled."),
            ({"status": "elevation_required", "name": "AdminTool"}, "Windows requires additional permission to open that application."),
            ({"status": "permission_denied", "name": "SecretApp"}, "Permission was denied to open SecretApp."),
            ({"status": "launch_failed", "name": "Notepad"}, "I couldn't open Notepad."),
        ]
        for data, expected in cases:
            with self.subTest(status=data["status"]):
                res = ToolResult(success=True, tool_name="open_application", data=data)
                self.assertEqual(ResponseFormatter.format(res), expected)

    def test_memory_blocks_false_capability_denial_contamination(self):
        memory = ConversationMemory()
        memory.add_turn(
            "Open, Antigravity",
            "Desktop application control isn't available yet. I can't open applications like Antigravity.",
        )
        self.assertEqual(memory.turn_count, 0)

        memory.add_turn("Hello", "Morning.")
        self.assertEqual(memory.turn_count, 1)

    def test_agent_handles_comma_joined_and_ambiguous_commands_deterministically(self):
        apps = [
            Application(
                name="Google Chrome",
                launch_path=r"C:\Apps\chrome.exe",
                source="registry",
                executable_path=r"C:\Apps\chrome.exe",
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
                name="Antigravity IDE",
                launch_path=r"C:\Apps\Antigravity IDE.exe",
                source="start_menu",
                executable_path=r"C:\Apps\Antigravity IDE.exe",
                executable_name="Antigravity IDE.exe",
            ),
        ]

        discovery = Mock(spec=ApplicationDiscovery)
        discovery.discover.return_value = apps
        discovery.get_invalid_applications.return_value = []
        discovery.validate_application.return_value = ("valid", "")

        manager = ApplicationManager(discovery=discovery, matcher=ApplicationMatcher())
        registry = ToolRegistry()
        register_application_tools(registry, manager)
        executor = ToolExecutor(registry=registry, permissions=PermissionManager())

        with patch("intelligence.llm.Client"):
            llm = LocalLLM()
        agent = FridayAgent(
            llm=llm,
            registry=registry,
            executor=executor,
            command_router=CommandRouter(known_apps_provider=manager.list_applications),
        )

        with (
            patch("desktop.app_manager.Path.is_file", return_value=True),
            patch("desktop.app_manager.os.startfile") as start_mock,
        ):
            r_comma_notepad = agent.run("Open, Notepad")
            self.assertEqual(r_comma_notepad.response, "Opening Notepad.")
            self.assertEqual(r_comma_notepad.iterations, 0)

            r_joined_notepad = agent.run("OpenNotepad")
            self.assertEqual(r_joined_notepad.response, "Opening Notepad.")
            self.assertEqual(r_joined_notepad.iterations, 0)

            r_comma_antigravity = agent.run("Open, Antigravity")
            self.assertEqual(r_comma_antigravity.response, "Did you mean Antigravity IDE?")
            self.assertEqual(r_comma_antigravity.iterations, 0)

            r_ambiguous = agent.run("Edge, Open, Antigravity")
            self.assertEqual(r_ambiguous.response, "Which application would you like me to open?")
            self.assertEqual(r_ambiguous.iterations, 0)

            # Only the two exact Notepad launches should have called os.startfile.
            self.assertEqual(start_mock.call_count, 2)
            llm.client.chat.assert_not_called()


if __name__ == "__main__":
    unittest.main()
