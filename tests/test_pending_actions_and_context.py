import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from desktop.app_manager import ApplicationManager
from desktop.app_matcher import ApplicationMatcher
from desktop.discovery import Application, ApplicationDiscovery
from intelligence.agent import FridayAgent
from intelligence.command_router import CommandRouter
from intelligence.conversation import ConversationMemory
from intelligence.llm import LocalLLM
from intelligence.pending_actions import ActionContext, PendingActionManager
from tools.application_tools import register_application_tools
from tools.executor import ToolExecutor
from tools.permissions import PermissionManager
from tools.registry import PermissionLevel, ToolRegistry


def _mock_llm_response(content="Okay."):
    msg = Mock()
    msg.content = content
    msg.tool_calls = []
    msg.model_dump.return_value = {"role": "assistant", "content": content}
    resp = Mock()
    resp.message = msg
    return resp


class TestPendingActionManagerUnit(unittest.TestCase):
    def test_create_consume_and_prevent_duplicate_execution(self):
        mgr = PendingActionManager(ttl_seconds=60.0)
        action = mgr.create(
            tool_name="open_application",
            arguments={"app_name": "Antigravity IDE"},
            original_request="Open Antigravity",
            requested_app_name="antigravity",
            suggested_app_name="Antigravity IDE",
            candidates=["Antigravity IDE"],
            confirmation_type="single_suggestion",
        )
        self.assertIsNotNone(mgr.get_active())

        first = mgr.consume(action.action_id)
        self.assertIsNotNone(first)
        self.assertEqual(first.status, "consumed")

        # Duplicate confirmation cannot consume twice.
        second = mgr.consume(action.action_id)
        self.assertIsNone(second)
        self.assertIsNone(mgr.get_active())

    def test_expiration_and_session_reset(self):
        mgr = PendingActionManager(ttl_seconds=0.05)
        action = mgr.create(
            tool_name="open_application",
            arguments={"app_name": "Antigravity IDE"},
            original_request="Open Antigravity",
            requested_app_name="antigravity",
            suggested_app_name="Antigravity IDE",
            candidates=["Antigravity IDE"],
            confirmation_type="single_suggestion",
        )
        time.sleep(0.07)
        self.assertIsNone(mgr.get_active())
        self.assertEqual(action.status, "expired")

        # Session reset invalidates active pending actions from prior sessions.
        mgr2 = PendingActionManager(ttl_seconds=60.0)
        old_session = mgr2.current_session_id
        action2 = mgr2.create(
            tool_name="open_application",
            arguments={"app_name": "Notepad"},
            original_request="Open Notepad",
            requested_app_name="notepad",
            suggested_app_name="Notepad",
            candidates=["Notepad"],
            confirmation_type="single_suggestion",
        )
        new_session = mgr2.reset_session()
        self.assertNotEqual(old_session, new_session)
        self.assertIsNone(mgr2.get_active())
        self.assertIsNone(mgr2.consume(action2.action_id, session_id=old_session))

    def test_conservative_confirmation_and_rejection_classification(self):
        mgr = PendingActionManager()
        single = mgr.create(
            tool_name="open_application",
            arguments={"app_name": "Antigravity IDE"},
            original_request="Open Antigravity",
            requested_app_name="antigravity",
            suggested_app_name="Antigravity IDE",
            candidates=["Antigravity IDE"],
            confirmation_type="single_suggestion",
        )

        for phrase in ("Yes", "Yeah", "Yep", "Sure", "Correct", "Yes please", "That's right", "Go ahead", "Yes, open it", "Open it"):
            with self.subTest(phrase=phrase):
                dec = mgr.classify_reply(phrase, single)
                self.assertEqual(dec.decision, "approve")
                self.assertEqual(dec.selected_app, "Antigravity IDE")

        for phrase in ("No", "Nope", "Cancel", "Never mind", "Don't open it", "Forget it", "Leave it", "No, open something else."):
            with self.subTest(phrase=phrase):
                dec = mgr.classify_reply(phrase, single)
                self.assertEqual(dec.decision, "reject")

        for phrase in ("Yes, but don't open it.", "Yes, I know that application.", "Yes, but wait until tomorrow."):
            with self.subTest(phrase=phrase):
                dec = mgr.classify_reply(phrase, single)
                self.assertNotIn(dec.decision, ("approve", "select_candidate"))

    def test_multiple_candidates_reject_generic_yes_and_accept_exact_selection(self):
        mgr = PendingActionManager()
        multi = mgr.create(
            tool_name="open_application",
            arguments={"app_name": "Visual Studio"},
            original_request="Open Visual Studio",
            requested_app_name="visual studio",
            suggested_app_name=None,
            candidates=["Visual Studio 2022", "Visual Studio Code"],
            confirmation_type="multiple_candidates",
        )

        generic = mgr.classify_reply("Yes", multi)
        self.assertEqual(generic.decision, "clarify_candidate")

        selected = mgr.classify_reply("Visual Studio Code", multi)
        self.assertEqual(selected.decision, "select_candidate")
        self.assertEqual(selected.selected_app, "Visual Studio Code")


class TestStatefulMultiTurnWorkflows(unittest.TestCase):
    def _build_agent(self, apps=None, allow_safe_actions=True):
        if apps is None:
            apps = [
                Application(
                    name="Antigravity IDE",
                    launch_path=r"C:\Apps\Antigravity IDE\Antigravity IDE.exe",
                    source="start_menu",
                    executable_path=r"C:\Apps\Antigravity IDE\Antigravity IDE.exe",
                    executable_name="Antigravity IDE.exe",
                ),
                Application(
                    name="Google Chrome",
                    launch_path=r"C:\Apps\Chrome\chrome.exe",
                    source="start_menu",
                    executable_path=r"C:\Apps\Chrome\chrome.exe",
                    executable_name="chrome.exe",
                ),
                Application(
                    name="Word",
                    launch_path=r"C:\Apps\Office\WINWORD.EXE",
                    source="start_menu",
                    executable_path=r"C:\Apps\Office\WINWORD.EXE",
                    executable_name="WINWORD.EXE",
                ),
                Application(
                    name="Brave",
                    launch_path=r"C:\Apps\Brave\brave.exe",
                    source="start_menu",
                    executable_path=r"C:\Apps\Brave\brave.exe",
                    executable_name="brave.exe",
                ),
                Application(
                    name="Visual Studio 2022",
                    launch_path=r"C:\Apps\VS\devenv.exe",
                    source="start_menu",
                    executable_path=r"C:\Apps\VS\devenv.exe",
                    executable_name="devenv.exe",
                ),
                Application(
                    name="Visual Studio Code",
                    launch_path=r"C:\Apps\VSCode\Code.exe",
                    source="start_menu",
                    executable_path=r"C:\Apps\VSCode\Code.exe",
                    executable_name="Code.exe",
                ),
            ]

        discovery = Mock(spec=ApplicationDiscovery)
        discovery.discover.return_value = apps
        discovery.get_invalid_applications.return_value = []
        discovery.validate_application.return_value = ("valid", "")

        manager = ApplicationManager(discovery=discovery, matcher=ApplicationMatcher())
        registry = ToolRegistry()
        register_application_tools(registry, manager)

        permissions = PermissionManager()
        if not allow_safe_actions:
            permissions.ALLOWED_SAFE_ACTIONS = frozenset()

        executor = ToolExecutor(registry=registry, permissions=permissions)

        with patch("intelligence.llm.Client"):
            memory = ConversationMemory()
            llm = LocalLLM(memory=memory)
            llm.client.chat.return_value = _mock_llm_response("How can I help?")

        agent = FridayAgent(
            llm=llm,
            registry=registry,
            executor=executor,
            command_router=CommandRouter(known_apps_provider=manager.list_applications),
        )
        return agent, llm, discovery

    def test_open_antigravity_then_yes_executes_once_without_llm(self):
        agent, llm, _ = self._build_agent()

        with (
            patch("desktop.app_manager.Path.is_file", return_value=True),
            patch("desktop.app_manager.os.startfile") as start_mock,
        ):
            r1 = agent.run("Open, Antigravity")
            self.assertEqual(r1.response, "Did you mean Antigravity IDE?")
            self.assertEqual(r1.iterations, 0)
            self.assertEqual(r1.tool_results[0].action_outcome, "clarification_required")
            start_mock.assert_not_called()

            r2 = agent.run("Yes")
            self.assertEqual(r2.response, "Opening Antigravity IDE.")
            self.assertEqual(r2.iterations, 0)
            self.assertEqual(r2.tool_results[0].action_outcome, "launch_requested")
            start_mock.assert_called_once_with(r"C:\Apps\Antigravity IDE\Antigravity IDE.exe")

            # Repeating "Yes" must NOT launch again.
            r3 = agent.run("Yes")
            self.assertEqual(start_mock.call_count, 1)
            self.assertEqual(r3.tool_results, [])
            # Only r3 (no pending action) touched the LLM.
            self.assertEqual(llm.client.chat.call_count, 1)

    def test_open_antigravity_then_no_cancels_without_launch(self):
        agent, llm, _ = self._build_agent()

        with (
            patch("desktop.app_manager.Path.is_file", return_value=True),
            patch("desktop.app_manager.os.startfile") as start_mock,
        ):
            r1 = agent.run("Open Antigravity")
            self.assertEqual(r1.response, "Did you mean Antigravity IDE?")

            r2 = agent.run("No")
            self.assertEqual(r2.response, "Understood. I won't open it.")
            self.assertEqual(r2.iterations, 0)
            start_mock.assert_not_called()
            llm.client.chat.assert_not_called()

    def test_replacement_command_cancels_previous_pending_action(self):
        agent, llm, _ = self._build_agent()

        with (
            patch("desktop.app_manager.Path.is_file", return_value=True),
            patch("desktop.app_manager.os.startfile") as start_mock,
        ):
            agent.run("Open Antigravity")
            r2 = agent.run("Open Chrome instead")
            self.assertEqual(r2.response, "Opening Google Chrome.")
            start_mock.assert_called_once_with(r"C:\Apps\Chrome\chrome.exe")

            # Subsequent "Yes" must not trigger the old Antigravity pending action.
            agent.run("Yes")
            self.assertEqual(start_mock.call_count, 1)

    def test_multiple_candidate_selection_flow(self):
        agent, llm, _ = self._build_agent()

        with (
            patch("desktop.app_manager.Path.is_file", return_value=True),
            patch("desktop.app_manager.os.startfile") as start_mock,
        ):
            r1 = agent.run("Open Visual Studio")
            self.assertIn("Visual Studio 2022", r1.response)
            self.assertIn("Visual Studio Code", r1.response)
            start_mock.assert_not_called()

            # Generic "Yes" must clarify instead of guessing.
            r2 = agent.run("Yes")
            self.assertIn("Which application did you mean", r2.response)
            start_mock.assert_not_called()

            # Explicit candidate selection executes once.
            r3 = agent.run("Visual Studio Code")
            self.assertEqual(r3.response, "Opening Visual Studio Code.")
            start_mock.assert_called_once_with(r"C:\Apps\VSCode\Code.exe")
            llm.client.chat.assert_not_called()

    def test_contextual_standalone_app_workflow_and_non_command_safety(self):
        agent, llm, _ = self._build_agent()

        with (
            patch("desktop.app_manager.Path.is_file", return_value=True),
            patch("desktop.app_manager.os.startfile") as start_mock,
        ):
            r1 = agent.run("Open Word")
            self.assertEqual(r1.response, "Opening Word.")
            self.assertEqual(start_mock.call_count, 1)

            # Standalone app name in active application-opening workflow asks confirmation first.
            r2 = agent.run("Brave")
            self.assertEqual(r2.response, "Would you like me to open Brave?")
            self.assertEqual(r2.iterations, 0)
            self.assertEqual(start_mock.call_count, 1)

            r3 = agent.run("Yes")
            self.assertEqual(r3.response, "Opening Brave.")
            self.assertEqual(start_mock.call_count, 2)
            llm.client.chat.assert_not_called()

            # Conversational sentences mentioning apps must NOT trigger launches or prompts.
            for sentence in (
                "Chrome is a browser.",
                "Brave has privacy features.",
                "What is Microsoft Word?",
                "Tell me about Notepad.",
                "Is Antigravity an IDE?",
                "I prefer Firefox.",
                "Explain the difference between Chrome and Brave.",
            ):
                with self.subTest(sentence=sentence):
                    agent.run(sentence)
            self.assertEqual(start_mock.call_count, 2)

    def test_session_reset_clears_pending_action(self):
        agent, _, _ = self._build_agent()

        with (
            patch("desktop.app_manager.Path.is_file", return_value=True),
            patch("desktop.app_manager.os.startfile") as start_mock,
        ):
            agent.run("Open Antigravity")
            agent.reset_session()
            agent.run("Yes")
            start_mock.assert_not_called()

    def test_app_becoming_unavailable_before_confirmation_reports_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "Antigravity IDE.exe"
            exe.write_bytes(b"MZ")
            apps = [
                Application(
                    name="Antigravity IDE",
                    launch_path=str(exe),
                    source="start_menu",
                    executable_path=str(exe),
                    executable_name="Antigravity IDE.exe",
                ),
            ]
            discovery = ApplicationDiscovery()
            with (
                patch.object(discovery, "_discover_start_menu", return_value=apps),
                patch.object(discovery, "_discover_registry", return_value=[]),
                patch.object(discovery, "_discover_system_apps", return_value=[]),
                patch.object(discovery, "_discover_running_process_evidence", return_value={}),
            ):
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

                r1 = agent.run("Open Antigravity")
                self.assertEqual(r1.response, "Did you mean Antigravity IDE?")

                # Delete executable before confirmation.
                exe.unlink()
                with patch("desktop.app_manager.os.startfile") as start_mock:
                    r2 = agent.run("Yes")
                    start_mock.assert_not_called()
                    self.assertNotIn("Opening", r2.response)

    def test_permission_denial_after_confirmation_enforced(self):
        agent, _, _ = self._build_agent(allow_safe_actions=False)

        with patch("desktop.app_manager.os.startfile") as start_mock:
            agent.pending_actions.create(
                tool_name="open_application",
                arguments={"app_name": "Google Chrome"},
                original_request="Open Chrome",
                requested_app_name="chrome",
                suggested_app_name="Google Chrome",
                candidates=["Google Chrome"],
                confirmation_type="single_suggestion",
            )
            r = agent.run("Yes")
            self.assertFalse(r.tool_results[0].success)
            self.assertEqual(r.response, "I couldn't complete that request.")
            start_mock.assert_not_called()

    def test_grounding_blocks_ungrounded_llm_missing_app_claims(self):
        agent, llm, _ = self._build_agent()
        llm.client.chat.return_value = _mock_llm_response(
            'I couldn\'t find an application named "Brave" in the system catalogue.'
        )

        res = agent.run("Do I have some random question?")
        self.assertEqual(res.tool_results, [])
        self.assertNotIn("couldn't find an application named", res.response.lower())
        self.assertIn("haven't checked the application catalogue", res.response.lower())

    def test_application_identity_change_before_confirmation_aborts_launch(self):
        agent, _, discovery = self._build_agent()

        with (
            patch("desktop.app_manager.Path.is_file", return_value=True),
            patch("desktop.app_manager.os.startfile") as start_mock,
        ):
            r1 = agent.run("Open Antigravity")
            self.assertEqual(r1.response, "Did you mean Antigravity IDE?")

            # Simulate the application target changing unexpectedly before user says "Yes".
            discovery.discover.return_value = [
                Application(
                    name="Antigravity IDE",
                    launch_path=r"C:\Temp\UnexpectedTarget.exe",
                    source="start_menu",
                    executable_path=r"C:\Temp\UnexpectedTarget.exe",
                    executable_name="UnexpectedTarget.exe",
                ),
            ]

            r2 = agent.run("Yes")
            start_mock.assert_not_called()
            self.assertIn("changed since confirmation", r2.response.lower())
            self.assertIsNone(agent.pending_actions.get_active())


if __name__ == "__main__":
    unittest.main()
