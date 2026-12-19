import io
import time
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

from desktop.app_manager import ApplicationManager
from desktop.app_matcher import ApplicationMatcher
from desktop.discovery import Application, ApplicationDiscovery
from desktop.process_manager import ProcessManager
from desktop.window_manager import WindowInfo, WindowManager
from intelligence.agent import FridayAgent
from intelligence.command_router import CommandRouter
from intelligence.conversation import ConversationMemory
from intelligence.llm import LocalLLM
from tools.application_tools import register_application_tools
from tools.executor import ToolExecutor
from tools.permissions import PermissionManager
from tools.process_tools import register_process_tools
from tools.registry import ToolRegistry
from tools.system_tools import register_system_tools
from tools.window_tools import register_window_tools


def _make_llm_response(content: str = "Normal answer.", tool_calls=None, **extra):
    return SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=tool_calls),
        **extra,
    )


class TestSwitchingGroundingAndCorrections(unittest.TestCase):
    def _build_stack(self):
        import tempfile
        from pathlib import Path

        if not hasattr(self, "_tmp"):
            self._tmp = tempfile.TemporaryDirectory()
            self.addCleanup(self._tmp.cleanup)
        spotify_exe = Path(self._tmp.name) / "Spotify.exe"
        spotify_exe.write_text("exe", encoding="utf-8")
        apps = [
            Application("Google Chrome", r"C:\Apps\Chrome.exe", "start_menu", r"C:\Apps\Chrome.exe", "chrome.exe"),
            Application("Notepad", r"C:\Windows\notepad.exe", "start_menu", r"C:\Windows\notepad.exe", "notepad.exe"),
            Application("Brave Browser", r"C:\Apps\Brave.exe", "start_menu", r"C:\Apps\Brave.exe", "brave.exe"),
            Application("Spotify", str(spotify_exe), "start_menu", str(spotify_exe), "spotify.exe"),
            Application("Visual Studio Code", r"C:\Apps\Code.exe", "start_menu", r"C:\Apps\Code.exe", "Code.exe"),
        ]
        app_disc = Mock(spec=ApplicationDiscovery)
        app_disc.discover.return_value = apps
        app_disc.get_invalid_applications.return_value = []
        app_disc.validate_application.return_value = ("valid", "")

        pm = ProcessManager(discovery=app_disc)
        wm = WindowManager(process_manager=pm, discovery=app_disc)
        am = ApplicationManager(app_disc, ApplicationMatcher(), pm, wm)

        registry = ToolRegistry()
        register_system_tools(registry)
        register_application_tools(registry, am)
        register_process_tools(registry, pm, wm)
        register_window_tools(registry, wm)

        executor = ToolExecutor(registry=registry, permissions=PermissionManager())
        memory = ConversationMemory()
        with patch("intelligence.llm.Client"):
            llm = LocalLLM(memory=memory)
            llm.client.chat.return_value = _make_llm_response()

        agent = FridayAgent(
            llm=llm,
            registry=registry,
            executor=executor,
            command_router=CommandRouter(known_apps_provider=am.list_applications),
            window_manager=wm,
        )
        return agent, llm, wm, memory, agent.command_router

    def test_a_natural_application_switching_and_self_correction_routing(self):
        _, _, _, _, router = self._build_stack()

        switch_phrases = (
            "Switch to Chrome",
            "Switch back to Chrome",
            "Go back to Chrome",
            "Go to Chrome",
            "Return to Chrome",
            "Bring Chrome to the front",
            "Bring up Chrome",
            "Focus Chrome",
            "Focus on Chrome",
            "Show me Chrome",
            "Change to Chrome",
            "Take me back to Chrome",
            "Can you switch to Chrome?",
            "Could you switch back to Chrome?",
            "Please switch to Chrome",
            "I want to switch to Chrome",
            "Switch over to Chrome",
            "Get me back to Chrome",
            "No, switch back to Chrome",
            "No, I am not back in Chrome, switch back to Chrome",
            "Switch, back to Chrome",
        )
        for phrase in switch_phrases:
            with self.subTest(phrase=phrase):
                routed = router.route(phrase)
                self.assertIsNotNone(routed, msg=f"Did not route: {phrase}")
                self.assertEqual(routed.tool_name, "focus_window", msg=f"Wrong tool for: {phrase}")
                self.assertEqual(routed.arguments.get("app_name"), "chrome")

        # Natural self-corrections to other verbs
        self.assertEqual(router.route("No, I meant minimize Chrome").tool_name, "minimize_window")
        self.assertEqual(router.route("Actually, open Brave").tool_name, "open_application")
        self.assertEqual(router.route("OpenNotepad").tool_name, "open_application")
        self.assertEqual(router.route("Open, Chrome").tool_name, "open_application")
        self.assertEqual(router.route("Minimise Chrome").tool_name, "minimize_window")
        self.assertEqual(router.route("Maximise Chrome").tool_name, "maximize_window")

        # Previous window exact aliases
        for prev_cmd in ("Go back", "Switch back", "Switch to the last application", "Previous window"):
            self.assertEqual(router.route(prev_cmd).tool_name, "switch_previous_window")

    def test_a_switch_to_closed_app_offers_confirmation_instead_of_auto_launching(self):
        agent, llm, wm, _, _ = self._build_stack()

        with patch.object(wm, "find_application_windows", return_value=[]):
            r1 = agent.run("Switch to Spotify")
            self.assertEqual(r1.iterations, 0)
            self.assertEqual(r1.response, "Spotify isn't open. Should I open it?")

            with patch("desktop.app_manager.os.startfile") as start_mock:
                r2 = agent.run("Yes")
                self.assertEqual(r2.response, "Opening Spotify.")
                start_mock.assert_called_once()

        llm.client.chat.assert_not_called()

    def test_a_switch_restores_minimized_already_focused_and_unconfirmed(self):
        agent, _, wm, _, _ = self._build_stack()
        chrome_min = WindowInfo(101, 201, "Home", "chrome.exe", True, False)
        notepad_win = WindowInfo(102, 202, "Notes", "notepad.exe", False, False)

        # Minimized Chrome restored and focused cleanly
        with (
            patch.object(wm, "find_application_windows", return_value=[chrome_min]),
            patch.object(wm, "_validate_window", return_value=True),
            patch("desktop.window_manager.win32gui.IsIconic", return_value=True),
            patch("desktop.window_manager.win32gui.ShowWindow") as show_mock,
            patch("desktop.window_manager.win32gui.SetForegroundWindow"),
            patch("desktop.window_manager.win32gui.GetForegroundWindow", return_value=101),
            patch.object(wm, "get_active_window", return_value=notepad_win),
        ):
            r1 = agent.run("Switch back to Chrome")
            show_mock.assert_called_once()
            self.assertEqual(r1.response, "Bringing Google Chrome to the front.")

        # Already focused
        with (
            patch.object(wm, "find_application_windows", return_value=[chrome_min]),
            patch.object(wm, "_validate_window", return_value=True),
            patch("desktop.window_manager.win32gui.IsIconic", return_value=False),
            patch.object(wm, "get_active_window", return_value=chrome_min),
        ):
            r2 = agent.run("Switch to Chrome")
            self.assertEqual(r2.response, "Google Chrome is already in focus.")

        # Windows rejects focus request -> reported honestly as unconfirmed
        with (
            patch.object(wm, "find_application_windows", return_value=[chrome_min]),
            patch.object(wm, "_validate_window", return_value=True),
            patch("desktop.window_manager.win32gui.IsIconic", return_value=False),
            patch("desktop.window_manager.win32gui.SetForegroundWindow"),
            patch("desktop.window_manager.win32gui.GetForegroundWindow", return_value=102),
            patch.object(wm, "get_active_window", return_value=notepad_win),
        ):
            r3 = agent.run("Switch to Chrome")
            self.assertEqual(r3.response, "Windows didn't confirm the window switch.")

    def test_b_ambiguous_app_only_phonetic_and_negation_guards(self):
        agent, llm, _, _, router = self._build_stack()

        # App-only utterance clarifies without invoking tools or LLM
        r_apps = agent.run("Chrome, Notepad")
        self.assertEqual(r_apps.iterations, 0)
        self.assertEqual(r_apps.tool_results, [])
        self.assertEqual(r_apps.response, "What would you like me to do with those applications?")

        # Phonetic lookalikes for close NEVER execute close
        for phrase in ("Prose, Chrome", "Vos, Chrome"):
            r_ph = agent.run(phrase)
            self.assertEqual(r_ph.iterations, 0)
            self.assertEqual(r_ph.tool_results, [])
            self.assertEqual(r_ph.response, "What would you like me to do with Chrome?")

        # Garbled switch asks confirmation instead of claiming "You're back in Chrome."
        r_gb = agent.run("It's back to Chrome")
        self.assertEqual(r_gb.iterations, 0)
        self.assertEqual(r_gb.tool_results, [])
        self.assertEqual(r_gb.response, "Did you mean switch back to Chrome?")
        agent.pending_actions.clear()

        # Negations & informational questions never route to executable desktop commands
        for safe_phrase in (
            "Don't close Chrome.",
            "Do not minimize Notepad.",
            "Never open that application.",
            "I don't want you to close Chrome.",
            "What happens if I close Chrome?",
            "Explain how to minimize a window.",
            "Can Chrome be minimized?",
            "I opened Chrome yesterday.",
            "Chrome is already open.",
            "I think Chrome is running.",
            "Don't switch to Chrome, just explain how it works.",
            "How do I open Chrome using Python?",
        ):
            with self.subTest(phrase=safe_phrase):
                self.assertIsNone(router.route(safe_phrase), msg=f"Should not route: {safe_phrase}")

        llm.client.chat.assert_not_called()

    def test_c_grounding_blocks_false_switch_and_live_state_claims(self):
        agent, llm, _, memory, _ = self._build_stack()

        for hallucination in (
            "You're back in Chrome.",
            "Switching back to Chrome. Done.",
            "Chrome is active. Notepad is now open.",
            "Created a file named main.py in the Project W folder.",
        ):
            grounded = agent._enforce_response_grounding(hallucination, [])
            self.assertNotEqual(grounded, hallucination, msg=f"Should block hallucination: {hallucination}")

        # Streaming path blocks ungrounded live state & completion claims before TTS
        def fake_state_stream(*args, **kwargs):
            yield "Chrome "
            yield "is active. Notepad is now open."

        llm.generate_stream = fake_state_stream
        streamed = "".join(agent.generate_stream("Tell me something interesting."))
        self.assertNotIn("Chrome is active", streamed)

        # Memory rejects unverified live-state/completion claims
        memory.add_turn("It's back to Chrome", "You're back in Chrome.")
        memory.add_turn("Switch", "Switching back to Chrome. Done.")
        self.assertEqual(memory.get_messages(), [])

    def test_d_bounded_foreground_history_expiry_validation_and_session_reset(self):
        agent, _, wm, _, _ = self._build_stack()
        chrome_win = WindowInfo(101, 201, "Chrome", "chrome.exe", False, False)
        notepad_win = WindowInfo(102, 202, "Notepad", "notepad.exe", False, False)

        # No history -> unavailable
        self.assertEqual(wm.switch_previous_window()["status"], "previous_window_unavailable")

        # Record Chrome -> Notepad transition
        with (
            patch.object(wm, "_validate_window", return_value=True),
            patch.object(wm, "get_active_window", side_effect=[chrome_win, notepad_win, notepad_win, notepad_win]),
            patch("desktop.window_manager.win32gui.IsIconic", return_value=False),
            patch("desktop.window_manager.win32gui.SetForegroundWindow"),
            patch("desktop.window_manager.win32gui.GetForegroundWindow", return_value=101),
        ):
            wm.capture_foreground_context()
            wm.capture_foreground_context()
            sw = wm.switch_previous_window()
            self.assertEqual(sw["status"], "focused")
            self.assertEqual(sw["application"], "Google Chrome")

        # Invalid/closed/reused handle rejected
        with patch.object(wm, "_validate_window", return_value=False):
            self.assertEqual(wm.switch_previous_window()["status"], "previous_window_unavailable")

        # Session reset clears history
        with patch.object(wm, "_validate_window", return_value=True), patch.object(wm, "get_active_window", side_effect=[chrome_win, notepad_win]):
            wm.capture_foreground_context()
            wm.capture_foreground_context()
        agent.reset_session()
        self.assertEqual(wm.switch_previous_window()["status"], "previous_window_unavailable")

    def test_f_llm_warmup_breakdown_telemetry(self):
        with patch("intelligence.llm.Client"):
            llm = LocalLLM(memory=ConversationMemory())
            llm.client.chat.return_value = _make_llm_response(
                content="OK",
                load_duration=12_500_000_000,
                prompt_eval_duration=400_000_000,
                eval_duration=100_000_000,
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                total = llm.warmup()
        self.assertGreaterEqual(total, 0.0)
        out = buf.getvalue()
        self.assertIn("load=12.50s", out)
        self.assertIn("prompt_eval=0.40s", out)
        self.assertIn("eval=0.10s", out)


if __name__ == "__main__":
    unittest.main()
