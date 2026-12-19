import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from audio.audio_coordinator import FullDuplexAudioCoordinator
from audio.stream import AudioChunk
from core.cancellation import CancellationToken
from core.session import ConversationSession, ExecutionState
from desktop.file_discovery import FileLocationDiscovery
from desktop.file_manager import FileManager
from desktop.file_search import FileSearchEngine
from intelligence.agent import FridayAgent
from intelligence.command_router import CommandRouter
from intelligence.conversation import ConversationMemory
from intelligence.llm import LocalLLM
from speech.interruption_detector import InterruptionDetector, PlaybackEchoMonitor
from speech.response_pipeline import StreamingResponsePipeline
from tools.executor import ToolExecutor
from tools.file_tools import register_file_tools
from tools.permissions import PermissionManager
from tools.registry import ToolRegistry


class FakeSynth:
    SAMPLE_RATE = 24000

    def __init__(self, delay_per_chunk: float = 0.0):
        self.delay_per_chunk = delay_per_chunk
        self.calls: list[str] = []

    def synthesize_chunk(self, text: str):
        self.calls.append(text)
        if self.delay_per_chunk:
            time.sleep(self.delay_per_chunk)
        # Produce 0.4s mono float32 segment (9600 samples)
        yield np.full((9600, 1), 0.1, dtype=np.float32)


class FakeOutputStream:
    def __init__(self, written_chunks: list, abort_flag: list, write_delay: float = 0.05, raise_on_abort: bool = False):
        self.written_chunks = written_chunks
        self.abort_flag = abort_flag
        self.write_delay = write_delay
        self.raise_on_abort = raise_on_abort
        self._aborted = threading.Event()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def abort(self):
        self.abort_flag.append("aborted")
        self._aborted.set()
        if self.raise_on_abort:
            raise RuntimeError("Simulated portaudio abort error")

    def write(self, samples):
        if self._aborted.is_set():
            return False
        self.written_chunks.append(samples)
        # Simulate real-time playback wait interruptible by abort().
        self._aborted.wait(timeout=self.write_delay)
        return False


class TestVoiceInterruptionAndCancellation(unittest.TestCase):
    def test_interruption_during_llm_tts_and_playback_stops_promptly_with_no_stale_audio(self):
        written: list = []
        abort_events: list = []

        class SlowStreamingLLM:
            def generate_stream(self, prompt, metrics=None, cancel_event=None):
                chunks = [
                    "Transformers use attention. ",
                    "Keys and queries interact. ",
                    "Multi-head attention projects subspaces. ",
                    "Residual connections stabilize training. ",
                    "This final sentence should never be spoken.",
                ]
                for c in chunks:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    yield c
                    time.sleep(0.05)

        synth = FakeSynth(delay_per_chunk=0.02)
        pipeline = StreamingResponsePipeline(
            llm=SlowStreamingLLM(),
            synthesizer=synth,
            text_queue_size=4,
            audio_queue_size=4,
        )
        token = CancellationToken()

        def stream_factory(**kwargs):
            return FakeOutputStream(written, abort_events, write_delay=0.08)

        with patch("speech.response_pipeline.sd.OutputStream", side_effect=stream_factory):
            def trigger_mute():
                time.sleep(0.10)
                token.cancel("mute_interruption")

            t = threading.Thread(target=trigger_mute, daemon=True)
            t.start()
            t0 = time.perf_counter()
            spoken, metrics = pipeline.run("Explain transformers", cancel_token=token)
            elapsed = time.perf_counter() - t0
            t.join(timeout=1.0)

        self.assertTrue(metrics.interrupted)
        self.assertEqual(metrics.interruption_reason, "mute_interruption")
        self.assertIn("aborted", abort_events)
        self.assertLess(elapsed, 0.8)
        self.assertNotIn("final sentence should never be spoken", spoken)
        self.assertLessEqual(metrics.heard_chunks, metrics.submitted_chunks)

        # Ensure subsequent uninterrupted turn plays normally cleanly without stale state.
        written2: list = []
        abort2: list = []
        with patch("speech.response_pipeline.sd.OutputStream", side_effect=lambda **kw: FakeOutputStream(written2, abort2, write_delay=0.01)):
            full2, m2 = pipeline.run("Quick question")
        self.assertFalse(m2.interrupted)
        self.assertIn("This final sentence should never be spoken.", full2)
        self.assertGreater(len(written2), 0)

    def test_playback_cancellation_errors_handled_without_deadlock_and_workers_clean_up(self):
        written: list = []
        abort_events: list = []

        class FastLLM:
            def generate_stream(self, prompt, metrics=None, cancel_event=None):
                yield "Sentence one here. Sentence two here. Sentence three here."

        pipeline = StreamingResponsePipeline(llm=FastLLM(), synthesizer=FakeSynth())
        token = CancellationToken()

        with patch(
            "speech.response_pipeline.sd.OutputStream",
            side_effect=lambda **kw: FakeOutputStream(written, abort_events, write_delay=0.08, raise_on_abort=True),
        ):
            threading.Timer(0.04, lambda: token.cancel("mute")).start()
            spoken, metrics = pipeline.run("Hello", cancel_token=token)

        self.assertTrue(metrics.interrupted)
        self.assertIn("aborted", abort_events)

    def test_echo_monitor_prevents_self_interruption_when_friday_says_mute(self):
        echo_monitor = PlaybackEchoMonitor(playback_sample_rate=24000, mic_sample_rate=16000)
        # Simulate FRIDAY speaking a phrase containing 'mute button' at 24 kHz.
        t_24k = np.linspace(0, 0.25, 6000, endpoint=False, dtype=np.float32)
        speaker_sig = 0.25 * np.sin(2 * np.pi * 440.0 * t_24k) + 0.10 * np.sin(2 * np.pi * 880.0 * t_24k)
        echo_monitor.record_playback(speaker_sig)

        # Microphone hears attenuated, delayed copy of FRIDAY's own speaker output (no user voice).
        from scipy.signal import resample_poly

        mic_ref_16k = resample_poly(speaker_sig, 2, 3).astype(np.float32)
        mic_frame = 0.45 * mic_ref_16k[500 : 500 + 512]
        analysis = echo_monitor.analyze_mic_frame(mic_frame)
        self.assertTrue(analysis.echo_dominated)
        self.assertGreaterEqual(analysis.correlation, 0.55)

        # Detector fed echo-dominated frames + even a fake transcriber returning 'mute' MUST NOT fire!
        fake_vad = MagicMock()
        fake_vad.is_speech.return_value = True
        stt = MagicMock(return_value="mute")
        detector = InterruptionDetector(vad=fake_vad, keyword_transcriber=stt, echo_monitor=echo_monitor)
        for _ in range(12):
            res = detector.process_frame((mic_frame * 32767).astype(np.int16))
            self.assertFalse(res.detected)
        stt.assert_not_called()

        # When echo stops or user speaks uncorrelated voice (e.g. headphones / double-talk), 'Mute' triggers!
        echo_monitor.clear()
        t_16k = np.linspace(0, 512 / 16000.0, 512, endpoint=False, dtype=np.float32)
        user_frame = (0.3 * np.sin(2 * np.pi * 210.0 * t_16k) * 32767).astype(np.int16)
        fake_vad.is_speech.side_effect = [True, True, True, True, True, False, False, False, False, False, False]
        triggered = False
        for _ in range(11):
            r = detector.process_frame(user_frame)
            if r.detected:
                triggered = True
                break
        self.assertTrue(triggered)
        stt.assert_called_once()

    def test_false_activation_prevention_rejects_stop_and_ordinary_speech(self):
        for phrase in ("stop", "hello", "mute button", "please continue", "what is mute"):
            self.assertIsNone(InterruptionDetector.parse_mute_command(phrase))

        self.assertEqual(InterruptionDetector.parse_mute_command("Mute"), ("mute", ""))
        self.assertEqual(InterruptionDetector.parse_mute_command("FRIDAY, mute"), ("mute", ""))
        self.assertEqual(
            InterruptionDetector.parse_mute_command("Mute, explain that in simpler terms"),
            ("mute", "explain that in simpler terms"),
        )

    def test_session_states_memory_and_interrupted_confirmation_safety(self):
        session = ConversationSession()
        session.activate()
        self.assertEqual(session.execution_state, ExecutionState.LISTENING)
        session.set_execution_state(ExecutionState.PROCESSING)
        session.set_execution_state(ExecutionState.SPEAKING)
        session.handle_interruption()
        self.assertEqual(session.execution_state, ExecutionState.INTERRUPTING)
        self.assertTrue(session.is_active)  # Must NOT return to STANDBY!
        session.finish_interruption_to_listening()
        self.assertEqual(session.execution_state, ExecutionState.LISTENING)

        # Interrupted conversation memory stores conservative heard prefix only, never 'Mute' or unsaid text.
        mem = ConversationMemory()
        mem.add_interrupted_turn("Explain neural networks", "Neural networks are computational models")
        msgs = mem.get_messages()
        self.assertEqual(msgs[0]["content"], "Explain neural networks")
        self.assertEqual(msgs[1]["content"], "Neural networks are computational models [interrupted]")
        self.assertNotIn("Mute", str(msgs))

        # Pending destructive file confirmation is invalidated if FRIDAY is interrupted while speaking it!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dl = root / "Downloads"
            dl.mkdir()
            secret = dl / "Important.txt"
            secret.write_text("keep safe", encoding="utf-8")

            disc = FileLocationDiscovery(project_roots=[root], app_base_dir=root / "APP")
            with patch.object(
                disc,
                "get_known_folders",
                return_value={
                    "downloads": dl,
                    "desktop": root,
                    "documents": root,
                    "pictures": root,
                    "videos": root,
                    "music": root,
                    "home": root,
                    "friday_project": root,
                    "projects_root": root,
                },
            ):
                fm = FileManager(discovery=disc, search_engine=FileSearchEngine(discovery=disc, enable_windows_search_index=False))
                reg = ToolRegistry()
                register_file_tools(reg, fm)
                perm = PermissionManager()
                exe = ToolExecutor(reg, perm)
                with patch("intelligence.llm.Client"):
                    llm = LocalLLM(memory=mem)
                agent = FridayAgent(llm, reg, exe, command_router=CommandRouter(), file_manager=fm)

                prep_res = agent.run("Delete Important.txt")
                self.assertIn("Recycle Bin", prep_res.response)
                self.assertIsNotNone(agent.pending_actions.get_active())

                # User says "Mute" during confirmation prompt -> agent.on_interrupted() clears it!
                agent.on_interrupted()
                self.assertIsNone(agent.pending_actions.get_active())

                # A later "Yes" must NOT delete the file!
                with patch("win32com.shell.shell.SHFileOperation") as sh_mock:
                    agent.run("Yes")
                    sh_mock.assert_not_called()
                self.assertTrue(secret.exists())

    def test_cooperative_cancellation_of_readonly_search_and_safe_mutation_handling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dl = root / "Downloads"
            dl.mkdir()
            (dl / "alpha.txt").write_text("1", encoding="utf-8")

            disc = FileLocationDiscovery(project_roots=[root], app_base_dir=root / "APP")
            fm = FileManager(discovery=disc, search_engine=FileSearchEngine(discovery=disc, enable_windows_search_index=False))

            # Cooperative cancellation stops read-only search cleanly.
            cancel_ev = threading.Event()
            cancel_ev.set()
            res = fm.search_files(query="alpha", location=str(dl), cancel_event=cancel_ev)
            self.assertEqual(res["status"], "canceled")

            # Coordinator stores follow-up text and cleans stale audio cleanly.
            mock_stream = MagicMock()
            mock_stream.is_running = True
            coord = FullDuplexAudioCoordinator(stream=mock_stream)
            coord.append_pre_roll(np.zeros(512, dtype=np.float32))
            coord.set_pending_followup_text("explain that simply")
            self.assertEqual(coord.pop_pending_followup_text(), "explain that simply")
            self.assertIsNone(coord.pop_pending_followup_text())
            coord.clear_stale_audio()
            mock_stream.clear_buffer.assert_called_once()

    def test_repeated_interruptions_work_reliably(self):
        class EchoLLM:
            def generate_stream(self, prompt, metrics=None, cancel_event=None):
                for _ in range(5):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    yield "Chunk of spoken output. "
                    time.sleep(0.03)

        pipeline = StreamingResponsePipeline(llm=EchoLLM(), synthesizer=FakeSynth())
        for turn in range(3):
            written: list = []
            aborts: list = []
            token = CancellationToken()
            threading.Timer(0.05, lambda tok=token: tok.cancel("mute")).start()
            with patch(
                "speech.response_pipeline.sd.OutputStream",
                side_effect=lambda **kw: FakeOutputStream(written, aborts, write_delay=0.06),
            ):
                _, m = pipeline.run(f"Turn {turn}", cancel_token=token)
            self.assertTrue(m.interrupted)
            self.assertIn("aborted", aborts)


if __name__ == "__main__":
    unittest.main()
