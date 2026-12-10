import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from speech.response_pipeline import StreamingResponsePipeline
from speech.synthesizer import SpeechSynthesizer


class _FakeStream:
    def __init__(self, played_list, write_delay=0.0, fail_on_write=False, fail_on_open=False, close_flag=None):
        self.played_list = played_list
        self.write_delay = write_delay
        self.fail_on_write = fail_on_write
        self.fail_on_open = fail_on_open
        self.close_flag = close_flag

    def __enter__(self):
        if self.fail_on_open:
            raise RuntimeError("Audio device unavailable")
        return self

    def write(self, data):
        if self.fail_on_write:
            raise RuntimeError("Speaker disconnected")
        if self.write_delay:
            time.sleep(self.write_delay)
        self.played_list.append(data.copy())
        return False

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.close_flag is not None:
            self.close_flag.append(True)


class _FakeLLM:
    def __init__(self, responses):
        self._responses = list(responses)
        self._idx = 0

    def generate_stream(self, prompt, metrics=None):
        item = self._responses[self._idx]
        self._idx += 1
        if callable(item):
            yield from item()
        else:
            for frag in item:
                yield frag


class _FakeSynthesizer:
    SAMPLE_RATE = 24000

    def __init__(self, delay_per_chunk=0.0, fail_on_chunk=None):
        self.delay_per_chunk = delay_per_chunk
        self.fail_on_chunk = fail_on_chunk
        self.synthesized_texts = []
        self.call_count = 0

    def synthesize_chunk(self, text):
        idx = self.call_count
        self.call_count += 1
        if self.fail_on_chunk is not None and idx == self.fail_on_chunk:
            raise ValueError("Kokoro synthesis failed")
        if self.delay_per_chunk:
            time.sleep(self.delay_per_chunk)
        self.synthesized_texts.append(text)
        # Produce deterministic unique samples encoding chunk index for order/integrity verification.
        val = float(idx + 1)
        yield np.full((240, 1), val, dtype=np.float32)


class TestStreamingResponsePipeline(unittest.TestCase):
    def test_preserves_order_no_missing_or_duplicate_audio_across_multiple_turns(self):
        played = []
        closed_events = []

        def stream_factory(**kwargs):
            return _FakeStream(played, write_delay=0.005, close_flag=closed_events)

        llm = _FakeLLM([
            ["All core systems are nominal, Boss. ", "No critical issues found."],
            ["Second turn response is ready. ", "Everything remains stable."],
        ])
        synth = _FakeSynthesizer()
        pipeline = StreamingResponsePipeline(llm=llm, synthesizer=synth)

        with patch("speech.response_pipeline.sd.OutputStream", side_effect=stream_factory):
            resp1, m1 = pipeline.run("Status?")
            self.assertEqual(len(closed_events), 1)
            resp2, m2 = pipeline.run("Again?")
            self.assertEqual(len(closed_events), 2)

        self.assertEqual(resp1, "All core systems are nominal, Boss. No critical issues found.")
        self.assertEqual(resp2, "Second turn response is ready. Everything remains stable.")
        self.assertEqual(len(played), 4)
        self.assertEqual([float(arr[0, 0]) for arr in played], [1.0, 2.0, 3.0, 4.0])
        self.assertGreater(m1.total_to_playback_done_s, 0.0)
        self.assertGreater(m2.total_to_playback_done_s, 0.0)

        # Ensure no lingering FRIDAY worker threads remain after consecutive runs.
        alive_names = [t.name for t in threading.enumerate() if t.name.startswith("friday-")]
        self.assertEqual(alive_names, [])

    def test_empty_llm_response_completes_cleanly(self):
        played = []
        llm = _FakeLLM([["   ", ""]])
        synth = _FakeSynthesizer()
        pipeline = StreamingResponsePipeline(llm=llm, synthesizer=synth)

        with patch("speech.response_pipeline.sd.OutputStream", side_effect=lambda **kw: _FakeStream(played)):
            resp, metrics = pipeline.run("Hello")

        self.assertEqual(resp, "")
        self.assertEqual(played, [])
        self.assertEqual(synth.synthesized_texts, [])
        self.assertEqual(metrics.starvation_events, 0)

    def test_slow_llm_and_slow_tts_with_small_bounded_queues_backpressure(self):
        played = []

        def slow_llm():
            fragments = [
                "First sentence is long enough to emit immediately. ",
                "Second sentence is also long enough to emit cleanly. ",
                "Third sentence completes the slow generation test. ",
                "Fourth sentence verifies queue backpressure never drops audio.",
            ]
            for f in fragments:
                time.sleep(0.02)
                yield f

        llm = _FakeLLM([slow_llm])
        synth = _FakeSynthesizer(delay_per_chunk=0.03)
        pipeline = StreamingResponsePipeline(
            llm=llm,
            synthesizer=synth,
            text_queue_size=1,
            audio_queue_size=1,
        )

        with patch("speech.response_pipeline.sd.OutputStream", side_effect=lambda **kw: _FakeStream(played, write_delay=0.04)):
            resp, metrics = pipeline.run("Explain")

        self.assertIn("Fourth sentence", resp)
        self.assertEqual(len(played), 4)
        self.assertEqual([float(arr[0, 0]) for arr in played], [1.0, 2.0, 3.0, 4.0])
        self.assertGreaterEqual(metrics.starvation_events, 0)

    def test_ollama_connection_failure_propagates_and_terminates_workers(self):
        played = []

        def failing_llm():
            raise ConnectionError("Connection refused")
            yield ""  # pragma: no cover

        llm = _FakeLLM([failing_llm])
        synth = _FakeSynthesizer()
        pipeline = StreamingResponsePipeline(llm=llm, synthesizer=synth)

        with patch("speech.response_pipeline.sd.OutputStream", side_effect=lambda **kw: _FakeStream(played)):
            with self.assertRaises(ConnectionError):
                pipeline.run("Hi")

        alive_names = [t.name for t in threading.enumerate() if t.name.startswith("friday-")]
        self.assertEqual(alive_names, [])

    def test_tts_worker_failure_propagates_and_terminates_workers(self):
        played = []
        llm = _FakeLLM([["First sentence is ready to synthesize. ", "Second sentence follows."]])
        synth = _FakeSynthesizer(fail_on_chunk=0)
        pipeline = StreamingResponsePipeline(llm=llm, synthesizer=synth)

        with patch("speech.response_pipeline.sd.OutputStream", side_effect=lambda **kw: _FakeStream(played)):
            with self.assertRaises(ValueError):
                pipeline.run("Hi")

        alive_names = [t.name for t in threading.enumerate() if t.name.startswith("friday-")]
        self.assertEqual(alive_names, [])

    def test_playback_worker_failure_propagates_and_terminates_workers(self):
        played = []
        llm = _FakeLLM([["First sentence is ready to play. ", "Second sentence follows."]])
        synth = _FakeSynthesizer()
        pipeline = StreamingResponsePipeline(llm=llm, synthesizer=synth)

        with patch(
            "speech.response_pipeline.sd.OutputStream",
            side_effect=lambda **kw: _FakeStream(played, fail_on_write=True),
        ):
            with self.assertRaises(RuntimeError):
                pipeline.run("Hi")

        alive_names = [t.name for t in threading.enumerate() if t.name.startswith("friday-")]
        self.assertEqual(alive_names, [])

    def test_playback_finishes_before_run_returns(self):
        events = []

        class _TimedStream(_FakeStream):
            def write(self, data):
                events.append("write_start")
                time.sleep(0.05)
                events.append("write_end")
                return super().write(data)

            def __exit__(self, exc_type, exc_val, exc_tb):
                events.append("stream_closed")

        played = []
        llm = _FakeLLM([["Always here for you, Boss."]])
        synth = _FakeSynthesizer()
        pipeline = StreamingResponsePipeline(llm=llm, synthesizer=synth)

        with patch("speech.response_pipeline.sd.OutputStream", side_effect=lambda **kw: _TimedStream(played)):
            pipeline.run("Hi")
            events.append("returned_to_listener")

        self.assertEqual(events, ["write_start", "write_end", "stream_closed", "returned_to_listener"])

    def test_synthesizer_speak_streams_over_single_output_stream(self):
        open_count = 0
        played = []

        def stream_factory(**kwargs):
            nonlocal open_count
            open_count += 1
            return _FakeStream(played)

        synth = SpeechSynthesizer.__new__(SpeechSynthesizer)
        synth.voice = "af_sarah"
        synth.speed = 0.95
        synth._voice_pack = None
        synth.pipeline = lambda text, **kw: [(text, "", np.ones(120, dtype=np.float32))]

        with patch("speech.synthesizer.sd.OutputStream", side_effect=stream_factory):
            synth.speak("First sentence is long enough to emit cleanly. Second sentence follows here.")

        self.assertEqual(open_count, 1)
        self.assertEqual(len(played), 2)
        self.assertEqual(played[0].dtype, np.float32)
        self.assertEqual(played[0].shape, (120, 1))


if __name__ == "__main__":
    unittest.main()
