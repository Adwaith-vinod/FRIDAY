import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from intelligence.llm import LLMStreamMetrics, LocalLLM


def _make_chunk(content="", thinking=None, done=False, load_duration=0, prompt_eval_duration=0, eval_duration=0, eval_count=0):
    return SimpleNamespace(
        message=SimpleNamespace(content=content, thinking=thinking),
        done=done,
        load_duration=load_duration,
        prompt_eval_duration=prompt_eval_duration,
        eval_duration=eval_duration,
        eval_count=eval_count,
    )


class _ClosingStream:
    def __init__(self, items):
        self._items = iter(items)
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._items)

    def close(self):
        self.closed = True


class TestLocalLLMStreaming(unittest.TestCase):
    def _make_llm(self):
        llm = LocalLLM.__new__(LocalLLM)
        llm.memory = None
        llm.model = "qwen3:4b-instruct"
        llm.keep_alive = "10m"
        llm.client = MagicMock()
        return llm

    def test_empty_prompt_yields_nothing(self):
        llm = self._make_llm()
        self.assertEqual(list(llm.generate_stream("   ")), [])
        llm.client.chat.assert_not_called()

    def test_stream_handles_empty_chunks_and_closes_stream(self):
        llm = self._make_llm()
        stream = _ClosingStream([
            _make_chunk(content=""),
            _make_chunk(content="  All "),
            _make_chunk(content="systems "),
            _make_chunk(content=""),
            _make_chunk(content="nominal.", done=True, eval_count=3, eval_duration=100_000_000),
        ])
        llm.client.chat.return_value = stream

        metrics = LLMStreamMetrics()
        chunks = list(llm.generate_stream("Status?", metrics=metrics))

        self.assertEqual("".join(chunks), "All systems nominal.")
        self.assertTrue(stream.closed)
        self.assertIsNotNone(metrics.ttft_s)
        self.assertGreater(metrics.total_s, 0.0)
        self.assertEqual(metrics.eval_count, 3)

    def test_thinking_tags_stripped_across_split_chunks_and_thinking_field_ignored(self):
        llm = self._make_llm()
        stream = _ClosingStream([
            _make_chunk(content="<thi", thinking="secret"),
            _make_chunk(content="nk>internal reasoning"),
            _make_chunk(content="</thin"),
            _make_chunk(content="k>Ready, Boss."),
            _make_chunk(content=" Systems online.", done=True),
        ])
        llm.client.chat.return_value = stream

        result = "".join(llm.generate_stream("Hello"))
        self.assertEqual(result, "Ready, Boss. Systems online.")
        self.assertNotIn("internal", result)
        self.assertNotIn("secret", result)

    def test_final_partial_tag_prefix_flushed_if_not_thinking(self):
        llm = self._make_llm()
        stream = _ClosingStream([
            _make_chunk(content="Value <"),
            _make_chunk(content="t", done=True),
        ])
        llm.client.chat.return_value = stream

        result = "".join(llm.generate_stream("Compare"))
        self.assertEqual(result, "Value <t")

    def test_connection_error_propagates_and_closes_stream(self):
        llm = self._make_llm()

        class _FailingStream(_ClosingStream):
            def __next__(self):
                raise ConnectionError("Ollama unreachable")

        stream = _FailingStream([])
        llm.client.chat.return_value = stream

        with self.assertRaises(ConnectionError):
            list(llm.generate_stream("Hello"))

        self.assertTrue(stream.closed)

    def test_non_streaming_generate_preserved(self):
        llm = self._make_llm()
        llm.client.chat.return_value = SimpleNamespace(
            message=SimpleNamespace(content="<think>hidden</think>Always here, Boss.")
        )

        response = llm.generate("Are you there?")
        self.assertEqual(response, "Always here, Boss.")

    def test_warmup_uses_one_token_and_keep_alive(self):
        llm = self._make_llm()
        llm.client.chat.return_value = SimpleNamespace(done_reason="load")

        elapsed = llm.warmup()
        self.assertGreaterEqual(elapsed, 0.0)
        call_kwargs = llm.client.chat.call_args.kwargs
        self.assertEqual(call_kwargs["keep_alive"], "10m")
        self.assertEqual(call_kwargs["options"]["num_predict"], 1)


if __name__ == "__main__":
    unittest.main()
