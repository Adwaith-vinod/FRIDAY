from dataclasses import dataclass
from threading import Event
from time import perf_counter
from typing import Iterator, Optional

from ollama import Client

from intelligence.prompts import SYSTEM_PROMPT
from intelligence.conversation import ConversationMemory
from intelligence.context_manager import ContextBudgetManager


@dataclass
class LLMStreamMetrics:
    """Timing and token metrics collected during a streamed LLM call."""

    ttft_s: Optional[float] = None
    first_chunk_s: Optional[float] = None
    total_s: float = 0.0
    load_duration_s: float = 0.0
    prompt_eval_s: float = 0.0
    eval_s: float = 0.0
    eval_count: int = 0


class _ThinkingFilter:
    """Strip inline thinking blocks across streaming token fragments."""

    _OPEN_TAG = "<think>"
    _CLOSE_TAG = "</think>"

    def __init__(self):

        self._buffer = ""
        self._in_thinking = False

    def feed(self, fragment: str) -> str:
        """Return only visible non-thinking text."""

        if not fragment:
            return ""

        self._buffer += fragment

        visible_parts = []

        while self._buffer:

            if self._in_thinking:

                end_idx = self._buffer.find(
                    self._CLOSE_TAG
                )

                if end_idx != -1:

                    self._buffer = self._buffer[
                        end_idx + len(self._CLOSE_TAG):
                    ]

                    self._in_thinking = False

                    continue

                keep = len(self._CLOSE_TAG) - 1

                if len(self._buffer) > keep:

                    self._buffer = self._buffer[-keep:]

                break

            start_idx = self._buffer.find(
                self._OPEN_TAG
            )

            if start_idx != -1:

                if start_idx > 0:

                    visible_parts.append(
                        self._buffer[:start_idx]
                    )

                self._buffer = self._buffer[
                    start_idx + len(self._OPEN_TAG):
                ]

                self._in_thinking = True

                continue

            hold = self._partial_tag_suffix_len(
                self._buffer,
                self._OPEN_TAG,
            )

            if hold > 0:

                emit_len = len(self._buffer) - hold

                if emit_len > 0:

                    visible_parts.append(
                        self._buffer[:emit_len]
                    )

                    self._buffer = self._buffer[emit_len:]

                break

            visible_parts.append(self._buffer)

            self._buffer = ""

        return "".join(visible_parts)

    def flush(self) -> str:
        """Flush remaining visible text."""

        if self._in_thinking:

            self._buffer = ""

            return ""

        remaining = self._buffer

        self._buffer = ""

        return remaining

    @staticmethod
    def _partial_tag_suffix_len(
        text: str,
        tag: str,
    ) -> int:

        max_check = min(
            len(text),
            len(tag) - 1,
        )

        for length in range(max_check, 0, -1):

            if tag.startswith(text[-length:]):

                return length

        return 0


class LocalLLM:

    DEFAULT_OPTIONS = {
        "temperature": 0.4,
        "num_ctx": 4096,
        "num_predict": 256,
    }

    # Approximate character-based input budgeting.
    ESTIMATED_CHARS_PER_TOKEN = 3

    # Reserve space for message formatting and special tokens.
    CONTEXT_SAFETY_TOKENS = 128

    def __init__(
        self,
        model="qwen3:4b-instruct",
        host="http://127.0.0.1:11434",
        keep_alive="10m",
        memory: Optional[ConversationMemory] = None,
    ):

        self.model = model
        self.keep_alive = keep_alive

        self.memory = memory

        self.client = Client(
            host=host,
            timeout=120.0,
        )

    def _available_history_chars(
        self,
        text: str,
    ) -> int:
        """Estimate available context space for history."""

        context_tokens = self.DEFAULT_OPTIONS["num_ctx"]

        response_tokens = self.DEFAULT_OPTIONS["num_predict"]

        available_input_tokens = (
            context_tokens
            - response_tokens
            - self.CONTEXT_SAFETY_TOKENS
        )

        available_input_chars = (
            available_input_tokens
            * self.ESTIMATED_CHARS_PER_TOKEN
        )

        used_chars = (
            len(SYSTEM_PROMPT)
            + len(text)
        )

        return max(
            0,
            available_input_chars - used_chars,
        )

    def _build_messages(
        self,
        text: str,
        include_history: bool = True,
    ) -> list[dict[str, str]]:

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            }
        ]

        if include_history and self.memory is not None:

            available_chars = (
                self._available_history_chars(text)
            )

            messages.extend(
                self.memory.get_messages(
                    max_chars=available_chars
                )
            )

        messages.append({
            "role": "user",
            "content": text,
        })

        return ContextBudgetManager.budget_messages(
            messages,
            schemas=[],
            num_ctx=int(self.DEFAULT_OPTIONS.get("num_ctx", 4096)),
            num_predict=int(self.DEFAULT_OPTIONS.get("num_predict", 256)),
        )

    def warmup(self) -> float:
        """Preload the LLM without conversation history."""

        start_time = perf_counter()

        options = dict(self.DEFAULT_OPTIONS)

        options["num_predict"] = 1

        response = self.client.chat(
            model=self.model,
            messages=self._build_messages(
                "Ready.",
                include_history=False,
            ),
            stream=False,
            options=options,
            keep_alive=self.keep_alive,
        )

        total_s = perf_counter() - start_time
        load_ns = getattr(response, "load_duration", None)
        pe_ns = getattr(response, "prompt_eval_duration", None)
        ev_ns = getattr(response, "eval_duration", None)
        if any(isinstance(v, (int, float)) for v in (load_ns, pe_ns, ev_ns)):
            load_s = (load_ns or 0) / 1e9
            pe_s = (pe_ns or 0) / 1e9
            ev_s = (ev_ns or 0) / 1e9
            print(
                f"[PERFORMANCE] LLM warm-up breakdown | "
                f"load={load_s:.2f}s | prompt_eval={pe_s:.2f}s | "
                f"eval={ev_s:.2f}s | total={total_s:.2f}s"
            )

        return total_s

    def generate(self, text: str) -> str:

        text = text.strip()

        if not text:
            return ""

        messages = self._build_messages(text)

        start_time = perf_counter()

        response = self.client.chat(
            model=self.model,
            messages=messages,
            stream=False,
            options=dict(self.DEFAULT_OPTIONS),
            keep_alive=self.keep_alive,
        )

        elapsed = perf_counter() - start_time

        print(
            f"[PERFORMANCE] LLM generation: "
            f"{elapsed:.2f}s"
        )

        raw = (
            getattr(response.message, "content", "")
            or ""
        )

        thinking_filter = _ThinkingFilter()

        cleaned = (
            thinking_filter.feed(raw)
            + thinking_filter.flush()
        )

        return cleaned.strip()

    def generate_stream(
        self,
        text: str,
        metrics: Optional[LLMStreamMetrics] = None,
        cancel_event: Optional[Event] = None,
    ) -> Iterator[str]:
        """Stream response text incrementally from Ollama."""

        text = text.strip()

        if not text:
            return

        if cancel_event is not None and cancel_event.is_set():
            return

        messages = self._build_messages(text)

        start_time = perf_counter()

        thinking_filter = _ThinkingFilter()

        leading_stripped = False

        stream = self.client.chat(
            model=self.model,
            messages=messages,
            stream=True,
            options=dict(self.DEFAULT_OPTIONS),
            keep_alive=self.keep_alive,
        )

        try:

            for chunk in stream:

                if cancel_event is not None and cancel_event.is_set():
                    break

                message = getattr(
                    chunk,
                    "message",
                    None,
                )

                content = (
                    getattr(message, "content", None)
                    if message
                    else None
                )

                if content:

                    visible = thinking_filter.feed(
                        content
                    )

                    if not leading_stripped and visible:

                        visible = visible.lstrip()

                        if visible:

                            leading_stripped = True

                    if visible:

                        if (
                            metrics is not None
                            and metrics.ttft_s is None
                        ):

                            metrics.ttft_s = (
                                perf_counter()
                                - start_time
                            )

                        yield visible

                if (
                    getattr(chunk, "done", False)
                    and metrics is not None
                ):

                    metrics.load_duration_s = (
                        (
                            getattr(
                                chunk,
                                "load_duration",
                                0,
                            )
                            or 0
                        ) / 1e9
                    )

                    metrics.prompt_eval_s = (
                        (
                            getattr(
                                chunk,
                                "prompt_eval_duration",
                                0,
                            )
                            or 0
                        ) / 1e9
                    )

                    metrics.eval_s = (
                        (
                            getattr(
                                chunk,
                                "eval_duration",
                                0,
                            )
                            or 0
                        ) / 1e9
                    )

                    metrics.eval_count = (
                        getattr(
                            chunk,
                            "eval_count",
                            0,
                        )
                        or 0
                    )

            tail = thinking_filter.flush()

            if not leading_stripped and tail:

                tail = tail.lstrip()

            if tail:

                if (
                    metrics is not None
                    and metrics.ttft_s is None
                ):

                    metrics.ttft_s = (
                        perf_counter()
                        - start_time
                    )

                yield tail

        finally:

            if metrics is not None:

                metrics.total_s = (
                    perf_counter() - start_time
                )

            if hasattr(stream, "close"):

                stream.close()