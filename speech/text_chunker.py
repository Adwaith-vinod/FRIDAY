import re
from typing import List


_ABBREVIATIONS = {
    "mr",
    "mrs",
    "ms",
    "dr",
    "prof",
    "sr",
    "jr",
    "st",
    "vs",
    "etc",
    "fig",
    "no",
    "approx",
    "inc",
    "ltd",
    "e.g",
    "i.e",
    "u.s",
    "u.k",
    "a.m",
    "p.m",
}

_SENTENCE_END_CHARS = {".", "!", "?"}
_CLOSING_CHARS = {'"', "'", ")", "]", "”", "’"}
_CLAUSE_CHARS = {",", ";", ":", "—", "–"}

_RE_HORIZONTAL_RULE = re.compile(r"^\s*[-*_]{3,}\s*$", re.MULTILINE)
_RE_HEADING_PREFIX = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_RE_BULLET_PREFIX = re.compile(r"(?m)^\s*[-*+•]\s+")
_RE_MARKDOWN_DECORATION = re.compile(r"[`*_~]+")
_RE_WHITESPACE = re.compile(r"\s+")
_RE_HAS_SPEAKABLE = re.compile(r"[A-Za-z0-9]")


def normalize_for_speech(text: str) -> str:
    """Lightly clean markdown/formatting symbols for TTS without altering meaning."""
    if not text:
        return ""

    cleaned = _RE_HORIZONTAL_RULE.sub(" ", text)
    cleaned = _RE_HEADING_PREFIX.sub("", cleaned)
    cleaned = _RE_BULLET_PREFIX.sub("", cleaned)
    cleaned = _RE_MARKDOWN_DECORATION.sub("", cleaned)
    cleaned = _RE_WHITESPACE.sub(" ", cleaned).strip()

    if not _RE_HAS_SPEAKABLE.search(cleaned):
        return ""

    return cleaned


class StreamingTextChunker:
    """Assemble streamed LLM token fragments into natural spoken chunks."""

    def __init__(
        self,
        first_min_chars: int = 22,
        first_soft_max_chars: int = 48,
        first_hard_max_chars: int = 75,
        min_chunk_chars: int = 30,
        clause_split_chars: int = 110,
        hard_max_chars: int = 170,
    ):
        self.first_min_chars = first_min_chars
        self.first_soft_max_chars = first_soft_max_chars
        self.first_hard_max_chars = first_hard_max_chars
        self.min_chunk_chars = min_chunk_chars
        self.clause_split_chars = clause_split_chars
        self.hard_max_chars = hard_max_chars

        self._buffer = ""
        self._emitted_count = 0

    def feed(self, fragment: str) -> List[str]:
        """Feed a streamed LLM fragment and return zero or more ready speech chunks."""
        if not fragment:
            return []

        self._buffer += fragment
        ready: List[str] = []

        while True:
            split_idx = self._find_split_index()
            if split_idx is None:
                break

            chunk = self._buffer[:split_idx].strip()
            self._buffer = self._buffer[split_idx:].lstrip()
            if chunk:
                ready.append(chunk)
                self._emitted_count += 1

        return ready

    def finish(self) -> List[str]:
        """Flush any remaining buffered text when the LLM stream ends."""
        remaining = self._buffer.strip()
        self._buffer = ""
        if not remaining:
            return []
        self._emitted_count += 1
        return [remaining]

    def _current_limits(self) -> tuple[int, int, int]:
        if self._emitted_count == 0:
            return (
                self.first_min_chars,
                self.first_soft_max_chars,
                self.first_hard_max_chars,
            )
        return (
            self.min_chunk_chars,
            self.clause_split_chars,
            self.hard_max_chars,
        )

    def _find_split_index(self) -> int | None:
        buf = self._buffer
        if not buf:
            return None

        min_chars, soft_max, hard_max = self._current_limits()

        # 1. Look for a confirmed sentence boundary or newline boundary.
        sentence_split = self._find_sentence_or_newline_split(buf, min_chars)
        if sentence_split is not None:
            return sentence_split

        # 2. If buffer is getting long without a sentence end, split at a clause boundary.
        if len(buf) >= soft_max:
            clause_split = self._find_clause_split(buf, min_chars, hard_max)
            if clause_split is not None:
                return clause_split

        # 3. Fallback for long unpunctuated text: split at whitespace without cutting words.
        if len(buf) >= hard_max:
            space_split = self._find_whitespace_split(buf, hard_max)
            if space_split is not None:
                return space_split

        return None

    def _find_sentence_or_newline_split(self, buf: str, min_chars: int) -> int | None:
        n = len(buf)
        i = 0
        while i < n:
            ch = buf[i]

            # Newline boundary (especially useful for headings/lists without periods).
            if ch == "\n":
                if i >= min_chars:
                    return i + 1
                # Double newline is a paragraph break; still merge tiny intros if very short.
                if i + 1 < n and buf[i + 1] == "\n" and i >= 24:
                    return i + 2
                i += 1
                continue

            if ch in _SENTENCE_END_CHARS:
                end = i + 1
                while end < n and buf[end] in _SENTENCE_END_CHARS:
                    end += 1
                while end < n and buf[end] in _CLOSING_CHARS:
                    end += 1

                # Wait for at least one character after punctuation so decimals (3.14),
                # multi-dot abbreviations, and closing quotes aren't split prematurely.
                if end >= n:
                    return None

                if not buf[end].isspace():
                    i = end
                    continue

                if ch == "." and self._is_non_breaking_period(buf, i):
                    i = end
                    continue

                if end >= min_chars:
                    return end

                i = end
                continue

            i += 1

        return None

    @staticmethod
    def _is_non_breaking_period(buf: str, dot_idx: int) -> bool:
        # Decimal/version numbers like "3.14" or "v1.0" (when followed by space? usually
        # handled above, plus check digit before dot for numbered list items like "1. ").
        start = dot_idx - 1
        while start >= 0 and (buf[start].isalnum() or buf[start] == "."):
            start -= 1
        token = buf[start + 1:dot_idx].lower()
        if not token:
            return False

        if token in _ABBREVIATIONS:
            return True

        # Avoid splitting numbered list prefixes like "1." or "2." into tiny orphan chunks.
        if token.isdigit() and len(token) <= 2:
            return True

        # Single-letter middle initials (e.g. "J. Robert") excluding "I".
        if len(token) == 1 and buf[dot_idx - 1].isupper() and token != "i":
            return True

        return False

    @staticmethod
    def _find_clause_split(buf: str, min_chars: int, limit: int) -> int | None:
        search_end = min(len(buf), limit)
        # Prefer the latest clause boundary before `limit` that respects `min_chars`.
        for idx in range(search_end - 1, min_chars - 1, -1):
            ch = buf[idx]
            if ch in _CLAUSE_CHARS:
                end = idx + 1
                if end < len(buf) and buf[end].isspace():
                    return end
        return None

    @staticmethod
    def _find_whitespace_split(buf: str, limit: int) -> int | None:
        search_end = min(len(buf), limit)
        for idx in range(search_end - 1, 0, -1):
            if buf[idx].isspace():
                return idx
        # No whitespace at all up to limit; wait for the next space to avoid cutting a word.
        for idx in range(search_end, len(buf)):
            if buf[idx].isspace():
                return idx
        return None
