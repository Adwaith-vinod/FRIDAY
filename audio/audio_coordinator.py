from collections import deque
from threading import RLock
from typing import Optional

import numpy as np

from audio.stream import AudioChunk, AudioStream


class FullDuplexAudioCoordinator:
    """Coordinate a single active 16 kHz microphone stream with deduplication and pre-roll."""

    def __init__(
        self,
        stream: AudioStream,
        pre_roll_blocks: int = 10,
    ):
        self.stream = stream
        self.pre_roll_blocks = pre_roll_blocks
        self._lock = RLock()
        self._pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_blocks)
        self._pending_followup_text: Optional[str] = None
        self._last_sequence: Optional[int] = None

    def ensure_started(self) -> None:
        if not self.stream.is_running:
            with self._lock:
                self._last_sequence = None
            self.stream.start()

    def stop(self) -> None:
        with self._lock:
            self._pre_roll.clear()
            self._pending_followup_text = None
            self._last_sequence = None
        self.stream.stop()

    def clear_stale_audio(self) -> None:
        """Discard stale queued mic audio from before interruption/playback boundary."""
        with self._lock:
            self._pre_roll.clear()
            self._last_sequence = None
        self.stream.clear_buffer()

    def append_pre_roll(self, samples_f32: np.ndarray) -> None:
        with self._lock:
            self._pre_roll.append(samples_f32.copy())

    def drain_pre_roll(self) -> list[np.ndarray]:
        with self._lock:
            frames = list(self._pre_roll)
            self._pre_roll.clear()
            return frames

    def set_pending_followup_text(self, text: Optional[str]) -> None:
        with self._lock:
            self._pending_followup_text = text.strip() if text and text.strip() else None

    def pop_pending_followup_text(self) -> Optional[str]:
        with self._lock:
            text = self._pending_followup_text
            self._pending_followup_text = None
            return text

    def read_block(self, timeout: float = 0.04) -> Optional[AudioChunk]:
        """Read next monotonically increasing block, dropping duplicates or overflow corruption."""
        if not self.stream.is_running:
            return None
        chunk = self.stream.read(timeout=timeout)
        if chunk is None:
            return None
        with self._lock:
            if self._last_sequence is not None and chunk.sequence <= self._last_sequence:
                return None
            self._last_sequence = chunk.sequence
        return chunk
