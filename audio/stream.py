import sounddevice as sd
import numpy as np

from queue import Queue, Full, Empty
from dataclasses import dataclass


@dataclass
class AudioChunk:

    samples: np.ndarray
    sequence: int
    input_overflow: bool


class AudioStream:

    def __init__(
        self,
        sample_rate=16000,
        channels=1,
        block_size=1600,
        queue_size=50,
        device=None
    ):

        if min(sample_rate, channels, block_size, queue_size) <= 0:
            raise ValueError("Audio settings must be positive.")

        self.sample_rate = sample_rate
        self.channels = channels
        self.block_size = block_size
        self.device = device

        self._queue = Queue(maxsize=queue_size)
        self._stream = None

        self._sequence = 0
        self._dropped_blocks = 0

    @property
    def is_running(self):

        return (
            self._stream is not None
            and self._stream.active
        )

    @property
    def dropped_blocks(self):

        return self._dropped_blocks

    @property
    def pending_blocks(self):

        return self._queue.qsize()

    def validate_device(self):

        sd.check_input_settings(
            device=self.device,
            channels=self.channels,
            dtype="int16",
            samplerate=self.sample_rate
        )

    def _audio_callback(
        self,
        indata,
        frames,
        time_info,
        status
    ):

        self._sequence += 1

        chunk = AudioChunk(
            samples=indata.copy(),
            sequence=self._sequence,
            input_overflow=bool(status.input_overflow)
        )

        try:

            self._queue.put_nowait(chunk)

        except Full:

            self._dropped_blocks += 1

    def clear_buffer(self):

        while True:

            try:

                self._queue.get_nowait()

            except Empty:

                break

    def start(self):

        if self.is_running:
            return

        self.stop()

        self.validate_device()

        self._sequence = 0
        self._dropped_blocks = 0

        stream = sd.InputStream(
            device=self.device,
            samplerate=self.sample_rate,
            channels=self.channels,
            blocksize=self.block_size,
            dtype="int16",
            callback=self._audio_callback
        )

        try:

            stream.start()

        except Exception:

            stream.close()
            raise

        self._stream = stream

    def read(self, timeout=1.0):

        if not self.is_running:

            raise RuntimeError("Audio stream is not running.")

        try:

            return self._queue.get(timeout=timeout)

        except Empty:

            return None

    def stop(self):

        try:

            if self._stream is not None:

                try:

                    self._stream.stop()

                finally:

                    self._stream.close()

        finally:

            self._stream = None
            self.clear_buffer()

    def __enter__(self):

        self.start()

        return self

    def __exit__(self, exc_type, exc_value, traceback):

        self.stop()


def calculate_rms(audio):

    audio = audio.astype(np.float32)

    return float(np.sqrt(np.mean(audio ** 2)))