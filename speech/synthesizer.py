from queue import Empty, Full, Queue
from threading import Event, Thread
from time import perf_counter
from typing import Iterable, Iterator, Optional

import numpy as np
import sounddevice as sd
import torch
from kokoro import KPipeline

from speech.text_chunker import StreamingTextChunker, normalize_for_speech


class SpeechSynthesizer:

    SAMPLE_RATE = 24000

    def __init__(
        self,
        voice="af_sarah",
        speed=0.95,
        language="a"
    ):
        if speed <= 0:
            raise ValueError("Speech speed must be positive.")

        self.voice = voice
        self.speed = speed

        self.pipeline = KPipeline(
            lang_code=language,
            repo_id="hexgrad/Kokoro-82M",
            device="cpu"
        )
        self._voice_pack = self.pipeline.load_voice(self.voice)

    def warmup(self, sample_text: str = "Ready.") -> float:
        """Run one silent synthesis pass so model weights and kernels are warm."""
        start_time = perf_counter()
        for _ in self.synthesize_chunk(sample_text):
            pass
        return perf_counter() - start_time

    def synthesize_chunk(self, text: str) -> Iterator[np.ndarray]:
        """Synthesize a single prepared text chunk into mono float32 (-1, 1) arrays."""
        text = text.strip()
        if not text:
            return

        voice_arg = getattr(self, "_voice_pack", None)
        if voice_arg is None:
            voice_arg = self.voice

        with torch.inference_mode():
            generator = self.pipeline(
                text,
                voice=voice_arg,
                speed=self.speed,
                split_pattern=None,
            )

            for _, _, audio in generator:
                if audio is None:
                    continue

                if isinstance(audio, torch.Tensor):
                    arr = audio.detach().cpu().numpy()
                else:
                    arr = np.asarray(audio)

                if arr.size == 0:
                    continue

                samples = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 1)
                yield samples

    def _playback_worker(
        self,
        audio_queue: Queue,
        errors: list,
        stop_event: Optional[Event] = None,
    ):
        try:
            with sd.OutputStream(
                samplerate=self.SAMPLE_RATE,
                channels=1,
                dtype="float32"
            ) as stream:
                while True:
                    if stop_event is not None and stop_event.is_set():
                        if hasattr(stream, "abort"):
                            try:
                                stream.abort()
                            except Exception:
                                pass
                        break

                    try:
                        audio = audio_queue.get(timeout=0.05)
                    except Empty:
                        continue

                    if audio is None:
                        break

                    if stop_event is not None and stop_event.is_set():
                        if hasattr(stream, "abort"):
                            try:
                                stream.abort()
                            except Exception:
                                pass
                        break

                    stream.write(audio)
        except Exception as error:
            errors.append(error)
            if stop_event is not None:
                stop_event.set()

    def speak(self, text: str, stop_event: Optional[Event] = None):
        """Synthesize and play text smoothly using sentence chunking and one stream."""
        text = text.strip()
        if not text:
            return

        chunker = StreamingTextChunker()
        chunks = chunker.feed(text) + chunker.finish()
        speech_chunks = [
            normalized
            for normalized in (normalize_for_speech(c) for c in chunks)
            if normalized
        ]
        if not speech_chunks:
            return

        self.speak_chunks(speech_chunks, stop_event=stop_event)

    def speak_chunks(self, chunks: Iterable[str], stop_event: Optional[Event] = None):
        """Synthesize and play an iterable of text chunks over one continuous stream."""
        start_time = perf_counter()
        audio_queue: Queue = Queue(maxsize=12)
        errors: list = []
        stop_event = stop_event or Event()

        playback_thread = Thread(
            target=self._playback_worker,
            args=(audio_queue, errors, stop_event),
            daemon=True,
        )
        playback_thread.start()

        first_audio = True

        try:
            for chunk_text in chunks:
                if stop_event.is_set():
                    break

                for samples in self.synthesize_chunk(chunk_text):
                    if errors or stop_event.is_set():
                        break

                    if first_audio:
                        elapsed = perf_counter() - start_time
                        print(f"[PERFORMANCE] TTS first audio: {elapsed:.2f}s")
                        first_audio = False

                    while not stop_event.is_set():
                        try:
                            audio_queue.put(samples, timeout=0.05)
                            break
                        except Full:
                            continue

                if errors:
                    raise RuntimeError("Audio playback failed.") from errors[0]
        except BaseException:
            stop_event.set()
            raise
        finally:
            # Ensure playback worker sees end-of-stream even if the queue was full.
            while True:
                try:
                    audio_queue.put(None, timeout=0.05)
                    break
                except Full:
                    if not playback_thread.is_alive():
                        break
                    try:
                        audio_queue.get_nowait()
                    except Empty:
                        pass

            while playback_thread.is_alive():
                playback_thread.join(timeout=0.05)

        if errors:
            raise RuntimeError("Audio playback failed.") from errors[0]
