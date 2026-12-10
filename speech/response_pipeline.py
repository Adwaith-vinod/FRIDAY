from dataclasses import dataclass, field
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import perf_counter
from typing import Callable, List, Optional

import numpy as np
import sounddevice as sd

from intelligence.llm import LLMStreamMetrics, LocalLLM
from speech.synthesizer import SpeechSynthesizer
from speech.text_chunker import StreamingTextChunker, normalize_for_speech


@dataclass
class AudioSegment:
    """One synthesized mono float32 audio segment ready for playback."""

    samples: np.ndarray
    chunk_index: int
    text_chunk: str
    tts_gen_s: float
    audio_duration_s: float


@dataclass
class ChunkTiming:
    """Per-chunk synthesis and audio duration record."""

    chunk_index: int
    char_count: int
    tts_gen_s: float
    audio_duration_s: float

    @property
    def rtf(self) -> float:
        if self.audio_duration_s <= 0:
            return 0.0
        return self.tts_gen_s / self.audio_duration_s


@dataclass
class PipelineMetrics:
    """End-to-end latency and audio continuity metrics for one spoken response."""

    llm_ttft_s: Optional[float] = None
    llm_first_chunk_s: Optional[float] = None
    llm_total_s: float = 0.0
    llm_load_s: float = 0.0
    tts_first_audio_s: Optional[float] = None
    tts_from_first_chunk_s: Optional[float] = None
    tts_total_gen_s: float = 0.0
    total_audio_duration_s: float = 0.0
    first_playback_submit_s: Optional[float] = None
    total_processing_s: float = 0.0
    total_to_playback_done_s: float = 0.0
    starvation_events: int = 0
    starvation_wait_s: float = 0.0
    device_underflows: int = 0
    chunk_timings: List[ChunkTiming] = field(default_factory=list)

    @property
    def tts_rtf(self) -> float:
        if self.total_audio_duration_s <= 0:
            return 0.0
        return self.tts_total_gen_s / self.total_audio_duration_s


class StreamingResponsePipeline:
    """Coordinate overlapped LLM streaming, Kokoro TTS synthesis, and audio playback."""

    def __init__(
        self,
        llm: LocalLLM,
        synthesizer: SpeechSynthesizer,
        text_queue_size: int = 8,
        audio_queue_size: int = 12,
        chunker_factory: Callable[[], StreamingTextChunker] = StreamingTextChunker,
    ):
        self.llm = llm
        self.synthesizer = synthesizer
        self.text_queue_size = text_queue_size
        self.audio_queue_size = audio_queue_size
        self.chunker_factory = chunker_factory

    def run(
        self,
        prompt: str,
        on_text_delta: Optional[Callable[[str], None]] = None,
    ) -> tuple[str, PipelineMetrics]:
        """Run one full prompt -> streamed text -> TTS -> playback turn synchronously."""
        metrics = PipelineMetrics()
        prompt = prompt.strip()
        if not prompt:
            return "", metrics

        pipeline_start = perf_counter()
        text_queue: Queue = Queue(maxsize=self.text_queue_size)
        audio_queue: Queue = Queue(maxsize=self.audio_queue_size)
        stop_event = Event()

        errors: List[BaseException] = []
        errors_lock = Lock()
        response_parts: List[str] = []
        first_chunk_time: List[Optional[float]] = [None]
        processing_done_time: List[Optional[float]] = [None]

        def record_error(exc: BaseException):
            with errors_lock:
                errors.append(exc)
                stop_event.set()

        def put_with_stop(target_queue: Queue, item) -> bool:
            while not stop_event.is_set():
                try:
                    target_queue.put(item, timeout=0.05)
                    return True
                except Full:
                    continue
            return False

        def put_sentinel(target_queue: Queue):
            while True:
                try:
                    target_queue.put(None, timeout=0.05)
                    return
                except Full:
                    if stop_event.is_set():
                        try:
                            target_queue.get_nowait()
                        except Empty:
                            pass

        def llm_worker():
            chunker = self.chunker_factory()
            llm_metrics = LLMStreamMetrics()
            chunk_index = 0

            def emit_chunk(raw_chunk: str):
                nonlocal chunk_index
                speech_text = normalize_for_speech(raw_chunk)
                if not speech_text:
                    return
                if first_chunk_time[0] is None:
                    now = perf_counter()
                    first_chunk_time[0] = now
                    metrics.llm_first_chunk_s = now - pipeline_start
                if put_with_stop(text_queue, (chunk_index, speech_text)):
                    chunk_index += 1

            try:
                for delta in self.llm.generate_stream(prompt, metrics=llm_metrics):
                    if stop_event.is_set():
                        break
                    response_parts.append(delta)
                    if on_text_delta is not None:
                        on_text_delta(delta)
                    for ready_chunk in chunker.feed(delta):
                        if stop_event.is_set():
                            break
                        emit_chunk(ready_chunk)

                if not stop_event.is_set():
                    for tail_chunk in chunker.finish():
                        if stop_event.is_set():
                            break
                        emit_chunk(tail_chunk)
            except BaseException as exc:
                record_error(exc)
            finally:
                metrics.llm_ttft_s = llm_metrics.ttft_s
                metrics.llm_total_s = llm_metrics.total_s
                metrics.llm_load_s = llm_metrics.load_duration_s
                put_sentinel(text_queue)

        def tts_worker():
            try:
                while not stop_event.is_set():
                    try:
                        item = text_queue.get(timeout=0.05)
                    except Empty:
                        continue

                    if item is None:
                        break

                    chunk_index, speech_text = item
                    t_gen0 = perf_counter()
                    chunk_samples_list = list(
                        self.synthesizer.synthesize_chunk(speech_text)
                    )
                    gen_dt = perf_counter() - t_gen0

                    if not chunk_samples_list:
                        continue

                    if len(chunk_samples_list) == 1:
                        combined = chunk_samples_list[0]
                    else:
                        combined = np.ascontiguousarray(
                            np.concatenate(chunk_samples_list, axis=0),
                            dtype=np.float32,
                        )

                    audio_dur = combined.shape[0] / float(self.synthesizer.SAMPLE_RATE)
                    now = perf_counter()

                    if metrics.tts_first_audio_s is None:
                        metrics.tts_first_audio_s = now - pipeline_start
                        if first_chunk_time[0] is not None:
                            metrics.tts_from_first_chunk_s = now - first_chunk_time[0]

                    metrics.tts_total_gen_s += gen_dt
                    metrics.total_audio_duration_s += audio_dur
                    metrics.chunk_timings.append(
                        ChunkTiming(
                            chunk_index=chunk_index,
                            char_count=len(speech_text),
                            tts_gen_s=gen_dt,
                            audio_duration_s=audio_dur,
                        )
                    )

                    segment = AudioSegment(
                        samples=combined,
                        chunk_index=chunk_index,
                        text_chunk=speech_text,
                        tts_gen_s=gen_dt,
                        audio_duration_s=audio_dur,
                    )
                    put_with_stop(audio_queue, segment)
            except BaseException as exc:
                record_error(exc)
            finally:
                processing_done_time[0] = perf_counter()
                put_sentinel(audio_queue)

        def playback_worker():
            try:
                with sd.OutputStream(
                    samplerate=self.synthesizer.SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                ) as stream:
                    played_first = False

                    while not stop_event.is_set():
                        item = None
                        if played_first:
                            try:
                                item = audio_queue.get_nowait()
                            except Empty:
                                wait_start = perf_counter()
                                while not stop_event.is_set():
                                    try:
                                        item = audio_queue.get(timeout=0.05)
                                        break
                                    except Empty:
                                        continue
                                if stop_event.is_set():
                                    break
                                if item is not None:
                                    wait_dt = perf_counter() - wait_start
                                    if wait_dt >= 0.02:
                                        metrics.starvation_events += 1
                                        metrics.starvation_wait_s += wait_dt
                        else:
                            while not stop_event.is_set():
                                try:
                                    item = audio_queue.get(timeout=0.05)
                                    break
                                except Empty:
                                    continue

                        if stop_event.is_set() or item is None:
                            break

                        if not played_first:
                            metrics.first_playback_submit_s = (
                                perf_counter() - pipeline_start
                            )
                            played_first = True

                        underflowed = stream.write(item.samples)
                        if underflowed:
                            metrics.device_underflows += 1
            except BaseException as exc:
                record_error(exc)

        t_llm = Thread(target=llm_worker, name="friday-llm", daemon=True)
        t_tts = Thread(target=tts_worker, name="friday-tts", daemon=True)
        t_play = Thread(target=playback_worker, name="friday-playback", daemon=True)

        t_llm.start()
        t_tts.start()
        t_play.start()

        try:
            for worker in (t_llm, t_tts, t_play):
                while worker.is_alive():
                    worker.join(timeout=0.05)
        except BaseException:
            stop_event.set()
            for worker in (t_llm, t_tts, t_play):
                worker.join(timeout=1.0)
            raise

        end_time = perf_counter()
        metrics.total_to_playback_done_s = end_time - pipeline_start
        if processing_done_time[0] is not None:
            metrics.total_processing_s = processing_done_time[0] - pipeline_start
        else:
            metrics.total_processing_s = metrics.total_to_playback_done_s

        if errors:
            raise errors[0]

        return "".join(response_parts).strip(), metrics
