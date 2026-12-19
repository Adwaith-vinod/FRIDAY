from dataclasses import dataclass, field
import inspect
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import perf_counter
from typing import Callable, List, Optional

import numpy as np
import sounddevice as sd

from core.cancellation import CancellationToken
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
    """End-to-end latency, continuity, and interruption metrics for one spoken response."""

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
    interrupted: bool = False
    interruption_reason: str = ""
    response_id: str = ""
    cancel_to_playback_stop_ms: Optional[float] = None
    generated_text: str = ""
    spoken_text: str = ""
    synthesized_chunks: int = 0
    submitted_chunks: int = 0
    heard_chunks: int = 0

    @property
    def tts_rtf(self) -> float:
        if self.total_audio_duration_s <= 0:
            return 0.0
        return self.tts_total_gen_s / self.total_audio_duration_s


class StreamingResponsePipeline:
    """Coordinate overlapped LLM streaming, Kokoro TTS synthesis, audio playback, and instant cancellation."""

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

    @staticmethod
    def _drain_queue(q: Queue) -> None:
        while True:
            try:
                q.get_nowait()
            except Empty:
                break

    def _call_llm_stream(
        self,
        prompt: str,
        llm_metrics: LLMStreamMetrics,
        cancel_event: Event,
    ):
        gen_fn = self.llm.generate_stream
        try:
            sig = inspect.signature(gen_fn)
            if "cancel_event" in sig.parameters:
                return gen_fn(prompt, metrics=llm_metrics, cancel_event=cancel_event)
        except (ValueError, TypeError):
            pass
        return gen_fn(prompt, metrics=llm_metrics)

    def run(
        self,
        prompt: str,
        on_text_delta: Optional[Callable[[str], None]] = None,
        cancel_token: Optional[CancellationToken] = None,
        on_playback_chunk: Optional[Callable[[np.ndarray], None]] = None,
        on_speaking_started: Optional[Callable[[], None]] = None,
    ) -> tuple[str, PipelineMetrics]:
        """Run one streamed text -> TTS -> playback turn with cooperative cancellation support."""
        metrics = PipelineMetrics()
        prompt = prompt.strip()
        if not prompt:
            return "", metrics

        token = cancel_token or CancellationToken()
        metrics.response_id = token.response_id
        pipeline_start = perf_counter()
        text_queue: Queue = Queue(maxsize=self.text_queue_size)
        audio_queue: Queue = Queue(maxsize=self.audio_queue_size)
        stop_event = token.event

        errors: List[BaseException] = []
        errors_lock = Lock()
        stream_lock = Lock()
        active_stream: list = [None]
        response_parts: List[str] = []
        synthesized_texts: List[str] = []
        submitted_texts: List[str] = []
        heard_texts: List[str] = []
        state_lock = Lock()
        first_chunk_time: List[Optional[float]] = [None]
        processing_done_time: List[Optional[float]] = [None]
        playback_abort_time: List[Optional[float]] = [None]

        def abort_active_output() -> None:
            self._drain_queue(text_queue)
            self._drain_queue(audio_queue)
            with stream_lock:
                st = active_stream[0]
            if st is not None and hasattr(st, "abort"):
                try:
                    st.abort()
                except Exception:
                    pass
            playback_abort_time[0] = perf_counter()

        token.on_cancel(abort_active_output)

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
                        self._drain_queue(target_queue)

        def llm_worker():
            chunker = self.chunker_factory()
            llm_metrics = LLMStreamMetrics()
            chunk_index = 0

            def emit_chunk(raw_chunk: str):
                nonlocal chunk_index
                if stop_event.is_set():
                    return
                speech_text = normalize_for_speech(raw_chunk)
                if not speech_text:
                    return
                if first_chunk_time[0] is None:
                    now = perf_counter()
                    first_chunk_time[0] = now
                    metrics.llm_first_chunk_s = now - pipeline_start
                if put_with_stop(text_queue, (chunk_index, speech_text)):
                    chunk_index += 1

            stream_iter = None
            try:
                stream_iter = self._call_llm_stream(prompt, llm_metrics, stop_event)
                for delta in stream_iter:
                    if stop_event.is_set():
                        break
                    with state_lock:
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
                if not stop_event.is_set():
                    record_error(exc)
            finally:
                if hasattr(stream_iter, "close"):
                    try:
                        stream_iter.close()
                    except Exception:
                        pass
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

                    if item is None or stop_event.is_set():
                        break

                    chunk_index, speech_text = item
                    t_gen0 = perf_counter()
                    chunk_samples_list = []
                    for arr in self.synthesizer.synthesize_chunk(speech_text):
                        if stop_event.is_set():
                            break
                        chunk_samples_list.append(arr)
                    gen_dt = perf_counter() - t_gen0

                    if stop_event.is_set() or not chunk_samples_list:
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
                    with state_lock:
                        synthesized_texts.append(speech_text)

                    segment = AudioSegment(
                        samples=combined,
                        chunk_index=chunk_index,
                        text_chunk=speech_text,
                        tts_gen_s=gen_dt,
                        audio_duration_s=audio_dur,
                    )
                    put_with_stop(audio_queue, segment)
            except BaseException as exc:
                if not stop_event.is_set():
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
                    with stream_lock:
                        active_stream[0] = stream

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
                            metrics.first_playback_submit_s = perf_counter() - pipeline_start
                            played_first = True
                            if on_speaking_started is not None:
                                try:
                                    on_speaking_started()
                                except Exception:
                                    pass

                        if on_playback_chunk is not None:
                            try:
                                on_playback_chunk(item.samples)
                            except Exception:
                                pass

                        with state_lock:
                            submitted_texts.append(item.text_chunk)

                        write_start = perf_counter()
                        underflowed = stream.write(item.samples)
                        if underflowed:
                            metrics.device_underflows += 1

                        # Conservatively record as heard ONLY if chunk completed before cancellation
                        # or if a meaningful portion played before interruption.
                        if not stop_event.is_set():
                            with state_lock:
                                heard_texts.append(item.text_chunk)
                        else:
                            elapsed_write = perf_counter() - write_start
                            if elapsed_write >= min(0.35, item.audio_duration_s * 0.4):
                                with state_lock:
                                    heard_texts.append(item.text_chunk)
                            break

                    if stop_event.is_set() and hasattr(stream, "abort"):
                        try:
                            stream.abort()
                        except Exception:
                            pass
                        if playback_abort_time[0] is None:
                            playback_abort_time[0] = perf_counter()
            except BaseException as exc:
                if not stop_event.is_set():
                    record_error(exc)
            finally:
                with stream_lock:
                    active_stream[0] = None

        t_llm = Thread(target=llm_worker, name="friday-llm", daemon=True)
        t_tts = Thread(target=tts_worker, name="friday-tts", daemon=True)
        t_play = Thread(target=playback_worker, name="friday-playback", daemon=True)

        t_llm.start()
        t_tts.start()
        t_play.start()

        try:
            while t_play.is_alive():
                t_play.join(timeout=0.05)
                if stop_event.is_set() and not t_play.is_alive():
                    break

            if stop_event.is_set():
                # Drain queues and allow finite bounded cleanup without blocking next listening turn.
                self._drain_queue(text_queue)
                self._drain_queue(audio_queue)
                for worker in (t_llm, t_tts):
                    worker.join(timeout=0.25)
            else:
                for worker in (t_llm, t_tts):
                    while worker.is_alive():
                        worker.join(timeout=0.05)
        except BaseException:
            token.cancel("exception_abort")
            self._drain_queue(text_queue)
            self._drain_queue(audio_queue)
            for worker in (t_play, t_llm, t_tts):
                worker.join(timeout=0.5)
            raise

        end_time = perf_counter()
        metrics.total_to_playback_done_s = end_time - pipeline_start
        if processing_done_time[0] is not None:
            metrics.total_processing_s = processing_done_time[0] - pipeline_start
        else:
            metrics.total_processing_s = metrics.total_to_playback_done_s

        with state_lock:
            generated_full = "".join(response_parts).strip()
            spoken_full = " ".join(heard_texts).strip()
            metrics.generated_text = generated_full
            metrics.spoken_text = spoken_full
            metrics.synthesized_chunks = len(synthesized_texts)
            metrics.submitted_chunks = len(submitted_texts)
            metrics.heard_chunks = len(heard_texts)

        user_cancelled = bool(token.requested_perf is not None and token.is_cancelled)
        if user_cancelled:
            metrics.interrupted = True
            metrics.interruption_reason = token.reason
            stop_ref = playback_abort_time[0] or end_time
            metrics.cancel_to_playback_stop_ms = round(
                max(0.0, (stop_ref - token.requested_perf) * 1000.0),
                2,
            )

        if errors:
            raise errors[0]

        return (metrics.spoken_text if metrics.interrupted else generated_full), metrics
