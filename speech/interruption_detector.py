from collections import deque
from dataclasses import dataclass
from pathlib import Path
import re
from threading import Event, RLock
from time import monotonic, perf_counter
from typing import Callable, Optional

import numpy as np
from scipy.signal import correlate, resample_poly

from audio.audio_coordinator import FullDuplexAudioCoordinator
from core.cancellation import CancellationToken

try:
    from config.settings import MUTE_DIAGNOSTICS_ENABLED
except ImportError:
    MUTE_DIAGNOSTICS_ENABLED = False


@dataclass(frozen=True)
class EchoAnalysisResult:
    cleaned_frame: np.ndarray
    echo_dominated: bool
    correlation: float
    residual_rms: float


@dataclass(frozen=True)
class InterruptionResult:
    detected: bool
    keyword: str = ""
    follow_up_text: str = ""
    detection_ms: float = 0.0
    echo_correlation: float = 0.0
    method: str = ""


class PlaybackEchoMonitor:
    """
    Lightweight playback-aware acoustic echo estimator & suppressor.

    Uses the active 24 kHz TTS playback buffer (resampled to 16 kHz) as a reference
    to suppress FRIDAY's own speaker output (even when FRIDAY speaks the word 'mute')
    while allowing uncorrelated near-end voice or double-talk through for keyword checks.
    """

    def __init__(
        self,
        playback_sample_rate: int = 24000,
        mic_sample_rate: int = 16000,
        reference_window_seconds: float = 2.0,
        echo_corr_threshold: float = 0.62,
        double_talk_residual_ratio: float = 0.48,
    ):
        self.playback_sample_rate = playback_sample_rate
        self.mic_sample_rate = mic_sample_rate
        self.max_ref_samples = int(reference_window_seconds * mic_sample_rate)
        self.echo_corr_threshold = echo_corr_threshold
        self.double_talk_residual_ratio = double_talk_residual_ratio

        self._lock = RLock()
        self._ref_chunks: deque[tuple[float, np.ndarray]] = deque()
        self._ref_sample_count: int = 0
        self._last_playback_ts: float = 0.0
        self._last_playback_end_ts: float = 0.0

    def clear(self) -> None:
        with self._lock:
            self._ref_chunks.clear()
            self._ref_sample_count = 0
            self._last_playback_ts = 0.0
            self._last_playback_end_ts = 0.0

    def is_playback_active(self, tail_grace_s: float = 0.08) -> bool:
        with self._lock:
            if not self._ref_chunks:
                return False
            return monotonic() <= (self._last_playback_end_ts + tail_grace_s)

    def record_playback(self, samples_24k: np.ndarray) -> None:
        """Append freshly submitted TTS playback audio (24 kHz) resampled to 16 kHz."""
        if samples_24k is None or samples_24k.size == 0:
            return
        mono = np.asarray(samples_24k, dtype=np.float32).reshape(-1)
        if self.playback_sample_rate == self.mic_sample_rate:
            resamp = mono
        elif self.playback_sample_rate == 24000 and self.mic_sample_rate == 16000:
            resamp = resample_poly(mono, 2, 3).astype(np.float32, copy=False)
        else:
            step = max(1, int(round(self.playback_sample_rate / self.mic_sample_rate)))
            resamp = mono[::step]

        if resamp.size == 0:
            return

        now = monotonic()
        chunk_dur = float(resamp.size) / float(self.mic_sample_rate)
        with self._lock:
            start_ts = max(now, self._last_playback_end_ts) if (self._last_playback_end_ts > now) else now
            self._ref_chunks.append((start_ts, resamp))
            self._ref_sample_count += int(resamp.size)
            self._last_playback_ts = now
            self._last_playback_end_ts = start_ts + chunk_dur
            max_keep = max(self.max_ref_samples, self.mic_sample_rate * 4)
            while self._ref_sample_count > max_keep and len(self._ref_chunks) > 1:
                _, dropped = self._ref_chunks.popleft()
                self._ref_sample_count -= int(dropped.size)

    def _get_recent_reference(self, max_samples: int = 8000) -> Optional[np.ndarray]:
        now = monotonic()
        with self._lock:
            if not self._ref_chunks or now > (self._last_playback_end_ts + 0.65):
                return None
            items = list(self._ref_chunks)

        total_len = sum(int(arr.size) for _, arr in items)
        if total_len <= max_samples:
            return np.concatenate([arr for _, arr in items])

        joined = np.concatenate([arr for _, arr in items])
        first_start = items[0][0]
        elapsed_samples = int(max(0.0, (now - first_start) * float(self.mic_sample_rate)))
        if elapsed_samples <= 0 or joined.size <= max_samples:
            return joined[-max_samples:] if joined.size > max_samples else joined
        lo = max(0, min(joined.size - max_samples, elapsed_samples - int(max_samples * 0.72)))
        hi = min(joined.size, lo + max_samples)
        if (hi - lo) < min(max_samples, joined.size):
            lo = max(0, joined.size - max_samples)
            hi = joined.size
        return joined[lo:hi]

    def analyze_mic_frame(self, mic_f32: np.ndarray) -> EchoAnalysisResult:
        """Compare incoming 16 kHz mic frame against recent speaker playback reference."""
        frame = np.asarray(mic_f32, dtype=np.float32).reshape(-1)
        mic_rms = float(np.sqrt(np.mean(frame ** 2))) if frame.size else 0.0
        if mic_rms < 1e-5:
            return EchoAnalysisResult(frame, False, 0.0, mic_rms)

        ref = self._get_recent_reference(max_samples=max(frame.size * 30, 15360))
        if ref is None or ref.size < frame.size:
            return EchoAnalysisResult(frame, False, 0.0, mic_rms)

        ref_rms = float(np.sqrt(np.mean(ref ** 2)))
        if ref_rms < 0.004:
            return EchoAnalysisResult(frame, False, 0.0, mic_rms)

        # Cross-correlate valid shifts so room/buffer latency offsets (up to ~400 ms) align.
        corr_vec = correlate(ref, frame, mode="valid", method="auto")
        if corr_vec.size == 0:
            return EchoAnalysisResult(frame, False, 0.0, mic_rms)

        frame_norm = float(np.linalg.norm(frame)) + 1e-8
        ref_sq = np.square(ref, dtype=np.float64)
        win_len = frame.size
        cumsum = np.empty(ref.size + 1, dtype=np.float64)
        cumsum[0] = 0.0
        np.cumsum(ref_sq, out=cumsum[1:])
        win_energies = cumsum[win_len:] - cumsum[:-win_len]
        win_norms = np.sqrt(np.maximum(win_energies, 1e-12))

        norm_corrs = corr_vec / (win_norms * frame_norm)
        best_idx = int(np.argmax(np.abs(norm_corrs)))
        best_corr = float(abs(norm_corrs[best_idx]))

        aligned = ref[best_idx : best_idx + win_len]
        denom = float(np.dot(aligned, aligned))
        alpha = float(np.dot(frame, aligned) / denom) if denom > 1e-9 else 0.0
        alpha = max(-2.5, min(2.5, alpha))
        residual = (frame - alpha * aligned).astype(np.float32, copy=False)
        res_rms = float(np.sqrt(np.mean(residual ** 2)))
        ratio = res_rms / max(mic_rms, 1e-6)

        echo_dominated = (
            best_corr >= self.echo_corr_threshold
            and ratio <= self.double_talk_residual_ratio
            and res_rms < 0.032
        )
        cleaned = residual if best_corr >= 0.60 else frame
        return EchoAnalysisResult(
            cleaned_frame=cleaned,
            echo_dominated=echo_dominated,
            correlation=best_corr,
            residual_rms=res_rms,
        )


class InterruptionDetector:
    """
    Lightweight interruption spotter for 'Mute' (and 'FRIDAY, mute').

    Supports an optional verified custom OpenWakeWord '.onnx' keyword model if provided
    on disk; otherwise uses playback-echo-gated Silero VAD short-segment detection +
    constrained exact keyword matching (never running full conversational STT while silent
    or during pure speaker echo).
    """

    _MUTE_EXACT_RE = re.compile(
        r"^(?:(?:hey\s+)?friday[\s,;]+)?mute$",
        re.IGNORECASE,
    )
    _MUTE_REPEATED_RE = re.compile(
        r"^(?:(?:(?:hey\s+)?friday[\s,;]+)?mute[\s,;.!?]+)+(?:(?:hey\s+)?friday[\s,;]+)?mute$",
        re.IGNORECASE,
    )
    _MUTE_FOLLOWUP_RE = re.compile(
        r"^(?:(?:(?:hey\s+)?friday[\s,;]+)?mute[\s,;.!?]+)*(?:(?:hey\s+)?friday[\s,;]+)?mute[,;.!?]+\s*(?P<followup>.+)$",
        re.IGNORECASE,
    )

    def __init__(
        self,
        vad=None,
        keyword_transcriber: Optional[Callable[[np.ndarray], str]] = None,
        echo_monitor: Optional[PlaybackEchoMonitor] = None,
        mute_model_path: Optional[str | Path] = None,
        oww_threshold: float = 0.5,
        min_speech_frames: int = 4,      # ~128 ms @ 512 samples / 16 kHz
        silence_tail_frames: int = 3,    # ~96 ms trailing pause after Mute
        max_segment_frames: int = 28,    # ~896 ms max clip window (handles 'FRIDAY, mute' cleanly)
        min_segment_rms: float = 0.004,
        diagnostics: Optional[bool] = None,
    ):
        self.vad = vad
        self.keyword_transcriber = keyword_transcriber
        self.echo_monitor = echo_monitor or PlaybackEchoMonitor()
        self.oww_threshold = oww_threshold
        self.min_speech_frames = min_speech_frames
        self.silence_tail_frames = silence_tail_frames
        self.max_segment_frames = max_segment_frames
        self.min_segment_rms = min_segment_rms
        self.diagnostics = MUTE_DIAGNOSTICS_ENABLED if diagnostics is None else bool(diagnostics)

        self._oww_model = None
        self._oww_buf = np.empty(0, dtype=np.int16)
        if mute_model_path:
            p = Path(mute_model_path)
            if p.is_file():
                from openwakeword.model import Model

                self._oww_model = Model(
                    wakeword_models=[str(p)],
                    inference_framework="onnx",
                )

        self._speaking = False
        self._voiced_frames = 0
        self._silent_frames = 0
        self._frames: list[np.ndarray] = []
        self._segment_corrs: list[float] = []
        self._pre_roll: deque[np.ndarray] = deque(maxlen=4)
        self._stt_cooldown_frames = 0
        self._diag_frames = 0
        self._diag_echo_suppressed = 0
        self._diag_vad_hits = 0
        self._diag_stt_checks = 0
        self._diag_last_log_ts = 0.0

    def reset(self) -> None:
        self._speaking = False
        self._voiced_frames = 0
        self._silent_frames = 0
        self._frames.clear()
        self._segment_corrs.clear()
        self._pre_roll.clear()
        self._stt_cooldown_frames = 0
        self._oww_buf = np.empty(0, dtype=np.int16)
        self._diag_frames = 0
        self._diag_echo_suppressed = 0
        self._diag_vad_hits = 0
        self._diag_stt_checks = 0
        self._diag_last_log_ts = 0.0
        if self._oww_model is not None:
            self._oww_model.reset()
        if self.vad is not None and hasattr(self.vad, "reset"):
            self.vad.reset()

    def _diag(self, message: str) -> None:
        if self.diagnostics:
            print(f"[MUTE-DIAG] {message}")

    @classmethod
    def parse_mute_command(cls, transcript: str) -> Optional[tuple[str, str]]:
        """Accept ONLY explicit 'Mute', 'FRIDAY mute', repeated Mute phrases, or 'Mute, <follow-up>'."""
        if not transcript or not transcript.strip():
            return None
        cleaned = transcript.strip().replace("\u2019", "'")
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,?!\"'")
        if cls._MUTE_EXACT_RE.fullmatch(cleaned) or cls._MUTE_REPEATED_RE.fullmatch(cleaned):
            return ("mute", "")
        m_follow = cls._MUTE_FOLLOWUP_RE.fullmatch(cleaned)
        if m_follow:
            followup = (m_follow.group("followup") or "").strip(" ,;.")
            if followup and not cls._MUTE_EXACT_RE.fullmatch(followup):
                return ("mute", followup)
            return ("mute", "")
        return None

    def _verify_segment(self, audio_f32: np.ndarray, echo_corr: float) -> InterruptionResult:
        if self.keyword_transcriber is None or audio_f32.size == 0:
            return InterruptionResult(detected=False, echo_correlation=echo_corr)

        self._diag_stt_checks += 1
        seg_rms = float(np.sqrt(np.mean(audio_f32 ** 2)))
        dur_ms = (audio_f32.size / 16000.0) * 1000.0
        t0 = perf_counter()
        transcript = self.keyword_transcriber(audio_f32)
        det_ms = (perf_counter() - t0) * 1000.0
        parsed = self.parse_mute_command(transcript)
        if parsed is None:
            if self.echo_monitor.is_playback_active():
                self._stt_cooldown_frames = 10
            self._diag(
                f"STT reject | dur={dur_ms:.0f}ms | rms={seg_rms:.4f} | corr={echo_corr:.2f} | "
                f"stt={det_ms:.0f}ms | text={transcript!r}"
            )
            return InterruptionResult(
                detected=False,
                detection_ms=round(det_ms, 2),
                echo_correlation=echo_corr,
                method="echo_gated_vad_stt",
            )
        kw, followup = parsed
        self._diag(
            f"STT ACCEPT '{kw}' | dur={dur_ms:.0f}ms | rms={seg_rms:.4f} | corr={echo_corr:.2f} | "
            f"stt={det_ms:.0f}ms | followup={followup!r}"
        )
        return InterruptionResult(
            detected=True,
            keyword=kw,
            follow_up_text=followup,
            detection_ms=round(det_ms, 2),
            echo_correlation=echo_corr,
            method="echo_gated_vad_stt",
        )

    def process_frame(self, samples_int16: np.ndarray) -> InterruptionResult:
        """Process one 512-sample int16 mic frame and detect a valid 'Mute' interruption."""
        arr = np.asarray(samples_int16).reshape(-1)
        if arr.size == 0:
            return InterruptionResult(detected=False)

        f32 = (arr.astype(np.float32) / 32768.0) if arr.dtype == np.int16 else arr.astype(np.float32)
        frame_rms = float(np.sqrt(np.mean(f32 ** 2)))
        echo_res = self.echo_monitor.analyze_mic_frame(f32)
        self._diag_frames += 1

        now = monotonic()
        if self.diagnostics and (now - self._diag_last_log_ts) >= 1.0:
            self._diag_last_log_ts = now
            self._diag(
                f"frames={self._diag_frames} | rms={frame_rms:.4f} | corr={echo_res.correlation:.2f} | "
                f"echo_dom={echo_res.echo_dominated} | vad_hits={self._diag_vad_hits} | suppressed={self._diag_echo_suppressed}"
            )

        # If pure echo from FRIDAY's speaker playback, do not open a detection segment.
        if echo_res.echo_dominated:
            self._diag_echo_suppressed += 1
            self._pre_roll.append(echo_res.cleaned_frame)
            if self._speaking:
                self._silent_frames += 1
                if self._silent_frames >= self.silence_tail_frames:
                    return self._flush_if_ready(echo_res.correlation)
            return InterruptionResult(
                detected=False,
                echo_correlation=echo_res.correlation,
            )

        # Optional custom OpenWakeWord model path (when mute.onnx exists).
        if self._oww_model is not None:
            pcm = np.clip(echo_res.cleaned_frame * 32768.0, -32768, 32767).astype(np.int16)
            self._oww_buf = np.concatenate((self._oww_buf, pcm))
            while self._oww_buf.size >= 1280:
                block = self._oww_buf[:1280]
                self._oww_buf = self._oww_buf[1280:]
                t0 = perf_counter()
                preds = self._oww_model.predict(block)
                det_ms = (perf_counter() - t0) * 1000.0
                score = float(max(preds.values())) if preds else 0.0
                if score >= self.oww_threshold:
                    self.reset()
                    return InterruptionResult(
                        detected=True,
                        keyword="mute",
                        detection_ms=round(det_ms, 2),
                        echo_correlation=echo_res.correlation,
                        method="openwakeword_custom",
                    )
            return InterruptionResult(detected=False, echo_correlation=echo_res.correlation)

        if self.vad is None:
            return InterruptionResult(detected=False, echo_correlation=echo_res.correlation)

        if echo_res.cleaned_frame.shape != (512,):
            return InterruptionResult(detected=False, echo_correlation=echo_res.correlation)

        if self._stt_cooldown_frames > 0:
            self._stt_cooldown_frames -= 1
            if not self.echo_monitor.is_playback_active():
                self._stt_cooldown_frames = 0
            else:
                return InterruptionResult(detected=False, echo_correlation=echo_res.correlation)

        voiced = bool(self.vad.is_speech(echo_res.cleaned_frame))
        if voiced:
            self._diag_vad_hits += 1
        if not self._speaking:
            self._pre_roll.append(echo_res.cleaned_frame)
            if voiced:
                self._speaking = True
                self._frames = list(self._pre_roll)
                self._segment_corrs = [echo_res.correlation]
                self._pre_roll.clear()
                self._voiced_frames = 1
                self._silent_frames = 0
            return InterruptionResult(detected=False, echo_correlation=echo_res.correlation)

        self._frames.append(echo_res.cleaned_frame)
        if voiced:
            self._voiced_frames += 1
            self._segment_corrs.append(echo_res.correlation)
            self._silent_frames = 0
        else:
            self._silent_frames += 1

        if (
            self._silent_frames >= self.silence_tail_frames
            or len(self._frames) >= self.max_segment_frames
        ):
            return self._flush_if_ready(echo_res.correlation)

        return InterruptionResult(detected=False, echo_correlation=echo_res.correlation)

    def _flush_if_ready(self, echo_corr: float) -> InterruptionResult:
        frames = list(self._frames)
        corrs = list(self._segment_corrs)
        voiced = self._voiced_frames
        self._speaking = False
        self._voiced_frames = 0
        self._silent_frames = 0
        self._frames.clear()
        self._segment_corrs.clear()
        self._pre_roll.clear()
        # Reset VAD hidden state between segments so prior synthesized speech doesn't trigger back-to-back segments.
        if self.vad is not None and hasattr(self.vad, "reset"):
            self.vad.reset()

        if voiced < self.min_speech_frames or not frames:
            if frames:
                self._diag(f"Rejected short VAD burst | voiced={voiced} < {self.min_speech_frames}")
            return InterruptionResult(detected=False, echo_correlation=echo_corr)

        segment = np.concatenate(frames)
        seg_rms = float(np.sqrt(np.mean(segment ** 2))) if segment.size else 0.0
        mean_corr = float(sum(corrs) / len(corrs)) if corrs else echo_corr
        if self.echo_monitor.is_playback_active() and mean_corr >= 0.45 and seg_rms < 0.030:
            self._diag(f"Rejected echo-correlated segment | corr={mean_corr:.2f} | rms={seg_rms:.4f}")
            return InterruptionResult(detected=False, echo_correlation=mean_corr)
        if seg_rms < self.min_segment_rms:
            self._diag(f"Rejected low RMS | rms={seg_rms:.4f} < {self.min_segment_rms:.4f}")
            return InterruptionResult(detected=False, echo_correlation=mean_corr)
        return self._verify_segment(segment, echo_corr=mean_corr)

    def monitor_coordinator(
        self,
        coordinator: FullDuplexAudioCoordinator,
        cancel_token: CancellationToken,
        stop_monitoring: Event,
        on_detected: Optional[Callable[[InterruptionResult], None]] = None,
    ) -> Optional[InterruptionResult]:
        """Read mic blocks during response playback until stopped or 'Mute' is detected."""
        self.reset()
        self._diag("Monitor started")
        try:
            while not stop_monitoring.is_set() and not cancel_token.is_cancelled:
                chunk = coordinator.read_block(timeout=0.04)
                if chunk is None:
                    continue
                res = self.process_frame(chunk.samples)
                if not res.detected:
                    # Preserve non-echo trailing frames for seamless SPEAKING -> LISTENING handover.
                    arr = np.asarray(chunk.samples).reshape(-1)
                    f32 = (arr.astype(np.float32) / 32768.0) if arr.dtype == np.int16 else arr.astype(np.float32)
                    if not self.echo_monitor.is_playback_active():
                        coordinator.append_pre_roll(f32)
                if res.detected:
                    if res.follow_up_text:
                        coordinator.set_pending_followup_text(res.follow_up_text)
                    if on_detected is not None:
                        on_detected(res)
                    cancel_token.cancel(reason="mute_interruption")
                    self._diag("Cancellation token triggered")
                    return res
            return None
        finally:
            self._diag(
                f"Monitor stopped | frames={self._diag_frames} | vad_hits={self._diag_vad_hits} | "
                f"stt_checks={self._diag_stt_checks} | suppressed={self._diag_echo_suppressed}"
            )
