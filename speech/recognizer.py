import re
import numpy as np

from faster_whisper import WhisperModel

from config.settings import MODELS_DIR


class SpeechRecognizer:

    HOTWORDS = (
        "FRIDAY, Chrome, Google Chrome, Brave, Notepad, Calculator, "
        "File Explorer, Task Manager, Microsoft Edge, Spotify, WhatsApp, "
        "Discord, Visual Studio Code, VS Code, Antigravity, GitHub, Python, "
        "Ollama, Qwen, Downloads, Documents, Desktop, Projects, Resume, PDF, "
        "Open the folder, Project, Create a folder, Inside that folder, "
        "Mute, D drive, C drive"
    )

    # Detects pathological Whisper decoding loops such as "FRIDAY mute, FRIDAY mute, ..." (>= 4 repeats).
    _REPEATED_PHRASE_RE = re.compile(
        r"\b(?P<phrase>[a-z0-9']+(?:\s+[a-z0-9']+){0,3})(?:[\s,;.]+\b(?P=phrase)\b){3,}",
        re.IGNORECASE,
    )

    def __init__(
        self,
        model_size: str = "small.en",
        device: str = "cpu",
        compute_type: str = "int8",
        enable_fast_keyword_model: bool = True,
    ):
        print(f"[WHISPER] Loading {model_size} model...")

        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=4,
            download_root=str(MODELS_DIR / "whisper"),
        )
        print("[WHISPER] Model loaded successfully.")

        self.keyword_model = None
        if enable_fast_keyword_model and model_size != "base.en":
            try:
                self.keyword_model = WhisperModel(
                    "base.en",
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=2,
                    download_root=str(MODELS_DIR / "whisper"),
                    local_files_only=True,
                )
            except Exception:
                self.keyword_model = None

    @classmethod
    def collapse_pathological_repetitions(cls, text: str) -> str:
        """Collapse pathological >=4x Whisper loop hallucinations while keeping normal speech intact."""
        if not text or not text.strip():
            return ""
        collapsed = cls._REPEATED_PHRASE_RE.sub(lambda m: m.group("phrase"), text)
        return re.sub(r"\s+", " ", collapsed).strip(" ,;")

    @staticmethod
    def _clean_audio(audio: np.ndarray) -> np.ndarray:
        if audio.size == 0:
            return audio
        clean = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(clean, -1.0, 1.0).astype(np.float32, copy=False)

    def transcribe(
        self,
        audio: np.ndarray,
    ) -> str:
        if audio.size == 0:
            return ""

        clean_audio = self._clean_audio(audio)
        segments, _ = self.model.transcribe(
            clean_audio,
            language="en",
            task="transcribe",
            beam_size=5,
            temperature=0.0,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            compression_ratio_threshold=2.2,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
            vad_filter=False,
            condition_on_previous_text=False,
            hotwords=self.HOTWORDS,
        )

        texts = []
        for segment in segments:
            no_speech = getattr(segment, "no_speech_prob", 0.0) or 0.0
            avg_lp = getattr(segment, "avg_logprob", 0.0) or 0.0
            if no_speech > 0.78 and avg_lp < -1.1:
                continue
            text = (segment.text or "").strip()
            if text:
                texts.append(text)

        return self.collapse_pathological_repetitions(" ".join(texts).strip())

    def transcribe_keyword(
        self,
        audio: np.ndarray,
    ) -> str:
        """Fast single-beam short-clip decoding for voice-interruption keyword checks."""
        if audio.size == 0:
            return ""

        clean_audio = self._clean_audio(audio)
        # Gentle peak normalization ONLY when genuine speech signal exists (> 0.015 peak),
        # helping quiet/AGC laptop mics without amplifying near-silent background hiss.
        peak = float(np.max(np.abs(clean_audio)))
        if 0.015 < peak < 0.25:
            gain = min(5.0, 0.35 / peak)
            clean_audio = np.clip(clean_audio * gain, -1.0, 1.0).astype(np.float32, copy=False)

        active_model = self.keyword_model if self.keyword_model is not None else self.model
        segments, _ = active_model.transcribe(
            clean_audio,
            language="en",
            task="transcribe",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            repetition_penalty=1.2,
            no_repeat_ngram_size=2,
            no_speech_threshold=0.72,
            log_prob_threshold=-1.35,
            without_timestamps=True,
            max_new_tokens=10,
            vad_filter=False,
            condition_on_previous_text=False,
            hotwords="Mute, FRIDAY mute",
        )

        texts = []
        for seg in segments:
            no_speech = getattr(seg, "no_speech_prob", 0.0) or 0.0
            avg_lp = getattr(seg, "avg_logprob", 0.0) or 0.0
            if no_speech > 0.78 and avg_lp < -1.35:
                continue
            t = (seg.text or "").strip()
            if t:
                texts.append(t)

        return self.collapse_pathological_repetitions(" ".join(texts).strip())
