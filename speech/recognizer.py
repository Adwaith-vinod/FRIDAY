import numpy as np

from faster_whisper import WhisperModel

from config.settings import MODELS_DIR


class SpeechRecognizer:

    def __init__(
        self,
        model_size="base.en",
        device="cpu",
        compute_type="int8"
    ):

        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=4,
            download_root=str(MODELS_DIR / "whisper")
        )

    def transcribe(self, audio: np.ndarray) -> str:

        if audio.size == 0:
            return ""

        segments, info = self.model.transcribe(
            audio,
            language="en",
            task="transcribe",
            beam_size=3,
            vad_filter=False,
            condition_on_previous_text=False
        )

        text = " ".join(
            segment.text.strip()
            for segment in segments
        )

        return text.strip()