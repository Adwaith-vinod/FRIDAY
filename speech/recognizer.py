import numpy as np

from faster_whisper import WhisperModel

from config.settings import MODELS_DIR


class SpeechRecognizer:

    HOTWORDS = (
        "FRIDAY, Chrome, Google Chrome, Brave,"
        "Notepad, Calculator, File Explorer, "
        "Task Manager, Microsoft Edge, "
        "Brave Browser, Spotify, WhatsApp, "
        "Discord, Visual Studio Code, VS Code, "
        "Antigravity, GitHub, Git, Python, "
        "Ollama, Qwen, ChatGPT, Gemini, "
        "PowerShell, Terminal, YouTube"
    )

    def __init__(
        self,
        model_size: str = "small.en",
        device: str = "cpu",
        compute_type: str = "int8",
    ):

        print(
            f"[WHISPER] Loading {model_size} model..."
        )

        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=4,
            download_root=str(
                MODELS_DIR / "whisper"
            ),
        )

        print("[WHISPER] Model loaded successfully.")

    def transcribe(
        self,
        audio: np.ndarray,
    ) -> str:

        if audio.size == 0:
            return ""

        segments, _ = self.model.transcribe(
            audio,
            language="en",
            task="transcribe",
            beam_size=5,
            temperature=0.0,
            vad_filter=False,
            condition_on_previous_text=False,
            hotwords=self.HOTWORDS,
        )

        texts = []

        for segment in segments:

            text = segment.text.strip()

            if text:

                texts.append(text)

        return " ".join(texts).strip()