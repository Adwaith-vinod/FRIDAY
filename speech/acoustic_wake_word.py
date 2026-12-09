from pathlib import Path

import numpy as np

from openwakeword.model import Model

from audio.stream import AudioStream


class AcousticWakeWordDetector:

    SAMPLE_RATE = 16000
    FRAME_SIZE = 1280

    def __init__(self, model_path, threshold=0.5):

        model_path = Path(model_path)

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Wake-word model not found: {model_path}"
            )

        if not 0 < threshold <= 1:
            raise ValueError(
                "Threshold must be greater than 0 and at most 1."
            )

        self.threshold = threshold

        self.model = Model(
            wakeword_models=[str(model_path)],
            inference_framework="onnx"
        )

    def probability(self, audio: np.ndarray) -> float:

        audio = audio.reshape(-1)

        if audio.size != self.FRAME_SIZE:
            raise ValueError(
                "Expected exactly 1280 audio samples."
            )

        if audio.dtype != np.int16:
            raise ValueError(
                "Audio must use int16 format."
            )

        predictions = self.model.predict(audio)

        return float(max(predictions.values()))

    def detect(self, audio: np.ndarray) -> bool:

        return self.probability(audio) >= self.threshold

    def reset(self):

        self.model.reset()

    def wait_for_wake_word(self, engine: AudioStream) -> float:

        if (
            engine.sample_rate != self.SAMPLE_RATE
            or engine.block_size != self.FRAME_SIZE
            or engine.channels != 1
        ):
            raise ValueError(
                "Incompatible wake-word audio configuration."
            )

        self.reset()

        previous_sequence = None

        while True:

            chunk = engine.read()

            if chunk is None:
                continue

            missing_audio = (
                previous_sequence is not None
                and chunk.sequence != previous_sequence + 1
            )

            previous_sequence = chunk.sequence

            if missing_audio or chunk.input_overflow:

                self.reset()
                continue

            score = self.probability(chunk.samples)

            if score >= 0.05:

                print(f"Wake-word score: {score:.4f}")

            if score >= self.threshold:

                return score