import numpy as np
import torch

from silero_vad import load_silero_vad


class VoiceActivityDetector:

    SAMPLE_RATE = 16000
    FRAME_SIZE = 512

    def __init__(self, threshold=0.5):

        if not 0 <= threshold <= 1:
            raise ValueError(
                "Threshold must be between 0 and 1."
            )

        self.threshold = threshold

        self.model = load_silero_vad(onnx=True)

    def probability(self, audio: np.ndarray) -> float:

        if audio.shape != (self.FRAME_SIZE,):
            raise ValueError(
                "VAD requires exactly 512 mono samples."
            )

        tensor = torch.from_numpy(audio)

        with torch.inference_mode():

            probability = self.model(
                tensor,
                self.SAMPLE_RATE
            ).item()

        return float(probability)

    def is_speech(self, audio: np.ndarray) -> bool:

        return self.probability(audio) >= self.threshold

    def reset(self):

        self.model.reset_states()