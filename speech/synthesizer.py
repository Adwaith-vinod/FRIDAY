import sounddevice as sd

from kokoro import KPipeline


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

    def speak(self, text: str):

        text = text.strip()

        if not text:
            return

        generator = self.pipeline(
            text,
            voice=self.voice,
            speed=self.speed
        )

        try:

            for _, _, audio in generator:

                if audio is None:
                    continue

                sd.play(
                    audio.detach().cpu().numpy(),
                    samplerate=self.SAMPLE_RATE
                )

                sd.wait()

        finally:

            sd.stop()