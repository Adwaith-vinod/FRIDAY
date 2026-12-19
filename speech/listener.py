from collections import deque
import math
from time import perf_counter
from typing import Optional

import numpy as np

from audio.stream import AudioStream
from speech.vad import VoiceActivityDetector


class SpeechListener:

    def __init__(
        self,
        detector: VoiceActivityDetector,
        silence_ms=800,
        pre_roll_ms=320,
        min_speech_ms=160,
        max_speech_seconds=20
    ):

        self.detector = detector

        self.frame_ms = (
            detector.FRAME_SIZE
            / detector.SAMPLE_RATE
        ) * 1000

        self.silence_limit = math.ceil(
            silence_ms / self.frame_ms
        )

        self.pre_roll_limit = math.ceil(
            pre_roll_ms / self.frame_ms
        )

        self.min_speech_frames = math.ceil(
            min_speech_ms / self.frame_ms
        )

        self.max_frames = math.ceil(
            max_speech_seconds * 1000 / self.frame_ms
        )
        self.last_endpoint_delay_s = 0.0

    def listen(
        self,
        engine: AudioStream,
        initial_pre_roll: Optional[list[np.ndarray]] = None,
    ) -> np.ndarray:

        if (
            engine.sample_rate != self.detector.SAMPLE_RATE
            or engine.block_size != self.detector.FRAME_SIZE
            or engine.channels != 1
        ):
            raise ValueError("Incompatible audio configuration.")

        self.detector.reset()

        pre_roll = deque(maxlen=self.pre_roll_limit)
        if initial_pre_roll:
            for block in initial_pre_roll[-self.pre_roll_limit:]:
                pre_roll.append(block)

        speech_frames = []

        speaking = False
        silent_frames = 0
        voiced_frames = 0
        silence_start_time = None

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

                self.detector.reset()

                pre_roll.clear()
                speech_frames.clear()

                speaking = False
                silent_frames = 0
                voiced_frames = 0
                silence_start_time = None

                continue

            audio = (
                chunk.samples.reshape(-1)
                .astype(np.float32) / 32768.0
            )

            detected = self.detector.is_speech(audio)

            if not speaking:

                pre_roll.append(audio)

                if detected:

                    speaking = True

                    speech_frames = list(pre_roll)

                    pre_roll.clear()

                    voiced_frames = 1
                    silent_frames = 0
                    silence_start_time = None

                continue

            speech_frames.append(audio)

            if detected:

                voiced_frames += 1
                silent_frames = 0
                silence_start_time = None

            else:

                if silence_start_time is None:
                    silence_start_time = perf_counter()
                silent_frames += 1

            if len(speech_frames) >= self.max_frames:

                print("Speech duration limit reached. Please repeat.")

                raise RuntimeError("Utterance exceeded duration limit.")

            if silent_frames >= self.silence_limit:

                if voiced_frames >= self.min_speech_frames:

                    self.last_endpoint_delay_s = (
                        perf_counter() - silence_start_time
                        if silence_start_time is not None
                        else (silent_frames * self.frame_ms / 1000.0)
                    )
                    return np.concatenate(speech_frames)

                self.detector.reset()

                speech_frames.clear()
                pre_roll.clear()

                speaking = False
                silent_frames = 0
                voiced_frames = 0
                silence_start_time = None