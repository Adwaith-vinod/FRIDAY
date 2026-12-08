import wave

from pathlib import Path

import sounddevice as sd

import numpy as np

def list_microphones():

    devices = sd.query_devices()

    for index, device in enumerate(devices):

        if device["max_input_channels"] > 0:

            print(f"Device ID: {index}")
            print(f"Name: {device['name']}")
            print(f"Input channels: {device['max_input_channels']}")
            print(f"Default sample rate: {device['default_samplerate']}")
            print("-" * 50)

def get_default_microphone():

    device = sd.query_devices(kind="input")

    return device


def record_audio(duration=5, sample_rate=16000):

    print("Listening...")

    audio = sd.rec(
        frames=int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="int16"
    )

    sd.wait()

    print("Recording completed.")

    return audio

def play_audio(audio, sample_rate=16000):

    print("Playing audio...")

    sd.play(audio, samplerate=sample_rate)

    sd.wait()

    print("Playback completed.")


def save_audio(audio, file_path, sample_rate=16000):

    file_path = Path(file_path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with wave.open(str(file_path), "wb") as wav_file:

        wav_file.setnchannels(1)

        wav_file.setsampwidth(2)

        wav_file.setframerate(sample_rate)

        wav_file.writeframes(audio.tobytes())

    print(f"Audio saved to: {file_path}")


if __name__ == "__main__":

    sample_rate = 16000

    audio = record_audio(
        duration=5,
        sample_rate=sample_rate
    )

    print("Audio shape:", audio.shape)
    print("Data type:", audio.dtype)
    print("Total samples:", audio.size)

    print("First 10 samples:")
    print(audio[:10])

    save_audio(
        audio,
        "recordings/test.wav",
        sample_rate
    )

    play_audio(audio, sample_rate)