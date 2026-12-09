import sounddevice as sd
import numpy as np

from queue import Queue, Full, Empty


SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SIZE = 1600
QUEUE_MAX_SIZE = 50


audio_queue = Queue(maxsize=QUEUE_MAX_SIZE)


def audio_callback(indata, frames, time_info, status):

    try:

        audio_queue.put_nowait(
            (indata.copy(), str(status))
        )

    except Full:

        pass


def calculate_rms(audio):

    audio = audio.astype(np.float32)

    rms = np.sqrt(np.mean(audio ** 2))

    return float(rms)


def process_audio():

    try:

        audio, status = audio_queue.get(timeout=1)

    except Empty:

        return

    if status:
        print("Audio status:", status)

    rms = calculate_rms(audio)

    print(
        f"Frames: {len(audio)} | "
        f"RMS: {rms:.2f} | "
        f"Queue: {audio_queue.qsize()}"
    )


def start_stream():

    print("FRIDAY is listening...")
    print("Press Ctrl+C to stop.")

    try:

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            blocksize=BLOCK_SIZE,
            dtype="int16",
            callback=audio_callback
        ):

            while True:

                process_audio()

    except KeyboardInterrupt:

        print("\nAudio stream stopped.")


if __name__ == "__main__":

    start_stream()