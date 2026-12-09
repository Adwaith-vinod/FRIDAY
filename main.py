from config.settings import (
    initialize_directories,
    configure_environment
)


def main():

    initialize_directories()
    configure_environment()

    from audio.stream import AudioStream
    from speech.vad import VoiceActivityDetector
    from speech.recognizer import SpeechRecognizer
    from speech.listener import SpeechListener

    print("Initializing FRIDAY...")

    detector = VoiceActivityDetector()

    print("Voice activity detector loaded.")

    recognizer = SpeechRecognizer()

    print("Speech recognition model loaded.")

    listener = SpeechListener(detector)

    engine = AudioStream(
        sample_rate=16000,
        channels=1,
        block_size=512,
        queue_size=160
    )

    print("At your service, boss.")

    try:

        while True:

            try:

                with engine:

                    print("\nListening...")

                    audio = listener.listen(engine)

            except RuntimeError as error:

                print(f"Listening error: {error}")
                continue

            print("Processing speech...")

            text = recognizer.transcribe(audio)

            if text:

                print(f"You: {text}")

    except KeyboardInterrupt:

        print("\nFRIDAY stopped.")


if __name__ == "__main__":

    main()