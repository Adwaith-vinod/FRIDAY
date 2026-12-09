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
    from speech.synthesizer import SpeechSynthesizer
    from core.personality import Personality

    print("Initializing FRIDAY...")

    detector = VoiceActivityDetector()

    print("Voice activity detector loaded.")

    recognizer = SpeechRecognizer()

    print("Speech recognition model loaded.")

    speaker = SpeechSynthesizer()

    print("Speech synthesis model loaded.")

    listener = SpeechListener(detector)

    personality = Personality()

    engine = AudioStream(
        sample_rate=16000,
        channels=1,
        block_size=512,
        queue_size=160
    )

    try:

        greeting = personality.greeting()

        print(f"FRIDAY: {greeting}")

        speaker.speak(greeting)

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

            if not text:
                continue

            print(f"You: {text}")

            response = personality.respond(text)

            print(f"FRIDAY: {response}")

            speaker.speak(response)

    except KeyboardInterrupt:

        print("\nFRIDAY stopped.")


if __name__ == "__main__":

    main()