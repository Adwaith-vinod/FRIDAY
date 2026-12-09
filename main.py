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
    from speech.wake_word import WakeWordDetector

    from core.personality import Personality
    from core.session import ConversationSession

    print("Initializing FRIDAY...")

    detector = VoiceActivityDetector()
    recognizer = SpeechRecognizer()
    speaker = SpeechSynthesizer()
    listener = SpeechListener(detector)

    personality = Personality()
    wake_detector = WakeWordDetector()
    session = ConversationSession()

    engine = AudioStream(
        sample_rate=16000,
        channels=1,
        block_size=512,
        queue_size=160
    )

    def speak(text):

        print(f"FRIDAY: {text}")
        speaker.speak(text)

    print("FRIDAY initialized successfully.")

    try:

        while True:

            print(f"\n[{session.state.value.upper()}]")

            try:

                with engine:

                    audio = listener.listen(engine)

            except RuntimeError as error:

                print(f"Listening error: {error}")
                continue

            text = recognizer.transcribe(audio)

            if not text:

                continue

            if not session.is_active:

                if not wake_detector.detect(text):

                    continue

                session.activate()

                command = wake_detector.extract_command(text)

                speak(personality.greeting())

                if not command:

                    continue

                if command.lower() in {
                    "you there",
                    "are you there"
                }:

                    continue

            else:

                command = wake_detector.extract_command(text)

            if not command:

                continue

            print(f"You: {command}")

            if session.should_deactivate(command):

                session.deactivate()

                speak("Standing by, boss.")

                continue

            response = personality.respond(command)

            speak(response)

    except KeyboardInterrupt:

        print("\nFRIDAY stopped.")


if __name__ == "__main__":

    main()