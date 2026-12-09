from config.settings import (
    initialize_directories,
    configure_environment,
    MODELS_DIR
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
    from speech.acoustic_wake_word import AcousticWakeWordDetector

    from core.personality import Personality
    from core.session import ConversationSession

    print("Initializing FRIDAY...")

    detector = VoiceActivityDetector()

    recognizer = SpeechRecognizer()

    speaker = SpeechSynthesizer()

    listener = SpeechListener(detector)

    personality = Personality()

    session = ConversationSession()

    text_wake_detector = WakeWordDetector()

    acoustic_detector = AcousticWakeWordDetector(
        model_path=MODELS_DIR / "wakeword" / "friday.onnx",
        threshold=0.35
    )

    wake_engine = AudioStream(
        sample_rate=16000,
        channels=1,
        block_size=1280,
        queue_size=64
    )

    speech_engine = AudioStream(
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

            if not session.is_active:

                print("\n[STANDBY] Waiting for wake word...")

                with wake_engine:

                    score = acoustic_detector.wait_for_wake_word(
                        wake_engine
                    )

                print(f"Wake word detected. Score: {score:.4f}")

                session.activate()

                speak(personality.greeting())

                continue

            print("\n[ACTIVE] Listening...")

            try:

                with speech_engine:

                    audio = listener.listen(speech_engine)

            except RuntimeError as error:

                print(f"Listening error: {error}")

                continue

            print("Processing speech...")

            text = recognizer.transcribe(audio)

            if not text:
                continue

            command = text_wake_detector.extract_command(text)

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