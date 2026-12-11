from config.settings import (
    initialize_directories,
    configure_environment,
    MODELS_DIR,
)


def main():

    initialize_directories()

    configure_environment()

    import torch

    torch.set_num_threads(6)

    torch.set_num_interop_threads(1)

    from audio.stream import AudioStream

    from intelligence.llm import LocalLLM

    from intelligence.conversation import (
        ConversationMemory
    )

    from speech.vad import VoiceActivityDetector

    from speech.recognizer import SpeechRecognizer

    from speech.listener import SpeechListener

    from speech.synthesizer import SpeechSynthesizer

    from speech.response_pipeline import (
        StreamingResponsePipeline
    )

    from speech.wake_word import WakeWordDetector

    from speech.acoustic_wake_word import (
        AcousticWakeWordDetector
    )

    from time import perf_counter

    from core.personality import Personality

    from core.session import ConversationSession

    print("Initializing FRIDAY...")

    detector = VoiceActivityDetector()

    recognizer = SpeechRecognizer()

    speaker = SpeechSynthesizer()

    listener = SpeechListener(detector)

    personality = Personality()

    # Initialize temporary conversation memory.
    memory = ConversationMemory(
        max_turns=6,
        max_history_chars=2400,
    )

    # Give the LLM access to conversation memory.
    brain = LocalLLM(
        memory=memory
    )

    response_pipeline = StreamingResponsePipeline(
        llm=brain,
        synthesizer=speaker,
    )

    session = ConversationSession()

    text_wake_detector = WakeWordDetector()

    acoustic_detector = AcousticWakeWordDetector(
        model_path=(
            MODELS_DIR
            / "wakeword"
            / "friday.onnx"
        ),
        threshold=0.35,
    )

    # Restore PyTorch threads after VAD initialization.
    torch.set_num_threads(6)

    wake_engine = AudioStream(
        sample_rate=16000,
        channels=1,
        block_size=1280,
        queue_size=64,
    )

    speech_engine = AudioStream(
        sample_rate=16000,
        channels=1,
        block_size=512,
        queue_size=160,
    )

    # Warm up Kokoro.
    tts_warmup_s = speaker.warmup()

    print(
        f"[PERFORMANCE] TTS warmup: "
        f"{tts_warmup_s:.2f}s"
    )

    # Warm up Qwen.
    try:

        llm_warmup_s = brain.warmup()

        print(
            f"[PERFORMANCE] LLM warmup: "
            f"{llm_warmup_s:.2f}s"
        )

    except Exception as error:

        print(
            f"LLM warmup skipped: {error}"
        )

    def speak(text):

        print(f"FRIDAY: {text}")

        speaker.speak(text)

    print("FRIDAY initialized successfully.")

    try:

        while True:

            # Standby mode.
            if not session.is_active:

                print(
                    "\n[STANDBY] Waiting for wake word..."
                )

                with wake_engine:

                    score = (
                        acoustic_detector.wait_for_wake_word(
                            wake_engine
                        )
                    )

                print(
                    f"Wake word detected. "
                    f"Score: {score:.4f}"
                )

                # Start a fresh conversation.
                memory.clear()

                session.activate()

                speak(personality.greeting())

                continue

            # Active conversation mode.
            print("\n[ACTIVE] Listening...")

            try:

                with speech_engine:

                    audio = listener.listen(
                        speech_engine
                    )

            except RuntimeError as error:

                print(
                    f"Listening error: {error}"
                )

                continue

            print("Processing speech...")

            start_time = perf_counter()

            text = recognizer.transcribe(audio)

            whisper_elapsed = (
                perf_counter() - start_time
            )

            print(
                f"[PERFORMANCE] VAD endpoint: "
                f"{listener.last_endpoint_delay_s:.2f}s | "
                f"Whisper: {whisper_elapsed:.2f}s"
            )

            if not text:

                continue

            command = (
                text_wake_detector.extract_command(text)
            )

            if not command:

                continue

            print(f"You: {command}")

            # End the current conversation.
            if session.should_deactivate(command):

                session.deactivate()

                memory.clear()

                print(
                    "[MEMORY] Conversation cleared."
                )

                speak("Standing by, boss.")

                continue

            print("FRIDAY is thinking...")

            printed_header = False

            def handle_text_delta(delta: str):

                nonlocal printed_header

                if not printed_header:

                    print(
                        "FRIDAY: ",
                        end="",
                        flush=True,
                    )

                    printed_header = True

                print(
                    delta,
                    end="",
                    flush=True,
                )

            try:

                # Run the existing concurrent pipeline.
                response, metrics = response_pipeline.run(
                    command,
                    on_text_delta=handle_text_delta,
                )

                if printed_header:

                    print()

                if response:

                    # Store the completed conversation turn.
                    memory.add_turn(
                        user_text=command,
                        assistant_text=response,
                    )

                    print(
                        f"[MEMORY] Stored turns: "
                        f"{memory.turn_count} | "
                        f"History: "
                        f"{memory.history_chars} characters"
                    )

                    ttft = (
                        f"{metrics.llm_ttft_s:.2f}s"
                        if metrics.llm_ttft_s is not None
                        else "n/a"
                    )

                    chunk1 = (
                        f"{metrics.llm_first_chunk_s:.2f}s"
                        if metrics.llm_first_chunk_s is not None
                        else "n/a"
                    )

                    tts1 = (
                        f"{metrics.tts_first_audio_s:.2f}s"
                        if metrics.tts_first_audio_s is not None
                        else "n/a"
                    )

                    play1 = (
                        f"{metrics.first_playback_submit_s:.2f}s"
                        if metrics.first_playback_submit_s
                        is not None
                        else "n/a"
                    )

                    print(
                        f"[PERFORMANCE] "
                        f"LLM TTFT={ttft}, "
                        f"1st_chunk={chunk1}, "
                        f"total={metrics.llm_total_s:.2f}s | "
                        f"TTS 1st_audio={tts1}, "
                        f"RTF={metrics.tts_rtf:.2f} | "
                        f"1st_playback={play1}, "
                        f"done={metrics.total_to_playback_done_s:.2f}s | "
                        f"starvations={metrics.starvation_events}, "
                        f"underflows={metrics.device_underflows}"
                    )

            except Exception as error:

                if printed_header:

                    print()

                print(f"LLM error: {error}")

                if not printed_header:

                    fallback = (
                        "I'm having trouble accessing my "
                        "intelligence system, boss."
                    )

                    try:

                        speak(fallback)

                    except Exception as speak_error:

                        print(
                            f"Speech fallback error: "
                            f"{speak_error}"
                        )

    except KeyboardInterrupt:

        print("\nFRIDAY stopped.")

    finally:

        # Clear temporary memory on shutdown.
        memory.clear()


if __name__ == "__main__":

    main()