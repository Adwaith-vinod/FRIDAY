from config.settings import (
    initialize_directories,
    configure_environment,
    MODELS_DIR,
)

from desktop.discovery import ApplicationDiscovery
from desktop.app_matcher import ApplicationMatcher
from desktop.app_manager import ApplicationManager

from desktop.process_manager import ProcessManager

from desktop.window_manager import WindowManager

from tools.process_tools import register_process_tools
from tools.window_tools import register_window_tools

from tools.application_tools import (
    register_application_tools,
)
initialize_directories()
configure_environment()


import torch

torch.set_num_threads(6)
torch.set_num_interop_threads(1)


from time import perf_counter

from audio.stream import AudioStream

from core.personality import Personality
from core.session import ConversationSession

from intelligence.llm import LocalLLM
from intelligence.conversation import ConversationMemory
from intelligence.agent import FridayAgent
from intelligence.command_router import CommandRouter

from speech.vad import VoiceActivityDetector
from speech.recognizer import SpeechRecognizer
from speech.listener import SpeechListener
from speech.synthesizer import SpeechSynthesizer

from speech.response_pipeline import (
    StreamingResponsePipeline,
)

from speech.wake_word import WakeWordDetector

from speech.acoustic_wake_word import (
    AcousticWakeWordDetector,
)

from tools.registry import ToolRegistry
from tools.system_tools import register_system_tools
from tools.permissions import PermissionManager
from tools.executor import ToolExecutor


def main():

    print("=" * 50)
    print("FRIDAY - Personal AI Desktop Assistant")
    print("=" * 50)

    print("[SYSTEM] Initializing components...")

    # Speech recognition components

    detector = VoiceActivityDetector()

    recognizer = SpeechRecognizer()

    listener = SpeechListener(
        detector=detector
    )

    # Speech synthesis

    speaker = SpeechSynthesizer()

    # Personality and conversation session

    personality = Personality()

    session = ConversationSession()

    # Short-term conversation memory

    memory = ConversationMemory(
        max_turns=6,
        max_history_chars=2400,
    )

    # Local language model

    brain = LocalLLM(
        memory=memory
    )

    # Tool registry

    # Initialize tool registry

    registry = ToolRegistry()

    # Register existing system tools

    register_system_tools(registry)

    # Initialize application discovery

    app_discovery = ApplicationDiscovery(
        cache_seconds=300,
    )

    # Pre-warm application catalogue once at startup so joined-word
    # commands and first launches stay fast.
    app_discovery.discover()

    # Initialize application matching

    app_matcher = ApplicationMatcher(
        minimum_similarity=0.70,
    )

    process_manager = ProcessManager(
        discovery=app_discovery,
    )

    window_manager = WindowManager(
        process_manager=process_manager,
        discovery=app_discovery,
    )

    # Initialize application management

    app_manager = ApplicationManager(
        discovery=app_discovery,
        matcher=app_matcher,
        process_manager=process_manager,
        window_manager=window_manager,
    )

    # Register application control tools

    register_application_tools(
        registry=registry,
        manager=app_manager,
    )

    register_process_tools(
        registry=registry,
        process_manager=process_manager,
        window_manager=window_manager,
    )

    register_window_tools(
        registry=registry,
        manager=window_manager,
    )
    # Permission management

    permissions = PermissionManager()

    # Tool execution engine

    executor = ToolExecutor(
        registry=registry,
        permissions=permissions,
    )

    command_router = CommandRouter(
        known_apps_provider=app_manager.list_applications,
    )

    # Agentic intelligence

    agent = FridayAgent(
        llm=brain,
        registry=registry,
        executor=executor,
        max_iterations=3,
        max_tool_calls=6,
        command_router=command_router,
        window_manager=window_manager,
    )

    print(
        f"[AGENT] {registry.tool_count} "
        f"tools registered."
    )

    # Connect the agent to the response pipeline

    response_pipeline = StreamingResponsePipeline(
        llm=agent,
        synthesizer=speaker,
    )

    # Text-based wake word handling

    text_wake_detector = WakeWordDetector(
        wake_word="friday"
    )

    # Acoustic wake word detection

    acoustic_wake_detector = (
        AcousticWakeWordDetector(
            model_path=(
                MODELS_DIR
                / "wakeword"
                / "friday.onnx"
            ),
            threshold=0.35,
        )
    )

    torch.set_num_threads(6)

    # Audio stream for wake word detection

    wake_engine = AudioStream(
        sample_rate=16000,
        channels=1,
        block_size=1280,
        queue_size=64,
    )

    # Audio stream for speech recognition

    speech_engine = AudioStream(
        sample_rate=16000,
        channels=1,
        block_size=512,
        queue_size=160,
    )

    # Warm up the speech synthesis model

    print("[SYSTEM] Warming up speech engine...")

    start_time = perf_counter()

    speaker.warmup()

    print(
        f"[PERFORMANCE] Speech warm-up: "
        f"{perf_counter() - start_time:.2f}s"
    )

    # Warm up the local language model

    print("[SYSTEM] Warming up intelligence engine...")

    try:

        warmup_time = brain.warmup()

        print(
            f"[PERFORMANCE] LLM warm-up: "
            f"{warmup_time:.2f}s"
        )

    except Exception as error:

        print(
            f"[WARNING] LLM warm-up failed: {error}"
        )

    def speak(text: str):

        print(f"FRIDAY: {text}")

        speaker.speak(text)

    print("[SYSTEM] FRIDAY is ready.")
    print("[STANDBY] Waiting for wake word...")

    try:

        while True:

            # -----------------------------------------
            # STANDBY MODE
            # -----------------------------------------

            if not session.is_active:

                with wake_engine:

                    score = (
                        acoustic_wake_detector
                        .wait_for_wake_word(wake_engine)
                    )

                print(
                    f"[WAKE WORD] Detected | "
                    f"Score: {score:.3f}"
                )

                # Start a fresh conversation session

                memory.clear()

                agent.reset_session()

                session.activate()

                speak(
                    personality.greeting()
                )

                continue

            # -----------------------------------------
            # ACTIVE LISTENING MODE
            # -----------------------------------------

            print("[LISTENING]")

            try:

                with speech_engine:

                    audio = listener.listen(
                        speech_engine
                    )

            except RuntimeError as error:

                print(
                    f"[LISTENER] {error}"
                )

                continue

            # -----------------------------------------
            # SPEECH RECOGNITION
            # -----------------------------------------

            transcription_start = perf_counter()

            text = recognizer.transcribe(audio)

            transcription_time = (
                perf_counter()
                - transcription_start
            )

            print(
                f"[PERFORMANCE] Whisper: "
                f"{transcription_time:.2f}s"
            )

            endpoint_delay = getattr(
                listener,
                "last_endpoint_delay_s",
                None,
            )

            if endpoint_delay is not None:

                print(
                    f"[PERFORMANCE] VAD endpoint: "
                    f"{endpoint_delay:.2f}s"
                )

            if not text.strip():

                continue

            # Remove an optional wake word from
            # commands spoken during an active session.

            command = (
                text_wake_detector.extract_command(
                    text
                )
            )

            if not command.strip():

                continue

            print(f"YOU: {command}")

            # -----------------------------------------
            # SESSION DEACTIVATION
            # -----------------------------------------

            if session.should_deactivate(command):

                session.deactivate()

                memory.clear()

                agent.reset_session()

                print("[MEMORY] Conversation cleared.")

                speak(
                    "Entering standby. "
                    "I'll be here when you need me."
                )

                print(
                    "[STANDBY] Waiting for wake word..."
                )

                continue

            # -----------------------------------------
            # AGENTIC REASONING
            # -----------------------------------------

            print("[THINKING]")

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

                response, metrics = (
                    response_pipeline.run(
                        command,
                        on_text_delta=handle_text_delta,
                    )
                )

                if printed_header:

                    print()

                if not response:

                    continue

                # Store the completed interaction once.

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

                # -------------------------------------
                # PERFORMANCE MONITORING
                # -------------------------------------

                ttft = (
                    f"{metrics.llm_ttft_s:.2f}s"
                    if metrics.llm_ttft_s is not None
                    else "n/a"
                )

                chunk1 = (
                    f"{metrics.llm_first_chunk_s:.2f}s"
                    if metrics.llm_first_chunk_s
                    is not None
                    else "n/a"
                )

                tts1 = (
                    f"{metrics.tts_first_audio_s:.2f}s"
                    if metrics.tts_first_audio_s
                    is not None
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
                    f"Agent first text={ttft}, "
                    f"1st_chunk={chunk1}, "
                    f"total={metrics.llm_total_s:.2f}s | "
                    f"TTS 1st_audio={tts1}, "
                    f"RTF={metrics.tts_rtf:.2f} | "
                    f"1st_playback={play1}, "
                    f"done="
                    f"{metrics.total_to_playback_done_s:.2f}s | "
                    f"starvations="
                    f"{metrics.starvation_events}, "
                    f"underflows="
                    f"{metrics.device_underflows}"
                )

            except Exception as error:

                if printed_header:

                    print()

                print(
                    f"[ERROR] Agent response failed: "
                    f"{error}"
                )

                if not printed_header:

                    fallback = (
                        "I'm having trouble accessing "
                        "my intelligence system."
                    )

                    try:

                        speak(fallback)

                    except Exception as speak_error:

                        print(
                            f"[ERROR] Speech fallback: "
                            f"{speak_error}"
                        )

    except KeyboardInterrupt:

        print("\n[SYSTEM] FRIDAY stopped.")

    finally:

        memory.clear()

        agent.reset_session()

        wake_engine.stop()

        speech_engine.stop()

        print("[SYSTEM] Session resources released.")


if __name__ == "__main__":

    main()