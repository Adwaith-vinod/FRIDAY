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
from desktop.file_discovery import FileLocationDiscovery
from desktop.file_search import FileSearchEngine
from desktop.file_manager import FileManager

from tools.process_tools import register_process_tools
from tools.window_tools import register_window_tools
from tools.file_tools import register_file_tools

from tools.application_tools import (
    register_application_tools,
)
initialize_directories()
configure_environment()


import torch

torch.set_num_threads(6)
torch.set_num_interop_threads(1)


from threading import Event, Thread
from time import perf_counter

from audio.audio_coordinator import FullDuplexAudioCoordinator
from audio.stream import AudioStream

from core.cancellation import CancellationToken
from core.personality import Personality
from core.session import ConversationSession, ExecutionState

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
from speech.interruption_detector import (
    InterruptionDetector,
    PlaybackEchoMonitor,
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

    file_discovery = FileLocationDiscovery()
    file_search = FileSearchEngine(discovery=file_discovery)
    file_manager = FileManager(
        discovery=file_discovery,
        search_engine=file_search,
        app_discovery=app_discovery,
        app_matcher=app_matcher,
    )
    register_file_tools(
        registry=registry,
        manager=file_manager,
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
        file_manager=file_manager,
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

    # Audio stream for speech recognition & full-duplex interruption monitoring

    speech_engine = AudioStream(
        sample_rate=16000,
        channels=1,
        block_size=512,
        queue_size=160,
    )

    audio_coordinator = FullDuplexAudioCoordinator(
        stream=speech_engine,
    )

    echo_monitor = PlaybackEchoMonitor(
        playback_sample_rate=speaker.SAMPLE_RATE,
        mic_sample_rate=16000,
    )

    mute_model_candidate = MODELS_DIR / "wakeword" / "mute.onnx"
    interruption_detector = InterruptionDetector(
        vad=detector,
        keyword_transcriber=recognizer.transcribe_keyword,
        echo_monitor=echo_monitor,
        mute_model_path=mute_model_candidate if mute_model_candidate.is_file() else None,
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

                audio_coordinator.stop()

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

            followup = audio_coordinator.pop_pending_followup_text()
            if followup:
                command = followup
                print(f"YOU: {command}")
            else:
                session.set_execution_state(ExecutionState.LISTENING)
                print("[LISTENING]")

                try:
                    audio_coordinator.ensure_started()
                    audio = listener.listen(
                        speech_engine,
                        initial_pre_roll=audio_coordinator.drain_pre_roll(),
                    )
                except RuntimeError as error:
                    print(f"[LISTENER] {error}")
                    continue

                # -------------------------------------
                # SPEECH RECOGNITION
                # -------------------------------------

                transcription_start = perf_counter()
                text = recognizer.transcribe(audio)
                transcription_time = perf_counter() - transcription_start

                print(f"[PERFORMANCE] Whisper: {transcription_time:.2f}s")

                endpoint_delay = getattr(
                    listener,
                    "last_endpoint_delay_s",
                    None,
                )
                if endpoint_delay is not None:
                    print(f"[PERFORMANCE] VAD endpoint: {endpoint_delay:.2f}s")

                if not text.strip():
                    continue

                command = text_wake_detector.extract_command(text)
                if not command.strip():
                    continue

                mute_parsed = InterruptionDetector.parse_mute_command(command)
                if mute_parsed is not None:
                    _, mute_followup = mute_parsed
                    if not mute_followup:
                        continue
                    command = mute_followup

                print(f"YOU: {command}")

            # -----------------------------------------
            # SESSION DEACTIVATION
            # -----------------------------------------

            if session.should_deactivate(command):

                audio_coordinator.stop()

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
            # AGENTIC REASONING (FULL-DUPLEX MONITORED)
            # -----------------------------------------

            session.set_execution_state(ExecutionState.PROCESSING)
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

            cancel_token = CancellationToken()
            stop_monitor = Event()
            echo_monitor.clear()
            audio_coordinator.ensure_started()
            audio_coordinator.clear_stale_audio()

            detected_info = {}

            def _on_mute(res):
                session.handle_interruption()
                detected_info["result"] = res

            monitor_thread = Thread(
                target=interruption_detector.monitor_coordinator,
                args=(audio_coordinator, cancel_token, stop_monitor, _on_mute),
                name="friday-mute-monitor",
                daemon=True,
            )
            monitor_thread.start()

            try:

                response, metrics = (
                    response_pipeline.run(
                        command,
                        on_text_delta=handle_text_delta,
                        cancel_token=cancel_token,
                        on_playback_chunk=echo_monitor.record_playback,
                        on_speaking_started=lambda: session.set_execution_state(ExecutionState.SPEAKING),
                    )
                )

                stop_monitor.set()
                monitor_thread.join(timeout=0.5)
                echo_monitor.clear()

                if printed_header:

                    print()

                if metrics.interrupted:
                    from time import sleep

                    # Brief acoustic decay so residual aborted speaker tail does not enter LISTENING.
                    sleep(0.05)
                    audio_coordinator.clear_stale_audio()
                    session.handle_interruption()
                    agent.on_interrupted()
                    memory.add_interrupted_turn(
                        user_text=command,
                        heard_text=metrics.spoken_text,
                    )
                    det_res = detected_info.get("result")
                    det_ms = f"{det_res.detection_ms:.1f}ms" if det_res else "n/a"
                    stop_ms = (
                        f"{metrics.cancel_to_playback_stop_ms:.1f}ms"
                        if metrics.cancel_to_playback_stop_ms is not None
                        else "n/a"
                    )
                    print(
                        f"[INTERRUPTION] Interrupted cleanly | "
                        f"keyword_det={det_ms} | playback_stop={stop_ms}"
                    )
                    session.finish_interruption_to_listening()
                    continue

                if not response:

                    session.set_execution_state(ExecutionState.LISTENING)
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

            finally:
                stop_monitor.set()
                monitor_thread.join(timeout=0.5)
                echo_monitor.clear()
                audio_coordinator.clear_stale_audio()
                if session.is_active:
                    session.finish_interruption_to_listening()

    except KeyboardInterrupt:

        print("\n[SYSTEM] FRIDAY stopped.")

    finally:

        memory.clear()

        agent.reset_session()

        wake_engine.stop()

        audio_coordinator.stop()

        print("[SYSTEM] Session resources released.")


if __name__ == "__main__":

    main()