from config.settings import (
    initialize_directories,
    configure_environment
)


def main():

    initialize_directories()
    configure_environment()

    from audio.stream import AudioStream, calculate_rms

    print("FRIDAY initialized.")
    print("At your service, boss.")
    print("Listening... Press Ctrl+C to stop.")

    previous_sequence = 0

    try:

        with AudioStream() as engine:

            while True:

                chunk = engine.read()

                if chunk is None:
                    continue

                expected_sequence = previous_sequence + 1

                if chunk.sequence != expected_sequence:

                    print("Warning: Missing audio blocks.")

                if chunk.input_overflow:

                    print("Warning: Microphone input overflow.")

                previous_sequence = chunk.sequence

                rms = calculate_rms(chunk.samples)

                print(
                    f"Block: {chunk.sequence} | "
                    f"RMS: {rms:.2f} | "
                    f"Pending: {engine.pending_blocks} | "
                    f"Dropped: {engine.dropped_blocks}"
                )

    except KeyboardInterrupt:

        print("\nFRIDAY stopped.")

    except Exception as error:

        print(f"FRIDAY audio error: {error}")
        raise


if __name__ == "__main__":

    main()