import unittest
import numpy as np

from types import SimpleNamespace

from audio.stream import AudioStream, calculate_rms


class TestAudioStream(unittest.TestCase):

    def test_rms(self):

        audio = np.array(
            [100, -100, 200, -200],
            dtype=np.int16
        )

        result = calculate_rms(audio)

        self.assertAlmostEqual(
            result,
            158.11388,
            places=4
        )

    def test_invalid_configuration(self):

        with self.assertRaises(ValueError):

            AudioStream(sample_rate=0)

    def test_initial_state(self):

        engine = AudioStream()

        self.assertFalse(engine.is_running)
        self.assertEqual(engine.pending_blocks, 0)
        self.assertEqual(engine.dropped_blocks, 0)

    def test_read_when_stopped(self):

        engine = AudioStream()

        with self.assertRaises(RuntimeError):

            engine.read()

    def test_queue_overflow(self):

        engine = AudioStream(queue_size=1)

        audio = np.zeros((1600, 1), dtype=np.int16)

        status = SimpleNamespace(input_overflow=False)

        engine._audio_callback(audio, 1600, None, status)
        engine._audio_callback(audio, 1600, None, status)

        self.assertEqual(engine.pending_blocks, 1)
        self.assertEqual(engine.dropped_blocks, 1)

    def test_clear_buffer(self):

        engine = AudioStream()

        audio = np.zeros((1600, 1), dtype=np.int16)

        status = SimpleNamespace(input_overflow=False)

        engine._audio_callback(audio, 1600, None, status)

        engine.clear_buffer()

        self.assertEqual(engine.pending_blocks, 0)


if __name__ == "__main__":

    unittest.main()