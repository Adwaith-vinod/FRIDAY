import unittest

from speech.text_chunker import StreamingTextChunker, normalize_for_speech


class TestStreamingTextChunker(unittest.TestCase):
    def _collect(self, fragments, **kwargs):
        chunker = StreamingTextChunker(**kwargs)
        chunks = []
        for frag in fragments:
            chunks.extend(chunker.feed(frag))
        chunks.extend(chunker.finish())
        return chunks

    def test_short_response_flushed_on_finish(self):
        chunks = self._collect(["Always", " here", ",", " Boss", "."])
        self.assertEqual(chunks, ["Always here, Boss."])

    def test_short_intro_merges_with_following_sentence(self):
        fragments = [
            "Absolutely, ", "Boss. ",
            "Let me walk ", "you through ", "how queues work ", "in Python. ",
            "They act like ", "a safe conveyor belt ", "between threads.",
        ]
        chunks = self._collect(fragments)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(chunks[0].startswith("Absolutely, Boss. Let me walk"))
        self.assertEqual(" ".join(chunks), " ".join([
            "Absolutely, Boss. Let me walk you through how queues work in Python.",
            "They act like a safe conveyor belt between threads.",
        ]))

    def test_medium_response_sentence_boundaries(self):
        fragments = [
            "All core systems are nominal, ", "Boss. ",
            "No critical alerts have been ", "detected today. ",
            "Everything is running smoothly.",
        ]
        chunks = self._collect(fragments)
        self.assertEqual(chunks, [
            "All core systems are nominal, Boss.",
            "No critical alerts have been detected today.",
            "Everything is running smoothly.",
        ])

    def test_long_response_with_clause_splitting(self):
        fragments = [
            "Python threads allow your voice assistant to keep generating upcoming words from the language model, ",
            "while the speech synthesizer turns earlier sentences into audio waveforms, ",
            "and the playback stream delivers continuous sound without pausing between chunks."
        ]
        chunks = self._collect(fragments)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 205)
        self.assertEqual(" ".join(chunks), "".join(fragments))

    def test_response_without_punctuation_splits_cleanly_at_word_boundaries(self):
        words = ["word"] * 45
        text = " ".join(words)
        fragments = [text[i:i + 7] for i in range(0, len(text), 7)]
        chunks = self._collect(fragments)

        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            for token in chunk.split():
                self.assertEqual(token, "word")
        self.assertEqual(" ".join(chunks), text)

    def test_punctuation_across_chunks_and_decimals_not_split(self):
        fragments = [
            "Pi is approximately 3", ".", "14159 in most calculations", ".", " ",
            "Wait", "...", " did you see version 2", ".", "0", "?", "!", " ",
            "Yes, Boss.",
        ]
        chunks = self._collect(fragments)
        joined = " ".join(chunks)
        self.assertIn("3.14159", joined)
        self.assertIn("2.0?!", joined)
        self.assertIn("Wait...", joined)

    def test_abbreviations_do_not_split_sentence(self):
        fragments = [
            "Dr. Banner and Mr. Stark ",
            "tested e.g. the new reactor ",
            "at 9 a.m. today. ",
            "It passed every check."
        ]
        chunks = self._collect(fragments)
        self.assertEqual(chunks[0], "Dr. Banner and Mr. Stark tested e.g. the new reactor at 9 a.m. today.")
        self.assertEqual(chunks[1], "It passed every check.")

    def test_multiple_paragraphs_and_final_partial_sentence(self):
        fragments = [
            "First paragraph has enough detail to speak cleanly.\n\n",
            "Second paragraph starts here ",
            "and ends without a period"
        ]
        chunks = self._collect(fragments)
        self.assertEqual(chunks, [
            "First paragraph has enough detail to speak cleanly.",
            "Second paragraph starts here and ends without a period",
        ])

    def test_empty_input_yields_no_chunks(self):
        self.assertEqual(self._collect(["", "   ", "\n"]), [])

    def test_normalize_for_speech_cleans_markdown_without_changing_words(self):
        self.assertEqual(
            normalize_for_speech("1. **Threads** run `tasks` smoothly."),
            "1. Threads run tasks smoothly.",
        )
        self.assertEqual(normalize_for_speech("---"), "")
        self.assertEqual(normalize_for_speech("😊"), "")


if __name__ == "__main__":
    unittest.main()
