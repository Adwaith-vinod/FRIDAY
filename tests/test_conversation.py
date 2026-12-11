import unittest

from unittest.mock import patch

from intelligence.conversation import ConversationMemory
from intelligence.llm import LocalLLM
from intelligence.prompts import SYSTEM_PROMPT


class TestConversationMemory(unittest.TestCase):

    def test_initial_memory_is_empty(self):

        memory = ConversationMemory()

        self.assertEqual(
            memory.turn_count,
            0,
        )

        self.assertEqual(
            memory.get_messages(),
            [],
        )

    def test_add_turn(self):

        memory = ConversationMemory()

        memory.add_turn(
            "What is Python?",
            "Python is a programming language.",
        )

        self.assertEqual(
            memory.turn_count,
            1,
        )

        self.assertEqual(
            memory.get_messages(),
            [
                {
                    "role": "user",
                    "content": "What is Python?",
                },
                {
                    "role": "assistant",
                    "content": (
                        "Python is a programming language."
                    ),
                },
            ],
        )

    def test_turn_limit(self):

        memory = ConversationMemory(
            max_turns=2
        )

        memory.add_turn(
            "Question 1",
            "Answer 1",
        )

        memory.add_turn(
            "Question 2",
            "Answer 2",
        )

        memory.add_turn(
            "Question 3",
            "Answer 3",
        )

        self.assertEqual(
            memory.turn_count,
            2,
        )

        self.assertEqual(
            memory.get_messages()[0]["content"],
            "Question 2",
        )

    def test_character_limit(self):

        memory = ConversationMemory(
            max_history_chars=20
        )

        memory.add_turn("12345", "12345")

        memory.add_turn("67890", "67890")

        memory.add_turn("Hello", "World")

        self.assertEqual(
            memory.turn_count,
            2,
        )

        self.assertEqual(
            memory.get_messages()[0]["content"],
            "67890",
        )

    def test_clear_memory(self):

        memory = ConversationMemory()

        memory.add_turn(
            "Hello",
            "Hello boss",
        )

        memory.clear()

        self.assertEqual(
            memory.turn_count,
            0,
        )

        self.assertEqual(
            memory.get_messages(),
            [],
        )

    def test_ignore_empty_messages(self):

        memory = ConversationMemory()

        memory.add_turn("", "Hello boss")

        memory.add_turn("Hello", "")

        memory.add_turn("   ", "Hello boss")

        self.assertEqual(
            memory.turn_count,
            0,
        )

    def test_invalid_configuration(self):

        with self.assertRaises(ValueError):

            ConversationMemory(
                max_turns=0
            )

        with self.assertRaises(ValueError):

            ConversationMemory(
                max_history_chars=0
            )

    def test_returned_messages_are_independent(self):

        memory = ConversationMemory()

        memory.add_turn(
            "Hello",
            "Hello boss",
        )

        messages = memory.get_messages()

        messages[0]["content"] = "Modified"

        self.assertEqual(
            memory.get_messages()[0]["content"],
            "Hello",
        )

    def test_history_character_count(self):

        memory = ConversationMemory()

        memory.add_turn(
            "Hello",
            "World",
        )

        self.assertEqual(
            memory.history_chars,
            10,
        )

    def test_dynamic_history_budget(self):

        memory = ConversationMemory()

        memory.add_turn("12345", "12345")

        memory.add_turn("67890", "67890")

        messages = memory.get_messages(
            max_chars=10
        )

        self.assertEqual(
            len(messages),
            2,
        )

        self.assertEqual(
            messages[0]["content"],
            "67890",
        )

        # Reading a limited history must not delete memory.
        self.assertEqual(
            memory.turn_count,
            2,
        )

    def test_zero_history_budget(self):

        memory = ConversationMemory()

        memory.add_turn(
            "Hello",
            "Hello boss",
        )

        self.assertEqual(
            memory.get_messages(max_chars=0),
            [],
        )

    def test_oversized_turn(self):

        memory = ConversationMemory(
            max_history_chars=10
        )

        memory.add_turn(
            "This question is too long.",
            "This answer is too long.",
        )

        self.assertEqual(
            memory.turn_count,
            0,
        )


class TestLLMMemoryIntegration(unittest.TestCase):

    @patch("intelligence.llm.Client")
    def test_build_messages_with_history(
        self,
        mock_client,
    ):

        memory = ConversationMemory()

        memory.add_turn(
            "My name is Adwaith.",
            "Nice to meet you, boss.",
        )

        brain = LocalLLM(
            memory=memory
        )

        messages = brain._build_messages(
            "What is my name?"
        )

        self.assertEqual(
            messages,
            [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": "My name is Adwaith.",
                },
                {
                    "role": "assistant",
                    "content": "Nice to meet you, boss.",
                },
                {
                    "role": "user",
                    "content": "What is my name?",
                },
            ],
        )

    @patch("intelligence.llm.Client")
    def test_build_messages_without_memory(
        self,
        mock_client,
    ):

        brain = LocalLLM()

        messages = brain._build_messages(
            "Hello"
        )

        self.assertEqual(
            len(messages),
            2,
        )

        self.assertEqual(
            messages[0]["role"],
            "system",
        )

        self.assertEqual(
            messages[1]["content"],
            "Hello",
        )

    @patch("intelligence.llm.Client")
    def test_exclude_history(
        self,
        mock_client,
    ):

        memory = ConversationMemory()

        memory.add_turn(
            "Hello",
            "Hello boss",
        )

        brain = LocalLLM(
            memory=memory
        )

        messages = brain._build_messages(
            "Ready.",
            include_history=False,
        )

        self.assertEqual(
            len(messages),
            2,
        )

    @patch("intelligence.llm.Client")
    def test_warmup_excludes_history(
        self,
        mock_client,
    ):

        memory = ConversationMemory()

        memory.add_turn(
            "My name is Adwaith.",
            "Hello boss.",
        )

        brain = LocalLLM(
            memory=memory
        )

        brain.warmup()

        arguments = (
            mock_client.return_value
            .chat.call_args.kwargs
        )

        self.assertEqual(
            len(arguments["messages"]),
            2,
        )

        self.assertEqual(
            arguments["options"]["num_predict"],
            1,
        )

    @patch("intelligence.llm.Client")
    def test_context_budget_is_not_negative(
        self,
        mock_client,
    ):

        brain = LocalLLM()

        available = brain._available_history_chars(
            "a" * 10000
        )

        self.assertEqual(
            available,
            0,
        )

    @patch("intelligence.llm.Client")
    def test_cleared_history_not_sent(
        self,
        mock_client,
    ):

        memory = ConversationMemory()

        memory.add_turn(
            "My name is Adwaith.",
            "Hello boss.",
        )

        brain = LocalLLM(
            memory=memory
        )

        memory.clear()

        messages = brain._build_messages(
            "What is my name?"
        )

        self.assertEqual(
            len(messages),
            2,
        )


if __name__ == "__main__":

    unittest.main()