import re


class WakeWordDetector:

    def __init__(self, wake_word="friday"):

        self.wake_word = wake_word.lower()

        self.pattern = re.compile(
            rf"^\s*(?:(?:hey|hello|hi)\s+)?"
            rf"{re.escape(self.wake_word)}\b",
            re.IGNORECASE
        )

    def detect(self, text: str) -> bool:

        return bool(self.pattern.search(text))

    def extract_command(self, text: str) -> str:

        return self.pattern.sub(
            "",
            text,
            count=1
        ).strip(" ,.!?")