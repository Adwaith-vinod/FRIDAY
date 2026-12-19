import re


class ConversationMemory:
    """
    Manage temporary conversation history for the
    current active FRIDAY session.
    """

    _CONTAMINATING_CLAIMS_RE = re.compile(
        r"(?:desktop(?: application)? control (?:is not|isn't) available|"
        r"i (?:can't|cannot) open applications|"
        r"opening applications (?:is not|isn't) available|"
        r"(?:don't|do not) have the capability to mute|"
        r"i (?:can't|cannot) mute myself|"
        r"local file (?:access|modification)(?: and modification)? (?:is not|isn't|are not|aren't) available|"
        r"file deletion (?:is not|isn't) available|"
        r"i (?:can't|cannot) create folders inside|"
        r"i (?:can't|cannot) open (?:that |the )?folder|"
        r"i (?:can't|cannot) access (?:or navigate )?drives|"
        r"you(?:'re| are) (?:now )?(?:back )?in [a-z0-9 ]+|"
        r"switching (?:back |over )?to [a-z0-9 ]+\.?\s*done|"
        r"\b[a-z0-9 ]+\s+is (?:currently |already |now )?(?:active|open|running|minimized|maximized|in focus|in the foreground)|"
        r"couldn't find (?:an application|that application|[\w\s\"']+) in the (?:system )?catalogue)",
        re.IGNORECASE,
    )

    def __init__(
        self,
        max_turns: int = 6,
        max_history_chars: int = 2400,
    ):
        if max_turns <= 0:
            raise ValueError("max_turns must be positive.")

        if max_history_chars <= 0:
            raise ValueError("max_history_chars must be positive.")

        self.max_turns = max_turns
        self.max_history_chars = max_history_chars

        self._turns: list[tuple[str, str]] = []

    @classmethod
    def is_contaminated_response(cls, assistant_text: str) -> bool:
        """Detect known false capability denials that should not poison future turns."""
        if not assistant_text:
            return False
        return bool(cls._CONTAMINATING_CLAIMS_RE.search(assistant_text))

    def add_turn(
        self,
        user_text: str,
        assistant_text: str,
    ):
        """Store one completed question-answer pair unless it contains false denials."""
        user_text = user_text.strip()
        assistant_text = assistant_text.strip()

        if not user_text or not assistant_text:
            return

        if self.is_contaminated_response(assistant_text):
            return

        self._turns.append((user_text, assistant_text))
        self._trim_history()

    def add_interrupted_turn(
        self,
        user_text: str,
        heard_text: str,
    ):
        """Store only the portion reasonably delivered before user interruption (never unsaid text or 'Mute')."""
        user_text = user_text.strip()
        heard = (heard_text or "").strip()
        if not user_text:
            return
        if self.is_contaminated_response(heard):
            return

        assistant_entry = f"{heard} [interrupted]" if heard else "[interrupted]"
        self._turns.append((user_text, assistant_entry))
        self._trim_history()

    def _trim_history(self):
        """Remove oldest turns when limits are exceeded."""
        while len(self._turns) > self.max_turns:
            self._turns.pop(0)

        while (
            self._turns
            and self._history_size() > self.max_history_chars
        ):
            self._turns.pop(0)

    def _history_size(self) -> int:
        """Calculate the total stored character count."""
        return sum(
            len(user_text) + len(assistant_text)
            for user_text, assistant_text in self._turns
        )

    def get_messages(
        self,
        max_chars: int | None = None,
    ) -> list[dict[str, str]]:
        """Return recent conversation history in LLM format."""
        turns = self._turns

        if max_chars is not None:
            remaining = max(0, max_chars)
            selected_turns = []

            for user_text, assistant_text in reversed(turns):
                turn_size = len(user_text) + len(assistant_text)

                if turn_size > remaining:
                    break

                selected_turns.append((user_text, assistant_text))
                remaining -= turn_size

            turns = list(reversed(selected_turns))

        messages = []

        for user_text, assistant_text in turns:
            messages.append({
                "role": "user",
                "content": user_text,
            })

            messages.append({
                "role": "assistant",
                "content": assistant_text,
            })

        return messages

    def clear(self):
        """Clear the current conversation history."""
        self._turns.clear()

    @property
    def turn_count(self) -> int:
        """Return the number of stored conversation turns."""
        return len(self._turns)

    @property
    def history_chars(self) -> int:
        """Return the current conversation size."""
        return self._history_size()
