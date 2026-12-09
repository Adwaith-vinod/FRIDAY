from enum import Enum
import re


class SessionState(Enum):

    STANDBY = "standby"
    ACTIVE = "active"


class ConversationSession:

    STOP_PHRASES = {
        "go to sleep",
        "stop listening",
        "stand by",
        "standby",
        "goodbye",
        "that's all",
        "that is all"
    }

    def __init__(self):

        self.state = SessionState.STANDBY

    @property
    def is_active(self):

        return self.state == SessionState.ACTIVE

    def activate(self):

        self.state = SessionState.ACTIVE

    def deactivate(self):

        self.state = SessionState.STANDBY

    def should_deactivate(self, text: str) -> bool:

        text = text.lower()

        text = re.sub(r"[^\w\s']", " ", text)

        text = " ".join(text.split())

        return text in self.STOP_PHRASES