from enum import Enum
import re


class SessionState(Enum):

    STANDBY = "standby"
    ACTIVE = "active"


class ExecutionState(Enum):
    """Fine-grained lifecycle state during active conversations and interruptions."""

    STANDBY = "standby"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    INTERRUPTING = "interrupting"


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
        self.execution_state = ExecutionState.STANDBY

    @property
    def is_active(self):

        return self.state == SessionState.ACTIVE

    def activate(self):

        self.state = SessionState.ACTIVE
        self.execution_state = ExecutionState.LISTENING

    def deactivate(self):

        self.state = SessionState.STANDBY
        self.execution_state = ExecutionState.STANDBY

    def set_execution_state(self, state: ExecutionState) -> None:
        self.execution_state = state
        if state == ExecutionState.STANDBY:
            self.state = SessionState.STANDBY
        else:
            self.state = SessionState.ACTIVE

    def handle_interruption(self) -> None:
        """Transition SPEAKING/PROCESSING -> INTERRUPTING -> LISTENING without deactivating."""
        if self.is_active:
            self.execution_state = ExecutionState.INTERRUPTING

    def finish_interruption_to_listening(self) -> None:
        if self.is_active:
            self.execution_state = ExecutionState.LISTENING

    def should_deactivate(self, text: str) -> bool:

        text = text.lower()

        text = re.sub(r"[^\w\s']", " ", text)

        text = " ".join(text.split())

        return text in self.STOP_PHRASES
