import re
from dataclasses import dataclass, field
from threading import RLock
from time import monotonic
from typing import Any, Optional
from uuid import uuid4


@dataclass
class PendingAction:
    """Structured, session-scoped action awaiting user confirmation or selection."""

    action_id: str
    tool_name: str
    arguments: dict[str, Any]
    original_request: str
    requested_app_name: str
    suggested_app_name: Optional[str]
    candidates: tuple[str, ...]
    confirmation_type: str
    session_id: str
    created_at: float
    expires_at: float
    status: str = "pending"
    candidate_identities: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ConfirmationDecision:
    """Deterministic classification of a user's reply to a pending action."""

    decision: str  # "approve" | "select_candidate" | "reject" | "clarify_candidate" | "ignore"
    selected_app: Optional[str] = None
    reason: Optional[str] = None


class ActionContext:
    """Lightweight session-scoped tracking of the most recent workflow."""

    def __init__(self, ttl_seconds: float = 120.0):
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive.")
        self.ttl_seconds = ttl_seconds
        self._lock = RLock()
        self.last_action_type: Optional[str] = None
        self.last_action_outcome: Optional[str] = None
        self.workflow: Optional[str] = None
        self.updated_at: Optional[float] = None

    def record(self, action_type: str, outcome: str) -> None:
        with self._lock:
            self.last_action_type = action_type
            self.last_action_outcome = outcome
            self.workflow = (
                "application_opening"
                if action_type == "open_application"
                else None
            )
            self.updated_at = monotonic()

    def is_application_workflow_active(self) -> bool:
        with self._lock:
            if self.workflow != "application_opening" or self.updated_at is None:
                return False
            if monotonic() - self.updated_at >= self.ttl_seconds:
                self.clear()
                return False
            return True

    def clear(self) -> None:
        with self._lock:
            self.last_action_type = None
            self.last_action_outcome = None
            self.workflow = None
            self.updated_at = None


class PendingActionManager:
    """Thread-safe lifecycle manager for in-memory pending application actions."""

    _AFFIRMATIVES = frozenset({
        "yes",
        "yeah",
        "yep",
        "yup",
        "sure",
        "correct",
        "right",
        "yes please",
        "yeah please",
        "sure please",
        "that's right",
        "thats right",
        "that is right",
        "go ahead",
        "yes go ahead",
        "open it",
        "yes open it",
        "please open it",
        "launch it",
        "yes launch it",
        "do it",
        "confirm",
        "confirmed",
        "ok",
        "okay",
        "yes ok",
        "yes okay",
    })

    _REJECTIONS = frozenset({
        "no",
        "nope",
        "nah",
        "cancel",
        "never mind",
        "nevermind",
        "don't open it",
        "dont open it",
        "do not open it",
        "forget it",
        "leave it",
        "no thanks",
        "no thank you",
        "stop",
        "abort",
        "not now",
        "skip",
    })

    _NEGATION_OR_CONDITIONAL_RE = re.compile(
        r"\b(?:but|don't|dont|do\s+not|never|not|wait|tomorrow|later|"
        r"maybe|instead|something\s+else|i\s+know|already\s+know|if)\b",
        re.IGNORECASE,
    )

    def __init__(self, ttl_seconds: float = 60.0):
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive.")
        self.ttl_seconds = ttl_seconds
        self._lock = RLock()
        self._session_id = uuid4().hex
        self._active: Optional[PendingAction] = None

    @property
    def current_session_id(self) -> str:
        with self._lock:
            return self._session_id

    def reset_session(self) -> str:
        """Start a fresh session ID and discard any pending action from the old session."""
        with self._lock:
            if self._active is not None and self._active.status == "pending":
                self._active.status = "canceled"
            self._active = None
            self._session_id = uuid4().hex
            return self._session_id

    def create(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        original_request: str,
        requested_app_name: str,
        suggested_app_name: Optional[str],
        candidates: list[str] | tuple[str, ...],
        confirmation_type: str,
        candidate_identities: Optional[dict[str, str]] = None,
    ) -> PendingAction:
        """Create a new pending action, canceling any previous pending action."""
        with self._lock:
            if self._active is not None and self._active.status == "pending":
                self._active.status = "canceled"

            now = monotonic()
            clean_candidates = tuple(dict.fromkeys(c for c in candidates if c))
            action = PendingAction(
                action_id=uuid4().hex[:12],
                tool_name=tool_name,
                arguments=dict(arguments),
                original_request=original_request,
                requested_app_name=requested_app_name,
                suggested_app_name=suggested_app_name,
                candidates=clean_candidates,
                confirmation_type=confirmation_type,
                session_id=self._session_id,
                created_at=now,
                expires_at=now + self.ttl_seconds,
                status="pending",
                candidate_identities=dict(candidate_identities or {}),
            )
            self._active = action
            return action

    def get_active(
        self,
        session_id: Optional[str] = None,
    ) -> Optional[PendingAction]:
        """Return the active pending action if still valid and in the current session."""
        with self._lock:
            action = self._active
            if action is None:
                return None

            expected_session = session_id or self._session_id
            if action.session_id != expected_session or action.status != "pending":
                self._active = None
                return None

            if monotonic() >= action.expires_at:
                action.status = "expired"
                self._active = None
                return None

            return action

    def consume(
        self,
        action_id: str,
        session_id: Optional[str] = None,
    ) -> Optional[PendingAction]:
        """Atomically verify and consume a pending action so it can execute at most once."""
        with self._lock:
            action = self.get_active(session_id=session_id)
            if action is None or action.action_id != action_id:
                return None

            action.status = "consumed"
            self._active = None
            return action

    def reject(self, status: str = "rejected") -> Optional[PendingAction]:
        """Mark the active pending action rejected or canceled and clear it."""
        with self._lock:
            action = self._active
            if action is None:
                return None
            if action.status == "pending":
                action.status = status
            self._active = None
            return action

    def clear(self) -> None:
        """Cancel and discard any active pending action."""
        self.reject(status="canceled")

    @staticmethod
    def _normalize_reply(text: str) -> str:
        cleaned = text.strip().casefold().replace("\u2019", "'")
        cleaned = re.sub(r"\s+", " ", cleaned)
        cleaned = cleaned.strip(" .,!?;:\"'")
        return cleaned

    def classify_reply(
        self,
        text: str,
        action: PendingAction,
    ) -> ConfirmationDecision:
        """Conservatively classify a user reply against a pending action."""
        normalized = self._normalize_reply(text)
        if not normalized:
            return ConfirmationDecision(decision="ignore")

        no_commas = re.sub(r"\s+", " ", normalized.replace(",", " ")).strip()

        # 1. Explicit rejection phrases always win.
        if no_commas in self._REJECTIONS:
            return ConfirmationDecision(decision="reject", reason="user_rejected")

        # Explicit negative rejection like "No, open something else." or "Yes, but don't open it."
        if re.match(r"^(?:no|nope|nah)\b", no_commas) or re.search(
            r"\b(?:don't|dont|do\s+not)\s+open\s+it\b",
            no_commas,
        ):
            return ConfirmationDecision(decision="reject", reason="user_rejected_with_detail")

        # 2. Candidate selection (works for both single and multi-candidate pending actions).
        stripped_selection = re.sub(
            r"^(?:(?:yes|yeah|yep|sure|ok|okay|i\s+mean|i\s+meant|select|pick|choose|open|launch|start)[\s,]+)+",
            "",
            normalized,
            flags=re.IGNORECASE,
        )
        stripped_selection = re.sub(
            r"[\s,]+please$",
            "",
            stripped_selection,
            flags=re.IGNORECASE,
        ).strip(" .,!?")

        if stripped_selection and not self._NEGATION_OR_CONDITIONAL_RE.search(normalized):
            for candidate in action.candidates:
                if stripped_selection == candidate.casefold():
                    return ConfirmationDecision(
                        decision="select_candidate",
                        selected_app=candidate,
                    )

        # 3. Never treat hesitant/contradictory/conditional sentences as affirmative.
        if self._NEGATION_OR_CONDITIONAL_RE.search(no_commas):
            return ConfirmationDecision(
                decision="ignore",
                reason="contradictory_or_conditional",
            )

        # 4. Strict whole-utterance affirmative check.
        if no_commas in self._AFFIRMATIVES:
            if len(action.candidates) == 1:
                return ConfirmationDecision(
                    decision="approve",
                    selected_app=action.candidates[0],
                )
            if len(action.candidates) > 1:
                return ConfirmationDecision(
                    decision="clarify_candidate",
                    reason="multiple_candidates",
                )

        return ConfirmationDecision(decision="ignore")
