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
    target_window: Optional[dict[str, Any]] = None
    window_candidates: tuple[dict[str, Any], ...] = ()
    followup_action: Optional[str] = None
    followup_arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConfirmationDecision:
    """Deterministic classification of a user's reply to a pending action."""

    decision: str  # "approve" | "select_candidate" | "select_window" | "reject" | "clarify_candidate" | "ignore"
    selected_app: Optional[str] = None
    selected_window: Optional[dict[str, Any]] = None
    reason: Optional[str] = None


class ActionContext:
    """Lightweight session-scoped tracking of recent application/window workflows."""

    def __init__(self, ttl_seconds: float = 120.0):
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive.")
        self.ttl_seconds = ttl_seconds
        self._lock = RLock()
        self.last_action_type: Optional[str] = None
        self.last_action_outcome: Optional[str] = None
        self.workflow: Optional[str] = None
        self.last_controlled_app: Optional[str] = None
        self.last_controlled_hwnd: Optional[int] = None
        self.updated_at: Optional[float] = None

    def record(
        self,
        action_type: str,
        outcome: str,
        app_name: Optional[str] = None,
        hwnd: Optional[int] = None,
    ) -> None:
        with self._lock:
            self.last_action_type = action_type
            self.last_action_outcome = outcome
            if action_type == "open_application":
                self.workflow = "application_opening"
            elif action_type in (
                "minimize_window",
                "maximize_window",
                "restore_window",
                "focus_window",
                "close_window",
            ):
                self.workflow = "window_control"
            else:
                self.workflow = None

            if action_type == "close_window" and outcome in (
                "close_verified",
                "close_requested",
            ):
                if (
                    app_name
                    and self.last_controlled_app
                    and app_name.casefold() == self.last_controlled_app.casefold()
                ):
                    self.last_controlled_app = None
                    self.last_controlled_hwnd = None
            elif app_name:
                self.last_controlled_app = app_name
                self.last_controlled_hwnd = hwnd

            self.updated_at = monotonic()

    def is_application_workflow_active(self) -> bool:
        with self._lock:
            if self.workflow != "application_opening" or self.updated_at is None:
                return False
            if monotonic() - self.updated_at >= self.ttl_seconds:
                self.clear()
                return False
            return True

    def get_last_controlled_app(self) -> Optional[str]:
        with self._lock:
            if self.last_controlled_app is None or self.updated_at is None:
                return None
            if monotonic() - self.updated_at >= self.ttl_seconds:
                self.clear()
                return None
            return self.last_controlled_app

    def clear(self) -> None:
        with self._lock:
            self.last_action_type = None
            self.last_action_outcome = None
            self.workflow = None
            self.last_controlled_app = None
            self.last_controlled_hwnd = None
            self.updated_at = None


class PendingActionManager:
    """Thread-safe lifecycle manager for in-memory pending application and window actions."""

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
        "close it",
        "yes close it",
        "please close it",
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
        "don't close it",
        "dont close it",
        "do not close it",
        "leave it open",
        "keep it open",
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

    _ORDINAL_MAP = {
        "first": 0,
        "1": 0,
        "one": 0,
        "1st": 0,
        "second": 1,
        "2": 1,
        "two": 1,
        "2nd": 1,
        "third": 2,
        "3": 2,
        "three": 2,
        "3rd": 2,
        "fourth": 3,
        "4": 3,
        "four": 3,
        "4th": 3,
        "fifth": 4,
        "5": 4,
        "five": 4,
        "5th": 4,
        "last": -1,
    }

    def __init__(self, ttl_seconds: float = 60.0):
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive.")
        self.ttl_seconds = ttl_seconds
        self._lock = RLock()
        self._session_id = uuid4().hex
        self._active: Optional[PendingAction] = None
        self._last_expired_type: Optional[str] = None

    @property
    def current_session_id(self) -> str:
        with self._lock:
            return self._session_id

    def reset_session(self) -> str:
        """Start a fresh session ID and discard any pending action from the old session."""
        with self._lock:
            if self._active is not None and self._active.status == "pending":
                self._active.status = "canceled"
            self._last_expired_type = None
            self._active = None
            self._last_expired_type = None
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
        target_window: Optional[dict[str, Any]] = None,
        window_candidates: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        followup_action: Optional[str] = None,
        followup_arguments: Optional[dict[str, Any]] = None,
        ttl_seconds: Optional[float] = None,
    ) -> PendingAction:
        """Create a new pending action, canceling any previous pending action."""
        with self._lock:
            if self._active is not None and self._active.status == "pending":
                self._active.status = "canceled"
            self._last_expired_type = None

            now = monotonic()
            effective_ttl = self.ttl_seconds if ttl_seconds is None else ttl_seconds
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
                expires_at=now + effective_ttl,
                status="pending",
                candidate_identities=dict(candidate_identities or {}),
                target_window=dict(target_window) if target_window else None,
                window_candidates=tuple(dict(w) for w in window_candidates),
                followup_action=followup_action,
                followup_arguments=dict(followup_arguments or {}),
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
                self._last_expired_type = action.confirmation_type
                self._active = None
                return None

            return action

    def consume_expired_close_notice(self, text: str) -> bool:
        """Return True once if user replied affirmatively right after a close expired."""
        with self._lock:
            expired_type = self._last_expired_type
            self._last_expired_type = None
            if expired_type != "close_window":
                return False
            normalized = self._normalize_reply(text)
            no_commas = re.sub(r"\s+", " ", normalized.replace(",", " ")).strip()
            return no_commas in self._AFFIRMATIVES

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

    def _match_window_candidate(
        self,
        normalized: str,
        action: PendingAction,
        active_hwnd: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        candidates = action.window_candidates
        if not candidates:
            return None

        cleaned = re.sub(
            r"^(?:the|number|window|select|pick|choose|close|switch\s+to|focus\s+on|focus|minimize|minimise|maximize|maximise|restore)[\s,]+",
            "",
            normalized,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"[\s,]+(?:one|window|please)$",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()

        if cleaned in ("current", "this", "active") and active_hwnd is not None:
            for cand in candidates:
                if cand.get("hwnd") == active_hwnd:
                    return cand

        if cleaned in self._ORDINAL_MAP:
            idx = self._ORDINAL_MAP[cleaned]
            if -len(candidates) <= idx < len(candidates):
                return candidates[idx]
            return None

        # Check unique case-insensitive title match (strip common filler words).
        title_query = re.sub(
            r"^(?:the\s+)?(?:window\s+)?(?:with\s+(?:title\s+)?)?",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        if len(title_query) >= 2:
            matches = [
                cand
                for cand in candidates
                if title_query in str(cand.get("title", "")).casefold()
            ]
            if len(matches) == 1:
                return matches[0]

        return None

    def classify_reply(
        self,
        text: str,
        action: PendingAction,
        active_hwnd: Optional[int] = None,
    ) -> ConfirmationDecision:
        """Conservatively classify a user reply against a pending action."""
        normalized = self._normalize_reply(text)
        if not normalized:
            return ConfirmationDecision(decision="ignore")

        no_commas = re.sub(r"\s+", " ", normalized.replace(",", " ")).strip()

        # 1. Explicit rejection phrases always win.
        if no_commas in self._REJECTIONS:
            return ConfirmationDecision(decision="reject", reason="user_rejected")

        if re.match(r"^(?:no|nope|nah)\b", no_commas) or re.search(
            r"\b(?:don't|dont|do\s+not)\s+(?:open|close)\s+it\b",
            no_commas,
        ):
            return ConfirmationDecision(decision="reject", reason="user_rejected_with_detail")

        # 2. Multiple-window selection mode.
        if action.confirmation_type == "multiple_windows":
            if self._NEGATION_OR_CONDITIONAL_RE.search(no_commas):
                return ConfirmationDecision(
                    decision="ignore",
                    reason="contradictory_or_conditional",
                )
            selected_win = self._match_window_candidate(
                no_commas,
                action,
                active_hwnd=active_hwnd,
            )
            if selected_win is not None:
                return ConfirmationDecision(
                    decision="select_window",
                    selected_window=selected_win,
                )
            if no_commas in self._AFFIRMATIVES:
                return ConfirmationDecision(
                    decision="clarify_candidate",
                    reason="multiple_windows",
                )
            return ConfirmationDecision(decision="ignore")

        # 3. Candidate selection (for single or multi-candidate app actions).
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

        # 4. Never treat hesitant/contradictory/conditional sentences as affirmative.
        if self._NEGATION_OR_CONDITIONAL_RE.search(no_commas):
            return ConfirmationDecision(
                decision="ignore",
                reason="contradictory_or_conditional",
            )

        # 5. Strict whole-utterance affirmative check.
        if no_commas in self._AFFIRMATIVES:
            if action.confirmation_type == "close_window" and action.target_window is not None:
                return ConfirmationDecision(
                    decision="approve",
                    selected_window=action.target_window,
                    selected_app=action.suggested_app_name,
                )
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
