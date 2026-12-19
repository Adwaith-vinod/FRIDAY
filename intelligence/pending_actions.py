import re
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from time import monotonic
from typing import Any, Optional
from uuid import uuid4


@dataclass
class EntityRecord:
    """Validated, session-scoped entity tracked from actual tool execution results."""

    entity_id: str
    entity_type: str  # "folder" | "file" | "application" | "window"
    name: str
    path: Optional[str]
    originating_operation: str
    created_at: float
    session_id: str = "default"
    is_valid: bool = True
    identity: Optional[str] = None
    parent_name: str = ""
    extension: str = ""

    def to_file_snapshot(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "name": self.name,
            "path": self.path or "",
            "is_dir": self.entity_type == "folder",
            "parent_name": self.parent_name,
            "extension": self.extension,
            "originating_operation": self.originating_operation,
        }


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
    target_file: Optional[dict[str, Any]] = None
    file_candidates: tuple[dict[str, Any], ...] = ()
    followup_action: Optional[str] = None
    followup_arguments: dict[str, Any] = field(default_factory=dict)
    missing_slots: tuple[str, ...] = ()
    slot_prompt: Optional[str] = None
    pending_plan: Optional[dict[str, Any]] = None


@dataclass(frozen=True)
class ConfirmationDecision:
    """Deterministic classification of a user's reply to a pending action."""

    decision: str  # "approve" | "select_candidate" | "select_window" | "select_file" | "fill_slot" | "reject" | "clarify_candidate" | "ignore"
    selected_app: Optional[str] = None
    selected_window: Optional[dict[str, Any]] = None
    selected_file: Optional[dict[str, Any]] = None
    filled_slots: dict[str, Any] = field(default_factory=dict)
    reason: Optional[str] = None


class ActionContext:
    """Session-scoped structured tracking of recent application, window, and filesystem entities."""

    MAX_ENTITIES = 24

    def __init__(self, ttl_seconds: float = 120.0):
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive.")
        self.ttl_seconds = ttl_seconds
        self._lock = RLock()
        self.session_id: str = "default"
        self.last_action_type: Optional[str] = None
        self.last_action_outcome: Optional[str] = None
        self.workflow: Optional[str] = None
        self.last_controlled_app: Optional[str] = None
        self.last_controlled_hwnd: Optional[int] = None
        self.updated_at: Optional[float] = None
        self.selected_file: Optional[dict[str, Any]] = None
        self.recent_files: list[dict[str, Any]] = []
        self.last_file_action: Optional[str] = None
        self.last_source_path: Optional[str] = None
        self.last_destination_path: Optional[str] = None
        self.file_updated_at: Optional[float] = None
        self.last_created_folder: Optional[EntityRecord] = None
        self.last_opened_folder: Optional[EntityRecord] = None
        self.last_selected_folder: Optional[EntityRecord] = None
        self.last_created_file: Optional[EntityRecord] = None
        self.last_opened_file: Optional[EntityRecord] = None
        self.last_selected_file: Optional[EntityRecord] = None
        self.active_project_dir: Optional[EntityRecord] = None
        self._entities: list[EntityRecord] = []

    def set_session_id(self, session_id: str) -> None:
        with self._lock:
            self.session_id = session_id

    @staticmethod
    def _build_fs_identity(path_obj: Path) -> Optional[str]:
        try:
            st = path_obj.lstat()
            return f"{int(getattr(st, 'st_dev', 0))}:{int(getattr(st, 'st_ino', 0))}:{int(getattr(st, 'st_mtime_ns', 0))}"
        except OSError:
            return None

    def _is_entity_live(self, rec: Optional[EntityRecord]) -> bool:
        if rec is None or not rec.is_valid:
            return False
        if rec.session_id != self.session_id:
            return False
        if (monotonic() - rec.created_at) >= self.ttl_seconds:
            rec.is_valid = False
            return False
        if rec.entity_type in ("folder", "file"):
            if not rec.path:
                rec.is_valid = False
                return False
            p = Path(rec.path)
            if not p.exists():
                rec.is_valid = False
                return False
            if rec.entity_type == "folder" and not p.is_dir():
                rec.is_valid = False
                return False
        return True

    def _prune_stale_entities(self) -> None:
        for slot_name in (
            "last_created_folder",
            "last_opened_folder",
            "last_selected_folder",
            "last_created_file",
            "last_opened_file",
            "last_selected_file",
            "active_project_dir",
        ):
            rec = getattr(self, slot_name)
            if rec is not None and not self._is_entity_live(rec):
                setattr(self, slot_name, None)
        self._entities = [e for e in self._entities if self._is_entity_live(e)]

    def record_entity(
        self,
        entity_type: str,
        name: str,
        originating_operation: str,
        path: Optional[str] = None,
        parent_name: str = "",
        extension: str = "",
        identity: Optional[str] = None,
    ) -> EntityRecord:
        with self._lock:
            now = monotonic()
            resolved_identity = identity
            if resolved_identity is None and path and entity_type in ("folder", "file"):
                resolved_identity = self._build_fs_identity(Path(path))
            rec = EntityRecord(
                entity_id=uuid4().hex[:12],
                entity_type=entity_type,
                name=name,
                path=path,
                originating_operation=originating_operation,
                created_at=now,
                session_id=self.session_id,
                is_valid=True,
                identity=resolved_identity,
                parent_name=parent_name,
                extension=extension or (Path(path).suffix.lower() if path and entity_type == "file" else ""),
            )
            self._entities.insert(0, rec)
            if len(self._entities) > self.MAX_ENTITIES:
                self._entities = self._entities[: self.MAX_ENTITIES]

            if entity_type == "folder":
                self.last_selected_folder = rec
                self.active_project_dir = rec
                if originating_operation in ("create_folder", "created_folder"):
                    self.last_created_folder = rec
                elif originating_operation in ("open_file_or_folder", "opened_folder", "open_folder_in_editor", "opened_in_editor"):
                    self.last_opened_folder = rec
            elif entity_type == "file":
                self.last_selected_file = rec
                if originating_operation in ("create_empty_file", "created_file"):
                    self.last_created_file = rec
                elif originating_operation in ("open_file_or_folder", "opened_file"):
                    self.last_opened_file = rec
            return rec

    def invalidate_path(self, target_path: str) -> None:
        if not target_path:
            return
        norm_target = target_path.casefold()
        with self._lock:
            for slot_name in (
                "last_created_folder",
                "last_opened_folder",
                "last_selected_folder",
                "last_created_file",
                "last_opened_file",
                "last_selected_file",
                "active_project_dir",
            ):
                rec = getattr(self, slot_name)
                if rec is not None and rec.path and rec.path.casefold() == norm_target:
                    rec.is_valid = False
                    setattr(self, slot_name, None)
            for rec in self._entities:
                if rec.path and rec.path.casefold() == norm_target:
                    rec.is_valid = False
            self._entities = [e for e in self._entities if e.is_valid]
            if self.selected_file and str(self.selected_file.get("path") or "").casefold() == norm_target:
                self.selected_file = None
            if self.recent_files:
                self.recent_files = [
                    item for item in self.recent_files
                    if str(item.get("path") or "").casefold() != norm_target
                ]

    def update_entity_path(
        self,
        old_path: str,
        new_path: str,
        new_name: Optional[str] = None,
        operation: str = "renamed",
    ) -> None:
        if not old_path or not new_path:
            return
        norm_old = old_path.casefold()
        new_p = Path(new_path)
        resolved_name = new_name or new_p.name
        with self._lock:
            for rec in self._entities:
                if rec.path and rec.path.casefold() == norm_old:
                    rec.path = str(new_p)
                    rec.name = resolved_name
                    rec.parent_name = new_p.parent.name
                    rec.originating_operation = operation
                    rec.created_at = monotonic()
                    rec.identity = self._build_fs_identity(new_p)
            if self.selected_file and str(self.selected_file.get("path") or "").casefold() == norm_old:
                self.selected_file = {
                    **self.selected_file,
                    "name": resolved_name,
                    "path": str(new_p),
                    "parent_name": new_p.parent.name,
                }

    def resolve_folder_entity(
        self,
        ref_kind: str = "any",
        name_hint: Optional[str] = None,
    ) -> Optional[EntityRecord]:
        with self._lock:
            self._prune_stale_entities()
            if name_hint:
                hint_cf = re.sub(r"\s+", " ", name_hint.strip()).casefold()
                for rec in self._entities:
                    if rec.entity_type == "folder" and rec.name.casefold() == hint_cf:
                        return rec
                return None

            if ref_kind == "created":
                return self.last_created_folder if self._is_entity_live(self.last_created_folder) else None
            if ref_kind == "opened":
                return self.last_opened_folder if self._is_entity_live(self.last_opened_folder) else None

            candidates = [
                rec
                for rec in (
                    self.last_created_folder,
                    self.last_opened_folder,
                    self.last_selected_folder,
                    self.active_project_dir,
                )
                if rec is not None and self._is_entity_live(rec)
            ]
            if not candidates:
                candidates = [e for e in self._entities if e.entity_type == "folder"]
            if not candidates:
                return None
            return max(candidates, key=lambda r: r.created_at)

    def resolve_file_entity(
        self,
        ref_kind: str = "any",
        name_hint: Optional[str] = None,
    ) -> Optional[EntityRecord]:
        with self._lock:
            self._prune_stale_entities()
            if name_hint:
                hint_cf = name_hint.strip().casefold()
                for rec in self._entities:
                    if rec.entity_type == "file" and rec.name.casefold() == hint_cf:
                        return rec
                for rec in self._entities:
                    if rec.entity_type == "file" and hint_cf in rec.name.casefold():
                        return rec
                return None

            if ref_kind == "created":
                return self.last_created_file if self._is_entity_live(self.last_created_file) else None
            if ref_kind == "opened":
                return self.last_opened_file if self._is_entity_live(self.last_opened_file) else None

            candidates = [
                rec
                for rec in (
                    self.last_created_file,
                    self.last_opened_file,
                    self.last_selected_file,
                )
                if rec is not None and self._is_entity_live(rec)
            ]
            if not candidates:
                candidates = [e for e in self._entities if e.entity_type == "file"]
            if not candidates:
                return None
            return max(candidates, key=lambda r: r.created_at)

    def resolve_entity_by_name(
        self,
        name: str,
        entity_type: Optional[str] = None,
    ) -> Optional[EntityRecord]:
        if not name:
            return None
        target_cf = name.strip().casefold()
        with self._lock:
            self._prune_stale_entities()
            for rec in self._entities:
                if entity_type and rec.entity_type != entity_type:
                    continue
                if rec.name.casefold() == target_cf:
                    return rec
            return None

    def get_most_recent_fs_entity(self) -> Optional[EntityRecord]:
        with self._lock:
            self._prune_stale_entities()
            fs = [e for e in self._entities if e.entity_type in ("folder", "file")]
            return max(fs, key=lambda r: r.created_at) if fs else None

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
                self.record_entity(
                    entity_type="application",
                    name=app_name,
                    originating_operation=action_type,
                    identity=str(hwnd) if hwnd is not None else None,
                )

            self.updated_at = monotonic()

    def record_file_context(
        self,
        action_type: str,
        selected_file: Optional[dict[str, Any]] = None,
        recent_files: Optional[list[dict[str, Any]]] = None,
        source_path: Optional[str] = None,
        destination_path: Optional[str] = None,
    ) -> None:
        with self._lock:
            self.last_action_type = action_type
            self.workflow = "file_management"
            self.last_file_action = action_type
            if selected_file is not None:
                if not selected_file:
                    self.selected_file = None
                else:
                    self.selected_file = dict(selected_file)
                    sel_path = str(selected_file.get("path") or "")
                    sel_name = str(selected_file.get("name") or (Path(sel_path).name if sel_path else ""))
                    is_dir = bool(selected_file.get("is_dir"))
                    if sel_path and sel_name:
                        self.record_entity(
                            entity_type="folder" if is_dir else "file",
                            name=sel_name,
                            originating_operation=action_type,
                            path=sel_path,
                            parent_name=str(selected_file.get("parent_name") or ""),
                        )
            if recent_files is not None:
                self.recent_files = [dict(f) for f in recent_files]
            if source_path is not None:
                self.last_source_path = source_path
            if destination_path is not None:
                self.last_destination_path = destination_path
            self.file_updated_at = monotonic()

    def _expire_file_if_stale(self) -> None:
        if self.file_updated_at is not None and (monotonic() - self.file_updated_at >= self.ttl_seconds):
            self.selected_file = None
            self.recent_files = []
            self.last_file_action = None
            self.last_source_path = None
            self.last_destination_path = None
            self.file_updated_at = None

    def get_selected_file(self) -> Optional[dict[str, Any]]:
        with self._lock:
            self._expire_file_if_stale()
            self._prune_stale_entities()
            if self.selected_file is not None:
                p = str(self.selected_file.get("path") or "")
                if p and not Path(p).exists():
                    self.selected_file = None
                else:
                    return dict(self.selected_file)
            recent = self.get_most_recent_fs_entity()
            return recent.to_file_snapshot() if recent else None

    def get_recent_files(self) -> list[dict[str, Any]]:
        with self._lock:
            self._expire_file_if_stale()
            return [dict(f) for f in self.recent_files]

    def check_pronoun_ambiguity(self) -> Optional[tuple[str, str]]:
        """Return (app_name, file_name) if 'it' could ambiguously refer to both app and file."""
        with self._lock:
            app_name = self.get_last_controlled_app()
            sel_file = self.get_selected_file()
            if (
                app_name
                and sel_file
                and self.updated_at is not None
                and self.file_updated_at is not None
                and abs(self.updated_at - self.file_updated_at) <= 60.0
            ):
                # If user just created a folder/file after opening/controlling an app,
                # 'it' uniquely refers to the newly created object, not the older app.
                if (
                    self.last_file_action in ("create_folder", "create_empty_file", "created_folder", "created_file")
                    and self.file_updated_at >= self.updated_at
                ):
                    return None
                return app_name, str(sel_file.get("name") or "that file")
            return None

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
                self.last_controlled_app = None
                self.last_controlled_hwnd = None
                self.updated_at = None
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
            self.selected_file = None
            self.recent_files = []
            self.last_file_action = None
            self.last_source_path = None
            self.last_destination_path = None
            self.file_updated_at = None
            self.last_created_folder = None
            self.last_opened_folder = None
            self.last_selected_folder = None
            self.last_created_file = None
            self.last_opened_file = None
            self.last_selected_file = None
            self.active_project_dir = None
            self._entities.clear()


class PendingActionManager:
    """Thread-safe lifecycle manager for in-memory pending application, window, and file actions."""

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
        "move it",
        "yes move it",
        "rename it",
        "yes rename it",
        "delete it",
        "yes delete it",
        "recycle it",
        "move it to the recycle bin",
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
        "forget that request",
        "don't do it",
        "dont do it",
        "do not do it",
        "don't open it",
        "dont open it",
        "do not open it",
        "don't close it",
        "dont close it",
        "do not close it",
        "leave it open",
        "keep it open",
        "don't delete it",
        "dont delete it",
        "do not delete it",
        "don't move it",
        "dont move it",
        "do not move it",
        "don't rename it",
        "dont rename it",
        "do not rename it",
        "keep it",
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

    _EXT_SELECTION_MAP = {
        "pdf": {".pdf"},
        "word": {".docx", ".doc"},
        "docx": {".docx"},
        "doc": {".doc"},
        "excel": {".xlsx", ".xls", ".xlsm", ".csv"},
        "python": {".py"},
        "text": {".txt"},
        "txt": {".txt"},
        "markdown": {".md"},
        "md": {".md"},
    }

    _CONFIRMATION_NOTICE_TYPES = frozenset({
        "close_window",
        "move_file",
        "rename_file",
        "recycle_file",
    })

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
        target_file: Optional[dict[str, Any]] = None,
        file_candidates: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        followup_action: Optional[str] = None,
        followup_arguments: Optional[dict[str, Any]] = None,
        missing_slots: tuple[str, ...] = (),
        slot_prompt: Optional[str] = None,
        pending_plan: Optional[dict[str, Any]] = None,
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
                target_file=dict(target_file) if target_file else None,
                file_candidates=tuple(dict(f) for f in file_candidates),
                followup_action=followup_action,
                followup_arguments=dict(followup_arguments or {}),
                missing_slots=tuple(missing_slots),
                slot_prompt=slot_prompt,
                pending_plan=dict(pending_plan) if pending_plan else None,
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
        """Return True once if user replied affirmatively right after a close or file confirmation expired."""
        with self._lock:
            expired_type = self._last_expired_type
            self._last_expired_type = None
            if expired_type not in self._CONFIRMATION_NOTICE_TYPES:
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

    def _match_file_candidate(
        self,
        normalized: str,
        action: PendingAction,
    ) -> Optional[dict[str, Any]]:
        candidates = action.file_candidates
        if not candidates:
            return None

        cleaned = re.sub(
            r"^(?:the|number|file|folder|document|select|pick|choose|open)[\s,]+",
            "",
            normalized,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"[\s,]+(?:one|version|file|folder|please)$",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()

        # 1. Latest / oldest / most recently modified
        if cleaned in ("latest", "newest", "most recent", "recent"):
            ranked = sorted(
                candidates,
                key=lambda c: float(c.get("modified_ts") or 0.0),
                reverse=True,
            )
            return ranked[0] if ranked else None

        if cleaned in ("oldest", "earliest", "first version"):
            ranked = sorted(
                candidates,
                key=lambda c: float(c.get("modified_ts") or 0.0),
            )
            return ranked[0] if ranked else None

        # 2. Ordinals ("the first one", "number three")
        if cleaned in self._ORDINAL_MAP:
            idx = self._ORDINAL_MAP[cleaned]
            if -len(candidates) <= idx < len(candidates):
                return candidates[idx]
            return None

        # 3. Folder / type / extension filters ("the PDF version", "the one in Downloads")
        loc_match = re.match(r"^(?:one\s+)?(?:in|on)\s+(?:the\s+)?(.+)$", cleaned, re.IGNORECASE)
        if loc_match:
            loc_q = loc_match.group(1).strip().casefold()
            matches = [
                cand
                for cand in candidates
                if loc_q == str(cand.get("parent_name", "")).casefold()
                or loc_q in str(cand.get("path", "")).casefold()
            ]
            if len(matches) == 1:
                return matches[0]

        if cleaned in self._EXT_SELECTION_MAP:
            exts = self._EXT_SELECTION_MAP[cleaned]
            matches = [
                cand
                for cand in candidates
                if str(cand.get("extension", "")).lower() in exts
            ]
            if len(matches) == 1:
                return matches[0]

        if cleaned == "folder":
            matches = [cand for cand in candidates if cand.get("is_dir")]
            if len(matches) == 1:
                return matches[0]

        # 4. Unique matching filename or stem
        if len(cleaned) >= 2:
            exact = [
                cand
                for cand in candidates
                if cleaned == str(cand.get("name", "")).casefold()
                or cleaned == Path(str(cand.get("name", ""))).stem.casefold()
            ]
            if len(exact) == 1:
                return exact[0]

            partial = [
                cand
                for cand in candidates
                if cleaned in str(cand.get("name", "")).casefold()
            ]
            if len(partial) == 1:
                return partial[0]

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
            r"\b(?:don't|dont|do\s+not)\s+(?:open|close|delete|move|rename|remove|create|do)\s+it\b",
            no_commas,
        ):
            return ConfirmationDecision(decision="reject", reason="user_rejected_with_detail")

        # 1.5 Multi-turn slot filling (missing folder_name, file_name, destination_location, new_name, location).
        if action.confirmation_type == "slot_filling" and action.missing_slots:
            if self._NEGATION_OR_CONDITIONAL_RE.search(no_commas):
                return ConfirmationDecision(decision="ignore", reason="contradictory_or_conditional")

            # Do not treat a full new question or conversational shift as a literal file/folder name!
            if text.strip().endswith("?") or re.match(
                r"^(?:what|why|how|when|where|who|explain|describe|tell\s+me|can\s+you|could\s+you|do\s+you|check|verify|search)\b",
                no_commas,
                re.IGNORECASE,
            ):
                return ConfirmationDecision(decision="ignore", reason="new_question_or_topic")

            current_slot = action.missing_slots[0]
            raw_clean = text.strip().strip(" .,?!\"'")

            if current_slot == "folder_name":
                if re.search(r"\b(?:default(?:\s+name)?|use\s+a?\s*default|any\s+name)\b", no_commas):
                    return ConfirmationDecision(
                        decision="fill_slot",
                        filled_slots={"use_default_name": True},
                    )
                val = re.sub(
                    r"^(?:call\s+it|name\s+it|make\s+it|use|the\s+name\s+is)\s+",
                    "",
                    raw_clean,
                    flags=re.IGNORECASE,
                ).strip(" \"'.,?!")
                if val and len(val) <= 80:
                    return ConfirmationDecision(
                        decision="fill_slot",
                        filled_slots={"folder_name": val},
                    )
                return ConfirmationDecision(decision="ignore")

            if current_slot == "file_name":
                val = re.sub(
                    r"^(?:call\s+it|name\s+it|make\s+it|use|the\s+name\s+is)\s+",
                    "",
                    raw_clean,
                    flags=re.IGNORECASE,
                ).strip(" \"'.,?!")
                if val and len(val) <= 80:
                    # Preserve requested category extension without duplicating existing extension.
                    cat_ext = {
                        "text": ".txt",
                        "python": ".py",
                        "markdown": ".md",
                        "json": ".json",
                        "html": ".html",
                        "css": ".css",
                        "javascript": ".js",
                        "js": ".js",
                        "typescript": ".ts",
                        "ts": ".ts",
                        "csv": ".csv",
                        "yaml": ".yaml",
                        "yml": ".yml",
                        "log": ".log",
                    }.get(
                        str(action.arguments.get("file_category") or "").casefold(),
                        "",
                    )
                    if cat_ext and not Path(val).suffix:
                        val = f"{val}{cat_ext}"
                    return ConfirmationDecision(
                        decision="fill_slot",
                        filled_slots={"file_name": val},
                    )
                return ConfirmationDecision(decision="ignore")

            if current_slot in ("location", "destination_location"):
                loc_val = re.sub(
                    r"^(?:to|in|into|inside|on)\s+(?:my\s+|the\s+)?",
                    "",
                    raw_clean,
                    flags=re.IGNORECASE,
                ).strip(" \"'.,?!")
                if loc_val and len(loc_val) <= 80:
                    return ConfirmationDecision(
                        decision="fill_slot",
                        filled_slots={current_slot: loc_val},
                    )
                return ConfirmationDecision(decision="ignore")

            if current_slot == "new_name":
                val = re.sub(
                    r"^(?:to|call\s+it|rename\s+it\s+to|name\s+it|make\s+it)\s+",
                    "",
                    raw_clean,
                    flags=re.IGNORECASE,
                ).strip(" \"'.,?!")
                if val and len(val) <= 80:
                    # Preserve original file extension if user omitted it on rename.
                    src_path = str(action.arguments.get("source_path") or "")
                    if src_path and "." not in Path(val).name:
                        src_p = Path(src_path)
                        if not (action.target_file or {}).get("is_dir") and src_p.suffix:
                            val = f"{val}{src_p.suffix}"
                    return ConfirmationDecision(
                        decision="fill_slot",
                        filled_slots={"new_name": val},
                    )
                return ConfirmationDecision(decision="ignore")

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

        # 2.5 Multiple-file selection mode.
        if action.confirmation_type == "multiple_files":
            if self._NEGATION_OR_CONDITIONAL_RE.search(no_commas):
                return ConfirmationDecision(
                    decision="ignore",
                    reason="contradictory_or_conditional",
                )
            selected_file = self._match_file_candidate(no_commas, action)
            if selected_file is not None:
                return ConfirmationDecision(
                    decision="select_file",
                    selected_file=selected_file,
                )
            if no_commas in self._AFFIRMATIVES:
                return ConfirmationDecision(
                    decision="clarify_candidate",
                    reason="multiple_files",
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
            if action.confirmation_type in ("move_file", "rename_file", "recycle_file") and action.target_file is not None:
                return ConfirmationDecision(
                    decision="approve",
                    selected_file=action.target_file,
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
