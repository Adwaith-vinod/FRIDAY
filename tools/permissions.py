import os
import secrets
from dataclasses import dataclass, field
from threading import RLock
from time import monotonic
from typing import Any, Optional

from tools.registry import (
    PermissionLevel,
    Tool,
)


@dataclass(frozen=True)
class PermissionDecision:

    allowed: bool
    reason: str


@dataclass
class ConfirmationAuthorization:
    """Internal single-use authorization bound to an exact confirmed window target."""

    tool_name: str
    target_hwnd: int
    target_pid: int
    target_create_time: float
    target_thread_id: int
    target_process_name: str
    session_id: str
    expires_at: float
    token: str = field(default_factory=lambda: secrets.token_urlsafe(16), repr=False)
    consumed: bool = False


@dataclass
class FileConfirmationAuthorization:
    """Internal single-use authorization bound to exact file source, destination, and OS identity."""

    tool_name: str
    canonical_source: str
    canonical_destination: str
    expected_st_dev: Optional[int]
    expected_st_ino: Optional[int]
    expected_mtime_ns: Optional[int]
    session_id: str
    expires_at: float
    token: str = field(default_factory=lambda: secrets.token_urlsafe(16), repr=False)
    consumed: bool = False


class PermissionManager:

    ALLOWED_SAFE_ACTIONS = frozenset({
        "open_application",
        "minimize_window",
        "maximize_window",
        "restore_window",
        "focus_window",
        "show_desktop",
        "switch_previous_window",
        "open_file_or_folder",
        "open_folder_in_editor",
        "reveal_in_explorer",
        "create_folder",
        "create_empty_file",
        "copy_file_or_folder",
    })

    ALLOWED_CONFIRMATION_TOOLS = frozenset({
        "close_window",
        "move_file_or_folder",
        "rename_file_or_folder",
        "recycle_file_or_folder",
    })

    def __init__(self):
        self._lock = RLock()

    def issue_close_authorization(
        self,
        window_snapshot: dict[str, Any],
        session_id: str,
        ttl_seconds: float = 30.0,
    ) -> ConfirmationAuthorization:
        """Create a single-use, target-bound close authorization (internal only)."""
        return ConfirmationAuthorization(
            tool_name="close_window",
            target_hwnd=int(window_snapshot["hwnd"]),
            target_pid=int(window_snapshot["pid"]),
            target_create_time=float(window_snapshot.get("process_create_time", 0.0)),
            target_thread_id=int(window_snapshot.get("thread_id", 0)),
            target_process_name=str(window_snapshot.get("process_name", "")),
            session_id=session_id,
            expires_at=monotonic() + ttl_seconds,
        )

    def issue_file_authorization(
        self,
        tool_name: str,
        source_path: str,
        destination_path: str = "",
        identity: Optional[dict[str, Any]] = None,
        session_id: str = "",
        ttl_seconds: float = 30.0,
    ) -> FileConfirmationAuthorization:
        """Create a single-use authorization bound to canonical paths and OS file identity."""
        ident = identity or {}
        return FileConfirmationAuthorization(
            tool_name=tool_name,
            canonical_source=str(source_path),
            canonical_destination=str(destination_path or ""),
            expected_st_dev=int(ident["st_dev"]) if ident.get("st_dev") is not None else None,
            expected_st_ino=int(ident["st_ino"]) if ident.get("st_ino") is not None else None,
            expected_mtime_ns=int(ident["st_mtime_ns"]) if ident.get("st_mtime_ns") is not None else None,
            session_id=session_id,
            expires_at=monotonic() + ttl_seconds,
        )

    def _evaluate_file_confirmation(
        self,
        tool: Tool,
        authorization: FileConfirmationAuthorization,
        arguments: Optional[dict[str, Any]],
        session_id: Optional[str],
    ) -> PermissionDecision:
        with self._lock:
            if authorization.consumed:
                return PermissionDecision(
                    allowed=False,
                    reason="Confirmation authorization was already used.",
                )

            if authorization.tool_name != tool.name:
                return PermissionDecision(
                    allowed=False,
                    reason="Confirmation authorization does not match tool.",
                )

            if monotonic() >= authorization.expires_at:
                return PermissionDecision(
                    allowed=False,
                    reason="Confirmation authorization has expired.",
                )

            if session_id is not None and authorization.session_id != session_id:
                return PermissionDecision(
                    allowed=False,
                    reason="Confirmation authorization belongs to another session.",
                )

            args = arguments or {}
            arg_src = os.path.normcase(str(args.get("source_path", "")))
            auth_src = os.path.normcase(authorization.canonical_source)
            if not arg_src or arg_src != auth_src:
                return PermissionDecision(
                    allowed=False,
                    reason="Confirmation source path mismatch.",
                )

            if authorization.canonical_destination:
                arg_dest = os.path.normcase(str(args.get("destination_path", "")))
                auth_dest = os.path.normcase(authorization.canonical_destination)
                if arg_dest != auth_dest:
                    return PermissionDecision(
                        allowed=False,
                        reason="Confirmation destination path mismatch.",
                    )

            arg_ident = args.get("expected_identity") or {}
            if (
                authorization.expected_st_ino is not None
                and arg_ident.get("st_ino") != authorization.expected_st_ino
            ) or (
                authorization.expected_mtime_ns is not None
                and arg_ident.get("st_mtime_ns") != authorization.expected_mtime_ns
            ):
                return PermissionDecision(
                    allowed=False,
                    reason="Confirmation file identity mismatch.",
                )

            authorization.consumed = True
            return PermissionDecision(
                allowed=True,
                reason="Confirmed single-use file action authorized.",
            )

    def evaluate(
        self,
        tool: Tool,
        authorization: Optional[ConfirmationAuthorization | FileConfirmationAuthorization] = None,
        arguments: Optional[dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> PermissionDecision:
        if tool.permission == PermissionLevel.READ_ONLY:
            return PermissionDecision(
                allowed=True,
                reason="Read-only operation allowed.",
            )

        if tool.permission == PermissionLevel.SAFE_ACTION:
            if tool.name in self.ALLOWED_SAFE_ACTIONS:
                return PermissionDecision(
                    allowed=True,
                    reason="Approved safe action.",
                )

            return PermissionDecision(
                allowed=False,
                reason="Safe action is not enabled.",
            )

        if tool.permission == PermissionLevel.CONFIRMATION_REQUIRED:
            if tool.name not in self.ALLOWED_CONFIRMATION_TOOLS:
                return PermissionDecision(
                    allowed=False,
                    reason="Confirmation-required operation is not enabled.",
                )

            if isinstance(authorization, FileConfirmationAuthorization):
                return self._evaluate_file_confirmation(tool, authorization, arguments, session_id)

            if not isinstance(authorization, ConfirmationAuthorization):
                return PermissionDecision(
                    allowed=False,
                    reason="User confirmation is required.",
                )

            with self._lock:
                if authorization.consumed:
                    return PermissionDecision(
                        allowed=False,
                        reason="Confirmation authorization was already used.",
                    )

                if authorization.tool_name != tool.name:
                    return PermissionDecision(
                        allowed=False,
                        reason="Confirmation authorization does not match tool.",
                    )

                if monotonic() >= authorization.expires_at:
                    return PermissionDecision(
                        allowed=False,
                        reason="Confirmation authorization has expired.",
                    )

                if session_id is not None and authorization.session_id != session_id:
                    return PermissionDecision(
                        allowed=False,
                        reason="Confirmation authorization belongs to another session.",
                    )

                args = arguments or {}
                if (
                    args.get("hwnd") != authorization.target_hwnd
                    or args.get("expected_pid") != authorization.target_pid
                    or abs(
                        float(args.get("expected_create_time", 0.0))
                        - authorization.target_create_time
                    )
                    > 1e-3
                    or int(args.get("expected_thread_id", 0))
                    != authorization.target_thread_id
                    or str(args.get("expected_process_name", "")).casefold()
                    != authorization.target_process_name.casefold()
                ):
                    return PermissionDecision(
                        allowed=False,
                        reason="Confirmation target identity mismatch.",
                    )

                authorization.consumed = True
                return PermissionDecision(
                    allowed=True,
                    reason="Confirmed single-use action authorized.",
                )

        return PermissionDecision(
            allowed=False,
            reason="This operation is restricted.",
        )
