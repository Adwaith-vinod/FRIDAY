import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from threading import Event, RLock
from time import perf_counter
from typing import Iterator, Optional
from uuid import uuid4

from intelligence.command_router import CommandRouter
from intelligence.context_manager import (
    ContextBudgetManager,
    ContextToolSelector,
)
from intelligence.llm import (
    LLMStreamMetrics,
    LocalLLM,
    _ThinkingFilter,
)
from intelligence.pending_actions import (
    ActionContext,
    PendingAction,
    PendingActionManager,
)
from intelligence.response_formatter import ResponseFormatter
from tools.executor import ToolExecutor, ToolResult
from tools.registry import PermissionLevel, ToolRegistry


AGENT_INSTRUCTIONS = """
You are FRIDAY, Adwaith Vinod's desktop assistant. Follow these rules:
- Use provided read-only tools for live system, application, process, or file/folder facts; never invent availability, statistics, or results.
- Conversation history never overrides current capabilities, permissions, or fresh tool results.
- Application discovery, app launching, window control, file/folder search, creation, copying, moving/renaming/Recycle Bin (with confirmation), and Mute interruption are all supported.
- Never attempt to call SAFE_ACTION or CONFIRMATION_REQUIRED tools (opening, creating, copying, moving, renaming, closing, deleting); those go through deterministic routing.
- Inspect both tool success and data.status; never claim an action succeeded unless executed cleanly in this turn.
- Keep spoken replies concise, natural, and accurate with correct units and friendly names.
""".strip()


@dataclass
class AgentResult:

    response: str

    tool_results: list[ToolResult] = field(
        default_factory=list
    )

    iterations: int = 0

    execution_time_s: float = 0.0


class FridayAgent:

    _UNGROUNDED_APP_CLAIM_RE = re.compile(
        r"(?:couldn't find (?:an application|that application|[\w\s\"']+) in the (?:system )?catalogue|"
        r"not found in the (?:system )?catalogue|"
        r"desktop(?: application)? control (?:is not|isn't) available|"
        r"\b(?:i've opened|i have opened|i've closed|i have closed|opening [a-z0-9 ]+\.$))",
        re.IGNORECASE,
    )

    _UNGROUNDED_FILE_CLAIM_RE = re.compile(
        r"(?:couldn't find (?:the )?(?:folder|file|directory|document)\s+[\w\s\"']+|"
        r"couldn't find [\w\s\"']+ (?:on|in) (?:your |the )?(?:desktop|downloads|documents|drive|pc|computer)|"
        r"i (?:can't|cannot) create folders inside|"
        r"i (?:can't|cannot) open (?:that |the )?folder|"
        r"i (?:can't|cannot) access (?:or navigate )?drives|"
        r"unable to (?:access|navigate) drives|"
        r"file management (?:is not|isn't) available|"
        r"\b(?:i've created|i have created|created the folder|i've moved|i've renamed|i've deleted)\b)",
        re.IGNORECASE,
    )

    _UNGROUNDED_ACTION_COMPLETION_RE = re.compile(
        r"(?:^(?:i(?:'ve| have)\s+)?(?:successfully\s+)?(?:created|made|added|opened|launched|started|moved|copied|renamed|deleted|recycled|closed|minimized|maximised|maximized|restored|switched\s+to)\b|"
        r"\b(?:switching\s+(?:back\s+|over\s+)?to|bringing\s+.+\s+to\s+the\s+front)\b|"
        r"\byou(?:'re| are)\s+(?:now\s+)?(?:back\s+)?in\s+[a-z0-9 ]+|"
        r"\b(?:has been|was)\s+(?:created|opened|moved|renamed|deleted|recycled|closed)\b)",
        re.IGNORECASE,
    )

    _UNGROUNDED_LIVE_STATE_RE = re.compile(
        r"\b(?:is\s+(?:currently\s+|already\s+|now\s+)?(?:active|open|running|minimized|minimised|maximized|maximised|in\s+focus|in\s+the\s+foreground|closed)|"
        r"you(?:'re| are)\s+(?:now\s+)?(?:back\s+)?in\s+[a-z0-9 ]+)\b",
        re.IGNORECASE,
    )

    _ACTION_EXECUTION_TOOLS = frozenset({
        "open_application",
        "minimize_window",
        "maximize_window",
        "restore_window",
        "focus_window",
        "close_window",
        "show_desktop",
        "switch_previous_window",
        "open_file_or_folder",
        "open_folder_in_editor",
        "reveal_in_explorer",
        "create_folder",
        "create_empty_file",
        "copy_file_or_folder",
        "move_file_or_folder",
        "rename_file_or_folder",
        "recycle_file_or_folder",
        "move_or_rename_item",
        "recycle_item",
    })

    _VERIFIED_ACTION_STATUSES = frozenset({
        "created_folder",
        "created_file",
        "opened_file",
        "opened_folder",
        "opened_in_editor",
        "revealed",
        "copied",
        "moved",
        "renamed",
        "recycled",
        "launch_requested",
        "focused",
        "minimized",
        "maximized",
        "restored",
        "close_requested",
        "close_verified",
        "desktop_shown",
        "switched",
    })

    _APP_INSPECTION_TOOLS = frozenset({
        "find_application",
        "open_application",
        "get_application_status",
        "get_application_window_status",
        "list_open_applications",
        "minimize_window",
        "maximize_window",
        "restore_window",
        "focus_window",
        "prepare_close_window",
        "close_window",
    })

    _FILE_INSPECTION_TOOLS = frozenset({
        "search_files",
        "list_directory",
        "get_file_info",
        "resolve_known_folder",
        "open_file_or_folder",
        "open_folder_in_editor",
        "create_folder",
        "create_empty_file",
        "copy_file_or_folder",
        "move_or_rename_item",
        "recycle_item",
    })

    _ORDINAL_LABELS = {
        0: "first",
        1: "second",
        2: "third",
        3: "fourth",
        4: "fifth",
    }

    _CLOSE_TTL_SECONDS = 30.0

    def __init__(
        self,
        llm: LocalLLM,
        registry: ToolRegistry,
        executor: ToolExecutor,
        max_iterations: int = 3,
        max_tool_calls: int = 6,
        command_router: Optional[CommandRouter] = None,
        pending_actions: Optional[PendingActionManager] = None,
        action_context: Optional[ActionContext] = None,
        window_manager=None,
        file_manager=None,
    ):
        if max_iterations <= 0:
            raise ValueError("max_iterations must be positive.")

        if max_tool_calls <= 0:
            raise ValueError("max_tool_calls must be positive.")

        self.llm = llm
        self.registry = registry
        self.executor = executor
        self.max_iterations = max_iterations
        self.max_tool_calls = max_tool_calls

        self.command_router = (
            command_router
            if command_router is not None
            else CommandRouter()
        )
        self.pending_actions = (
            pending_actions
            if pending_actions is not None
            else PendingActionManager()
        )
        self.action_context = (
            action_context
            if action_context is not None
            else ActionContext()
        )
        self.window_manager = window_manager
        self.file_manager = file_manager
        self._response_lock = RLock()
        self._active_response_id: Optional[str] = None

    def _begin_response(self, response_id: Optional[str] = None) -> str:
        rid = response_id or uuid4().hex[:10]
        with self._response_lock:
            self._active_response_id = rid
        return rid

    def _is_cancelled(
        self,
        response_id: Optional[str],
        cancel_event: Optional[Event],
    ) -> bool:
        if cancel_event is not None and cancel_event.is_set():
            return True
        if response_id is not None:
            with self._response_lock:
                if self._active_response_id != response_id:
                    return True
        return False

    def reset_session(self) -> None:
        """Clear pending actions and recent action workflow state across session transitions."""
        with self._response_lock:
            self._active_response_id = None
        self.pending_actions.reset_session()
        self.action_context.clear()
        if self.window_manager is not None:
            reset_hist = getattr(self.window_manager, "reset_window_history", None)
            if callable(reset_hist):
                reset_hist()

    def on_interrupted(self) -> None:
        """Invalidate active response ID and pending confirmation when user interrupts with Mute."""
        with self._response_lock:
            self._active_response_id = None
        self.pending_actions.clear()

    def _build_messages(
        self,
        text: str,
        include_agent_instructions: bool = True,
    ) -> list[dict]:
        messages = self.llm._build_messages(text)
        if include_agent_instructions and AGENT_INSTRUCTIONS:
            messages[0]["content"] = messages[0]["content"] + "\n\n" + AGENT_INSTRUCTIONS
        return messages

    def _clean_response(
        self,
        text: str,
    ) -> str:
        thinking_filter = _ThinkingFilter()
        return (
            thinking_filter.feed(text)
            + thinking_filter.flush()
        ).strip()

    def _get_read_only_schemas(
        self,
    ) -> list[dict]:
        return [
            tool.to_schema()
            for tool in self.registry.list_tools()
            if tool.permission == PermissionLevel.READ_ONLY
        ]

    @staticmethod
    def _log_tool_outcome(result: ToolResult) -> None:
        exec_label = "successful" if result.success else "failed"
        print(
            f"[TOOL] {result.tool_name} | "
            f"Execution: {exec_label} | "
            f"Success: {result.success} | "
            f"Time: {result.execution_time_s:.3f}s"
        )
        if result.action_outcome:
            print(f"[ACTION] Outcome: {result.action_outcome}")

    def _execute_direct_command(
        self,
        tool_name: str,
        arguments: dict,
        authorization=None,
    ) -> ToolResult:
        print(f"[ROUTER] Direct command: {tool_name}")
        # Avoid printing window handles or internal authorization details if any.
        safe_args = {
            k: v
            for k, v in arguments.items()
            if k not in ("expected_create_time", "expected_thread_id", "expected_executable_path")
        }
        print(f"[ROUTER] Arguments: {safe_args}")

        if authorization is not None:
            result = self.executor.execute(
                name=tool_name,
                arguments=arguments,
                authorization=authorization,
                session_id=self.pending_actions.current_session_id,
            )
        else:
            result = self.executor.execute(
                name=tool_name,
                arguments=arguments,
            )

        self._log_tool_outcome(result)
        return result

    def _execute_agent_tool(
        self,
        name: str,
        arguments: dict,
    ) -> ToolResult:
        if not self.registry.exists(name):
            return ToolResult(
                success=False,
                tool_name=name,
                error="Unknown tool.",
            )

        tool = self.registry.get(name)

        # The LLM fallback may only execute read-only tools.
        # Desktop actions must use an authorized route.
        if tool.permission != PermissionLevel.READ_ONLY:
            print(f"[SECURITY] Blocked agent action: {name}")
            return ToolResult(
                success=False,
                tool_name=name,
                error="This action requires an explicit authorized command.",
            )

        return self.executor.execute(
            name=name,
            arguments=arguments,
        )

    def _create_close_confirmation(
        self,
        original_text: str,
        requested_app_name: str,
        win_snap: dict,
        ordinal_label: Optional[str] = None,
    ) -> str:
        app_display = win_snap.get("application") or requested_app_name
        extra = {"ordinal_label": ordinal_label} if ordinal_label else {}
        self.pending_actions.create(
            tool_name="close_window",
            arguments={
                "app_name": app_display,
                "hwnd": win_snap["hwnd"],
                "expected_pid": win_snap["pid"],
                "expected_create_time": win_snap.get("process_create_time", 0.0),
                "expected_thread_id": win_snap.get("thread_id", 0),
                "expected_process_name": win_snap.get("process_name", ""),
                "expected_executable_path": win_snap.get("executable_path", ""),
            },
            original_request=original_text,
            requested_app_name=requested_app_name,
            suggested_app_name=app_display,
            candidates=[app_display],
            confirmation_type="close_window",
            target_window=win_snap,
            followup_arguments=extra,
            ttl_seconds=self._CLOSE_TTL_SECONDS,
        )
        if ordinal_label:
            return f"Should I close the {ordinal_label} {app_display} window?"
        return f"Should I close {app_display}?"

    def _maybe_create_pending_action(
        self,
        original_text: str,
        tool_name: str,
        arguments: dict,
        result: ToolResult,
    ) -> Optional[str]:
        """Inspect tool result for pending confirmation/clarification needs; returns optional override text."""
        if not result.success or not isinstance(result.data, dict):
            return None

        data = result.data
        status = data.get("status")
        requested_app_name = arguments.get("app_name", "")

        if tool_name == "prepare_close_window":
            if status == "confirmation_required" and isinstance(data.get("window"), dict):
                return self._create_close_confirmation(
                    original_text=original_text,
                    requested_app_name=requested_app_name,
                    win_snap=data["window"],
                )
            if status == "clarification_required" and data.get("windows"):
                app_display = data.get("application") or requested_app_name
                self.pending_actions.create(
                    tool_name="prepare_close_window",
                    arguments={"app_name": app_display},
                    original_request=original_text,
                    requested_app_name=requested_app_name,
                    suggested_app_name=app_display,
                    candidates=[app_display],
                    confirmation_type="multiple_windows",
                    window_candidates=data["windows"],
                    followup_action="prepare_close_window",
                )
            return None

        if tool_name == "focus_window" and status == "window_not_found" and requested_app_name:
            if self.registry.exists("find_application"):
                lookup = self._execute_agent_tool("find_application", {"app_name": requested_app_name})
                if (
                    lookup.success
                    and isinstance(lookup.data, dict)
                    and lookup.data.get("status") == "found"
                ):
                    app_name = lookup.data["name"]
                    identities = lookup.data.get("candidate_identities")
                    if not isinstance(identities, dict):
                        identities = {}
                    self.pending_actions.create(
                        tool_name="open_application",
                        arguments={"app_name": app_name},
                        original_request=original_text,
                        requested_app_name=requested_app_name,
                        suggested_app_name=app_name,
                        candidates=[app_name],
                        confirmation_type="contextual_open",
                        candidate_identities=identities,
                    )
                    return f"{app_name} isn't open. Should I open it?"
            return None

        if status != "clarification_required":
            return None

        if data.get("windows"):
            app_display = data.get("application") or data.get("name") or requested_app_name
            followup_tool = "focus_window" if tool_name == "open_application" else tool_name
            followup_args = {
                k: v for k, v in arguments.items() if k != "new_window"
            }
            self.pending_actions.create(
                tool_name=followup_tool,
                arguments={"app_name": app_display},
                original_request=original_text,
                requested_app_name=requested_app_name,
                suggested_app_name=app_display,
                candidates=[app_display],
                confirmation_type="multiple_windows",
                window_candidates=data["windows"],
                followup_action=followup_tool,
                followup_arguments=followup_args,
            )
            return None

        alternatives = data.get("alternatives") or []
        if not alternatives:
            return None

        identities = data.get("candidate_identities")
        if not isinstance(identities, dict):
            identities = {}

        self.pending_actions.create(
            tool_name="open_application",
            arguments={"app_name": alternatives[0]},
            original_request=original_text,
            requested_app_name=requested_app_name,
            suggested_app_name=alternatives[0] if len(alternatives) == 1 else None,
            candidates=alternatives,
            confirmation_type=(
                "single_suggestion"
                if len(alternatives) == 1
                else "multiple_candidates"
            ),
            candidate_identities=identities,
        )
        return None

    def _record_outcome_context(self, tool_name: str, result: ToolResult) -> None:
        if not result.success or not isinstance(result.data, dict):
            return
        outcome = result.action_outcome or ""
        app_name = (
            result.data.get("application")
            or result.data.get("name")
        )
        hwnd = result.data.get("hwnd")
        if outcome in (
            "launch_requested",
            "focused",
            "already_focused",
            "minimized",
            "maximized",
            "restored",
            "close_verified",
            "close_requested",
        ):
            self.action_context.record(
                tool_name,
                outcome,
                app_name=app_name,
                hwnd=hwnd,
            )

    def _execute_confirmed_close(
        self,
        consumed: PendingAction,
        start_time: float,
    ) -> AgentResult:
        win_snap = consumed.target_window or {}
        app_display = win_snap.get("application") or consumed.requested_app_name

        # Revalidate target window immediately before authorizing and closing.
        if self.window_manager is not None and hasattr(self.window_manager, "prepare_close_window"):
            check = self.window_manager.prepare_close_window(
                app_display,
                hwnd=win_snap.get("hwnd"),
            )
            if check.get("status") != "confirmation_required":
                return AgentResult(
                    response="That window is no longer available. Please issue a new close command if needed.",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )
            fresh_win = check.get("window", {})
            if (
                fresh_win.get("pid") != win_snap.get("pid")
                or fresh_win.get("process_name", "").casefold()
                != win_snap.get("process_name", "").casefold()
                or (
                    win_snap.get("process_create_time", 0.0) > 0
                    and fresh_win.get("process_create_time", 0.0) > 0
                    and abs(
                        fresh_win["process_create_time"]
                        - win_snap["process_create_time"]
                    )
                    > 1e-3
                )
            ):
                return AgentResult(
                    response="That window identity changed, so I canceled the close request.",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

        issue_fn = getattr(self.executor.permissions, "issue_close_authorization", None)
        if not callable(issue_fn):
            return AgentResult(
                response="Close authorization is unavailable.",
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        auth = issue_fn(
            window_snapshot=win_snap,
            session_id=self.pending_actions.current_session_id,
            ttl_seconds=self._CLOSE_TTL_SECONDS,
        )

        print("[CONFIRMATION] Pending close action confirmed")
        result = self._execute_direct_command(
            tool_name="close_window",
            arguments=dict(consumed.arguments),
            authorization=auth,
        )
        print("[CONFIRMATION] Pending action consumed")

        self._record_outcome_context("close_window", result)

        if result.success and isinstance(result.data, dict):
            ordinal_label = consumed.followup_arguments.get("ordinal_label")
            if ordinal_label and "ordinal_label" not in result.data:
                result.data["ordinal_label"] = ordinal_label

        return AgentResult(
            response=ResponseFormatter.format(result),
            tool_results=[result],
            iterations=0,
            execution_time_s=perf_counter() - start_time,
        )

    def _create_file_confirmation(
        self,
        original_text: str,
        prep_data: dict,
    ) -> str:
        op = prep_data.get("operation")
        tool_map = {
            "move": ("move_file_or_folder", "move_file"),
            "rename": ("rename_file_or_folder", "rename_file"),
            "recycle": ("recycle_file_or_folder", "recycle_file"),
        }
        tool_name, conf_type = tool_map[op]
        args: dict = {
            "source_path": prep_data["source_path"],
            "expected_identity": dict(prep_data.get("identity") or {}),
        }
        if op in ("move", "rename"):
            args["destination_path"] = prep_data["destination_path"]

        self.pending_actions.create(
            tool_name=tool_name,
            arguments=args,
            original_request=original_text,
            requested_app_name=str(prep_data.get("name") or ""),
            suggested_app_name=str(prep_data.get("name") or ""),
            candidates=[str(prep_data.get("name") or "")],
            confirmation_type=conf_type,
            target_file=prep_data,
            ttl_seconds=self._CLOSE_TTL_SECONDS,
        )
        return ResponseFormatter._format_file_action(tool_name, prep_data)

    def _execute_confirmed_file_action(
        self,
        consumed: PendingAction,
        start_time: float,
    ) -> AgentResult:
        file_snap = consumed.target_file or {}
        src_path = str(consumed.arguments.get("source_path") or file_snap.get("source_path") or "")
        expected_ident = consumed.arguments.get("expected_identity") or file_snap.get("identity") or {}
        dest_path = str(consumed.arguments.get("destination_path") or file_snap.get("destination_path") or "")

        # Immediate pre-execution identity revalidation when FileManager is available.
        if self.file_manager is not None and src_path:
            from pathlib import Path

            p = Path(src_path)
            if not p.exists():
                return AgentResult(
                    response="That file or folder is no longer available.",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )
            fresh_ident = self.file_manager.discovery.get_file_identity(p)
            if fresh_ident is None or fresh_ident.is_symlink_or_junction or not self.file_manager._identities_match(fresh_ident, expected_ident):
                return AgentResult(
                    response="That file changed since confirmation was requested, so I canceled the action.",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

        issue_fn = getattr(self.executor.permissions, "issue_file_authorization", None)
        if not callable(issue_fn):
            return AgentResult(
                response="File confirmation authorization is unavailable.",
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        auth = issue_fn(
            tool_name=consumed.tool_name,
            source_path=src_path,
            destination_path=dest_path,
            identity=expected_ident,
            session_id=self.pending_actions.current_session_id,
            ttl_seconds=self._CLOSE_TTL_SECONDS,
        )

        print(f"[CONFIRMATION] Pending file action confirmed: {consumed.tool_name}")
        result = self._execute_direct_command(
            tool_name=consumed.tool_name,
            arguments=dict(consumed.arguments),
            authorization=auth,
        )
        print("[CONFIRMATION] Pending action consumed")

        if result.success and isinstance(result.data, dict):
            st = result.data.get("status")
            if st == "recycled":
                self.action_context.invalidate_path(src_path)
                self.action_context.record_file_context(
                    consumed.tool_name,
                    selected_file={},
                    source_path=src_path,
                )
            elif st in ("moved", "renamed") and result.data.get("destination_path"):
                new_path = result.data["destination_path"]
                new_name = result.data.get("new_name") or result.data.get("name")
                self.action_context.update_entity_path(
                    src_path,
                    new_path,
                    new_name=new_name,
                    operation=st,
                )
                new_snap = {
                    "name": new_name,
                    "path": new_path,
                    "is_dir": result.data.get("is_dir", False),
                    "parent_name": result.data.get("destination_name") or "",
                }
                self.action_context.record_file_context(
                    consumed.tool_name,
                    selected_file=new_snap,
                    source_path=src_path,
                    destination_path=new_path,
                )

        return AgentResult(
            response=ResponseFormatter.format(result),
            tool_results=[result],
            iterations=0,
            execution_time_s=perf_counter() - start_time,
        )

    def _record_file_outcome(self, tool_name: str, result: ToolResult) -> None:
        if not result.success or not isinstance(result.data, dict):
            return
        data = result.data
        status = data.get("status")

        if tool_name == "search_files":
            entries = data.get("entries") or []
            if status == "found" and entries:
                self.action_context.record_file_context(
                    tool_name,
                    selected_file=entries[0],
                    recent_files=entries,
                    source_path=entries[0].get("path"),
                )
            elif status == "multiple_matches" and entries:
                self.action_context.record_file_context(
                    tool_name,
                    recent_files=entries,
                )
        elif status in ("opened_file", "opened_folder", "opened_in_editor", "created_folder", "created_file", "copied"):
            path = data.get("destination_path") or data.get("path")
            if path:
                is_dir = status in ("opened_folder", "created_folder", "opened_in_editor") or bool(data.get("is_dir"))
                snap = {
                    "name": data.get("name"),
                    "path": path,
                    "is_dir": is_dir,
                    "parent_name": data.get("destination_name") or data.get("parent_name") or "",
                }
                self.action_context.record_file_context(
                    tool_name,
                    selected_file=snap,
                    source_path=data.get("source_path") or path,
                    destination_path=data.get("destination_path"),
                )

    @staticmethod
    def _prompt_for_slot(tool_name: str, slot: str) -> str:
        if slot == "folder_name":
            return "What should I name the folder?"
        if slot == "file_name":
            return "What should I name the file?"
        if slot == "location":
            return "Where should I create it?"
        if slot == "destination_location":
            verb = "move" if "move" in tool_name else "copy"
            return f"Where should I {verb} it?"
        if slot == "new_name":
            return "What should I rename it to?"
        return "What details should I use?"

    def _create_slot_filling_task(
        self,
        original_text: str,
        tool_name: str,
        arguments: dict,
        missing_slots: tuple[str, ...],
        target_file: Optional[dict] = None,
        pending_plan: Optional[dict] = None,
    ) -> AgentResult:
        first_slot = missing_slots[0]
        prompt = self._prompt_for_slot(tool_name, first_slot)
        self.pending_actions.create(
            tool_name=tool_name,
            arguments=arguments,
            original_request=original_text,
            requested_app_name=str((target_file or {}).get("name") or arguments.get("location") or ""),
            suggested_app_name=None,
            candidates=[],
            confirmation_type="slot_filling",
            target_file=target_file,
            missing_slots=missing_slots,
            slot_prompt=prompt,
            pending_plan=pending_plan,
        )
        return AgentResult(
            response=prompt,
            iterations=0,
        )

    def _execute_task_plan(
        self,
        task_plan,
        text: str,
        start_time: float,
    ) -> AgentResult:
        if not task_plan or not task_plan.steps:
            return AgentResult(
                response="I couldn't build a valid task plan for that request.",
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        step1 = task_plan.steps[0]
        step1_args = dict(step1.arguments)
        if step1.target_ref and not step1_args.get("parent_path"):
            sel = self._resolve_file_cmd_context(step1.target_ref, step1.entity_kind)
            if sel and sel.get("path"):
                from pathlib import Path

                p_sel = Path(sel["path"])
                step1_args["parent_path"] = sel["path"] if sel.get("is_dir") else str(p_sel.parent)

        effective_missing = tuple(
            slot
            for slot in task_plan.missing_slots
            if not (slot == "location" and ("location" in step1_args or "parent_path" in step1_args))
        )
        if effective_missing:
            return self._create_slot_filling_task(
                original_text=text,
                tool_name=step1.tool_name,
                arguments=step1_args,
                missing_slots=effective_missing,
                pending_plan=task_plan.to_dict(),
            )

        if step1.tool_name == "create_empty_file":
            step1_args.pop("file_category", None)

        res1 = self._execute_direct_command(
            tool_name=step1.tool_name,
            arguments=step1_args,
        )
        return self._continue_task_plan(
            step1_tool=step1.tool_name,
            step1_result=res1,
            remaining_steps=[
                {
                    "step_index": s.step_index,
                    "tool_name": s.tool_name,
                    "arguments": dict(s.arguments),
                    "depends_on_previous": s.depends_on_previous,
                    "bind_target_path_from_prev": s.bind_target_path_from_prev,
                    "expected_prev_statuses": list(s.expected_prev_statuses),
                }
                for s in task_plan.steps[1:]
            ],
            start_time=start_time,
        )

    def _continue_task_plan(
        self,
        step1_tool: str,
        step1_result: ToolResult,
        remaining_steps: list[dict],
        start_time: float,
    ) -> AgentResult:
        tool_results = [step1_result]
        self._record_file_outcome(step1_tool, step1_result)

        if not step1_result.success or not isinstance(step1_result.data, dict):
            return AgentResult(
                response=ResponseFormatter.format(step1_result),
                tool_results=tool_results,
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        if not remaining_steps:
            return AgentResult(
                response=ResponseFormatter.format(step1_result),
                tool_results=tool_results,
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        step2 = remaining_steps[0]
        expected_statuses = tuple(step2.get("expected_prev_statuses") or ())
        status1 = step1_result.data.get("status")
        created_path = str(step1_result.data.get("path") or "")

        from pathlib import Path

        # Strict dependency check: never launch editor/next step unless creation succeeded and path exists!
        if (expected_statuses and status1 not in expected_statuses) or not created_path or not Path(created_path).exists():
            return AgentResult(
                response=ResponseFormatter.format(step1_result),
                tool_results=tool_results,
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        step2_tool = str(step2["tool_name"])
        step2_args = dict(step2.get("arguments") or {})
        if step2.get("bind_target_path_from_prev"):
            step2_args["target_path"] = created_path

        res2 = self._execute_direct_command(
            tool_name=step2_tool,
            arguments=step2_args,
        )
        tool_results.append(res2)
        self._record_file_outcome(step2_tool, res2)

        msg1 = ResponseFormatter.format(step1_result).rstrip(".")
        if res2.success and isinstance(res2.data, dict) and res2.data.get("status") in ("opened_in_editor", "opened_folder", "opened_file"):
            if res2.data.get("status") == "opened_in_editor":
                ed_name = res2.data.get("editor") or step2_args.get("editor_name") or "the editor"
                combined = f"{msg1}, and opened it in {ed_name}."
            else:
                combined = f"{msg1}, and opened it."
        else:
            combined = f"{msg1}. {ResponseFormatter.format(res2)}"

        return AgentResult(
            response=combined,
            tool_results=tool_results,
            iterations=0,
            execution_time_s=perf_counter() - start_time,
        )

    def _resolve_file_cmd_context(self, target_ref: str, entity_kind: Optional[str]) -> Optional[dict]:
        """Resolve typed contextual entity (folder vs file) from session ActionContext."""
        if entity_kind == "folder" or target_ref in ("selected_folder", "created_folder"):
            rec = self.action_context.resolve_folder_entity(
                ref_kind="created" if target_ref == "created_folder" else "any"
            )
            return rec.to_file_snapshot() if rec else None
        if entity_kind == "file" or target_ref == "created_file":
            rec = self.action_context.resolve_file_entity(
                ref_kind="created" if target_ref == "created_file" else "any"
            )
            return rec.to_file_snapshot() if rec else None
        return self.action_context.get_selected_file()

    def _resolve_location_via_context(self, loc: str) -> Optional[str]:
        """Resolve a contextual or recently created folder name (e.g. 'Project X', 'it') to an exact path."""
        loc_cf = loc.strip().casefold()
        if loc_cf in (
            "it", "that", "that folder", "this folder", "selected folder",
            "the selected folder", "the folder you just created", "my new folder",
        ):
            rec = self.action_context.resolve_folder_entity()
            return rec.path if rec else None
        if loc_cf in (
            "desktop", "documents", "docs", "downloads", "download",
            "pictures", "videos", "music", "home", "friday", "friday project",
            "friday_project", "projects_root", "projects", "project",
        ):
            return None
        if re.fullmatch(r"[a-z]\s+drive", loc_cf):
            return None
        rec = self.action_context.resolve_folder_entity(name_hint=loc)
        return rec.path if rec else None

    def _execute_file_command(
        self,
        routed_command,
        text: str,
        start_time: float,
    ) -> AgentResult:
        tool_name = routed_command.tool_name
        file_cmd = routed_command.file_command
        if tool_name == "__file_bulk_blocked__":
            return AgentResult(
                response="Bulk file deletion isn't supported. Please name one specific file or folder if you want to move it to the Recycle Bin.",
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        if tool_name == "__file_create_unsupported__":
            return AgentResult(
                response=(
                    "I can only create empty plain-text and code files such as text, Python, "
                    "Markdown, JSON, HTML, CSS, JavaScript, TypeScript, and CSV files, not rich binary documents."
                ),
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        if tool_name == "__clarify_contextual__":
            c_args = dict(routed_command.arguments)
            proposed = c_args.get("proposed_action")
            q_hint = c_args.get("query")
            editor_name = c_args.get("editor_name")
            rec = self.action_context.resolve_folder_entity(name_hint=q_hint)
            if rec is None and q_hint and self.registry.exists("search_files"):
                s_res = self._execute_direct_command("search_files", {"query": q_hint, "item_type": "folder"})
                entries = (s_res.data or {}).get("entries") or [] if s_res.success and isinstance(s_res.data, dict) else []
                if len(entries) == 1:
                    self.action_context.record_file_context("search_files", selected_file=entries[0], recent_files=entries)
                    rec = self.action_context.resolve_folder_entity(name_hint=entries[0].get("name"))
            if proposed == "create_folder":
                loc = str(c_args.get("location") or "").strip()
                if loc:
                    loc_display = loc.title() if loc.islower() else loc
                    self.pending_actions.create(
                        tool_name="create_folder",
                        arguments={"location": loc},
                        original_request=text,
                        requested_app_name=loc,
                        suggested_app_name=loc,
                        candidates=[loc],
                        confirmation_type="contextual_open",
                        missing_slots=("folder_name",),
                    )
                    return AgentResult(
                        response=f"Did you mean create a folder in {loc_display}?",
                        iterations=0,
                        execution_time_s=perf_counter() - start_time,
                    )
            if proposed == "open_folder_in_editor" and editor_name:
                if rec is not None and rec.path:
                    self.pending_actions.create(
                        tool_name="open_folder_in_editor",
                        arguments={"editor_name": editor_name, "target_path": rec.path},
                        original_request=text,
                        requested_app_name=rec.name,
                        suggested_app_name=rec.name,
                        candidates=[rec.name],
                        confirmation_type="contextual_open",
                        target_file=rec.to_file_snapshot(),
                    )
                    return AgentResult(
                        response=f"Do you want me to open {rec.name} in {editor_name}?",
                        iterations=0,
                        execution_time_s=perf_counter() - start_time,
                    )
                return AgentResult(
                    response=f"Which folder would you like me to open in {editor_name}?",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )
            if rec is not None and rec.path:
                self.pending_actions.create(
                    tool_name="open_file_or_folder",
                    arguments={"target_path": rec.path},
                    original_request=text,
                    requested_app_name=rec.name,
                    suggested_app_name=rec.name,
                    candidates=[rec.name],
                    confirmation_type="contextual_open",
                    target_file=rec.to_file_snapshot(),
                )
                return AgentResult(
                    response=f"Do you want me to open {rec.name}?",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )
            return AgentResult(
                response="Could you repeat that full command?",
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        args = dict(routed_command.arguments)
        assert file_cmd is not None

        if file_cmd.modified_window == "today":
            now = datetime.now()
            args["modified_after_ts"] = datetime(now.year, now.month, now.day).timestamp()
        elif file_cmd.modified_window == "recent":
            args["modified_after_ts"] = datetime.now().timestamp() - (7 * 86400)

        # Resolve contextual file/folder reference ("this file", "that folder", "it", etc.)
        if file_cmd.target_ref:
            if file_cmd.entity_kind in (None, "any") and re.fullmatch(r"(?:.*\b)?it(?:\b.*)?", text.strip(), re.IGNORECASE):
                ambig = self.action_context.check_pronoun_ambiguity()
                if ambig and tool_name in ("open_file_or_folder", "get_file_info"):
                    app_n, file_n = ambig
                    return AgentResult(
                        response=f"Did you mean {app_n} or {file_n}?",
                        iterations=0,
                        execution_time_s=perf_counter() - start_time,
                    )

            selected = self._resolve_file_cmd_context(file_cmd.target_ref, file_cmd.entity_kind)
            if not selected or not selected.get("path"):
                if tool_name in ("create_folder", "create_empty_file") and "location" in file_cmd.missing_slots:
                    selected = None
                else:
                    noun = "folder" if file_cmd.entity_kind == "folder" else "file or folder"
                    return AgentResult(
                        response=f"No {noun} is currently selected. Ask me to find or name one first.",
                        iterations=0,
                        execution_time_s=perf_counter() - start_time,
                    )
            if selected is not None:
                sel_path = selected["path"]
                if tool_name in ("create_folder", "create_empty_file"):
                    from pathlib import Path

                    p_sel = Path(sel_path)
                    args["parent_path"] = sel_path if selected.get("is_dir") else str(p_sel.parent)
                elif tool_name in ("copy_file_or_folder", "prepare_move_file", "prepare_rename_file", "prepare_recycle_file"):
                    args["source_path"] = sel_path
                elif tool_name == "list_directory":
                    args["path"] = sel_path
                else:
                    args["target_path"] = sel_path

        # Resolve named folder location via live ActionContext when not a built-in Known Folder.
        if args.get("location") and not args.get("parent_path") and not args.get("target_path") and not args.get("path"):
            if tool_name in ("create_folder", "create_empty_file", "open_folder_in_editor", "list_directory", "get_file_info"):
                ctx_dir = self._resolve_location_via_context(str(args["location"]))
                if ctx_dir is not None:
                    if tool_name in ("create_folder", "create_empty_file"):
                        args["parent_path"] = ctx_dir
                    elif tool_name == "list_directory":
                        args["path"] = ctx_dir
                    else:
                        args["target_path"] = ctx_dir
                    args.pop("location", None)

        if file_cmd.destination_location:
            ctx_dest = self._resolve_location_via_context(file_cmd.destination_location)
            if ctx_dest is not None:
                args["destination_dir"] = ctx_dest
            else:
                args["destination_location"] = file_cmd.destination_location

        # Fast Entity Context lookup before running slower filesystem search.
        resolved_snap: Optional[dict] = None
        if file_cmd.search_query and not args.get("target_path") and not args.get("source_path") and tool_name in (
            "open_file_or_folder",
            "open_folder_in_editor",
            "copy_file_or_folder",
            "prepare_move_file",
            "prepare_rename_file",
            "prepare_recycle_file",
            "get_file_info",
            "list_directory",
        ):
            cached_ent = self.action_context.resolve_entity_by_name(
                file_cmd.search_query,
                entity_type=file_cmd.entity_kind if file_cmd.entity_kind in ("folder", "file") else None,
            )
            loc_matches = True
            if cached_ent is not None and file_cmd.search_location:
                loc_cf = file_cmd.search_location.casefold()
                parent_cf = (cached_ent.parent_name or "").casefold()
                path_cf = (cached_ent.path or "").casefold()
                if loc_cf and loc_cf not in parent_cf and loc_cf not in path_cf:
                    loc_matches = False

            if cached_ent is not None and cached_ent.path and loc_matches:
                resolved_snap = cached_ent.to_file_snapshot()
                for k in ("query", "location", "item_type"):
                    args.pop(k, None)
                if tool_name in ("copy_file_or_folder", "prepare_move_file", "prepare_rename_file", "prepare_recycle_file"):
                    args["source_path"] = cached_ent.path
                elif tool_name == "list_directory":
                    args["path"] = cached_ent.path
                else:
                    args["target_path"] = cached_ent.path
            else:
                s_args = {"query": file_cmd.search_query}
                if file_cmd.search_location:
                    s_args["location"] = file_cmd.search_location
                if file_cmd.entity_kind in ("folder", "file"):
                    s_args["item_type"] = file_cmd.entity_kind
                if file_cmd.sort_by != "relevance":
                    s_args["sort_by"] = file_cmd.sort_by

                search_res = self._execute_direct_command("search_files", s_args)
                if not search_res.success or not isinstance(search_res.data, dict):
                    return AgentResult(
                        response=ResponseFormatter.format(search_res),
                        tool_results=[search_res],
                        iterations=0,
                        execution_time_s=perf_counter() - start_time,
                    )

                s_data = search_res.data
                entries = s_data.get("entries") or []
                if s_data.get("status") in ("not_found", "partial_not_found", "canceled") or not entries:
                    return AgentResult(
                        response=ResponseFormatter.format(search_res),
                        tool_results=[search_res],
                        iterations=0,
                        execution_time_s=perf_counter() - start_time,
                    )

                if s_data.get("status") == "multiple_matches":
                    self.action_context.record_file_context("search_files", recent_files=entries)
                    self.pending_actions.create(
                        tool_name=tool_name,
                        arguments=args,
                        original_request=text,
                        requested_app_name=file_cmd.search_query,
                        suggested_app_name=None,
                        candidates=[],
                        confirmation_type="multiple_files",
                        file_candidates=entries,
                        followup_action=tool_name,
                        followup_arguments=args,
                        missing_slots=file_cmd.missing_slots,
                    )
                    return AgentResult(
                        response=ResponseFormatter.format(search_res),
                        tool_results=[search_res],
                        iterations=0,
                        execution_time_s=perf_counter() - start_time,
                    )

                chosen = entries[0]
                resolved_snap = chosen
                self.action_context.record_file_context("search_files", selected_file=chosen, recent_files=entries)
                for k in ("query", "location", "item_type"):
                    args.pop(k, None)
                if tool_name in ("copy_file_or_folder", "prepare_move_file", "prepare_rename_file", "prepare_recycle_file"):
                    args["source_path"] = chosen["path"]
                elif tool_name == "list_directory":
                    args["path"] = chosen["path"]
                else:
                    args["target_path"] = chosen["path"]

        # Multi-turn slot filling when required arguments (name / destination) are still missing.
        effective_missing = tuple(
            slot
            for slot in file_cmd.missing_slots
            if not (slot == "location" and ("location" in args or "parent_path" in args))
        )
        if effective_missing:
            if resolved_snap is None and args.get("source_path"):
                resolved_snap = self.action_context.get_selected_file()
            return self._create_slot_filling_task(
                original_text=text,
                tool_name=tool_name,
                arguments=args,
                missing_slots=effective_missing,
                target_file=resolved_snap,
            )

        # Strip non-schema hint before direct execution.
        args.pop("file_category", None) if tool_name == "create_empty_file" else None

        result = self._execute_direct_command(
            tool_name=tool_name,
            arguments=args,
        )

        if result.success and isinstance(result.data, dict):
            data = result.data
            if data.get("status") == "multiple_matches" and data.get("entries"):
                self.action_context.record_file_context(tool_name, recent_files=data["entries"])
                self.pending_actions.create(
                    tool_name="select_file",
                    arguments={},
                    original_request=text,
                    requested_app_name=str(data.get("query") or data.get("location") or "files"),
                    suggested_app_name=None,
                    candidates=[],
                    confirmation_type="multiple_files",
                    file_candidates=data["entries"],
                )
                return AgentResult(
                    response=ResponseFormatter.format(result),
                    tool_results=[result],
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            if data.get("status") == "clarification_required" and data.get("entries"):
                self.action_context.record_file_context(tool_name, recent_files=data["entries"])
                self.pending_actions.create(
                    tool_name=tool_name,
                    arguments=args,
                    original_request=text,
                    requested_app_name=str(data.get("query") or ""),
                    suggested_app_name=None,
                    candidates=[],
                    confirmation_type="multiple_files",
                    file_candidates=data["entries"],
                    followup_action=tool_name,
                    followup_arguments=args,
                )
                return AgentResult(
                    response=ResponseFormatter.format(result),
                    tool_results=[result],
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            if tool_name in ("prepare_move_file", "prepare_rename_file", "prepare_recycle_file") and data.get("status") == "confirmation_required":
                msg = self._create_file_confirmation(original_text=text, prep_data=data)
                return AgentResult(
                    response=msg,
                    tool_results=[result],
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

        self._record_file_outcome(tool_name, result)
        return AgentResult(
            response=ResponseFormatter.format(result),
            tool_results=[result],
            iterations=0,
            execution_time_s=perf_counter() - start_time,
        )

    def _handle_pending_action(
        self,
        text: str,
        pending: PendingAction,
        start_time: float,
    ) -> Optional[AgentResult]:
        active_hwnd = None
        if pending.confirmation_type == "multiple_windows" and self.window_manager is not None:
            try:
                fg = self.window_manager.get_active_window()
                if fg is not None:
                    active_hwnd = fg.hwnd
            except Exception:
                pass

        decision = self.pending_actions.classify_reply(
            text,
            pending,
            active_hwnd=active_hwnd,
        )

        if decision.decision == "select_window" and decision.selected_window is not None:
            selected_win = decision.selected_window
            consumed = self.pending_actions.consume(pending.action_id)
            if consumed is None:
                return AgentResult(
                    response="That pending selection is no longer active.",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            ordinal_idx = None
            for idx, cand in enumerate(consumed.window_candidates):
                if cand.get("hwnd") == selected_win.get("hwnd"):
                    ordinal_idx = idx
                    break
            ordinal_label = self._ORDINAL_LABELS.get(ordinal_idx)

            app_display = selected_win.get("application") or consumed.requested_app_name

            if consumed.followup_action == "prepare_close_window":
                prep = self._execute_direct_command(
                    tool_name="prepare_close_window",
                    arguments={
                        "app_name": app_display,
                        "hwnd": selected_win["hwnd"],
                    },
                )
                if (
                    prep.success
                    and isinstance(prep.data, dict)
                    and prep.data.get("status") == "confirmation_required"
                ):
                    msg = self._create_close_confirmation(
                        original_text=consumed.original_request,
                        requested_app_name=app_display,
                        win_snap=prep.data["window"],
                        ordinal_label=ordinal_label,
                    )
                    return AgentResult(
                        response=msg,
                        tool_results=[prep],
                        iterations=0,
                        execution_time_s=perf_counter() - start_time,
                    )
                return AgentResult(
                    response=ResponseFormatter.format(prep),
                    tool_results=[prep],
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            target_tool = consumed.followup_action or consumed.tool_name
            args = dict(consumed.followup_arguments)
            args["app_name"] = app_display
            args["hwnd"] = selected_win["hwnd"]

            result = self._execute_direct_command(
                tool_name=target_tool,
                arguments=args,
            )
            self._record_outcome_context(target_tool, result)
            return AgentResult(
                response=ResponseFormatter.format(result),
                tool_results=[result],
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        if decision.decision == "select_file" and decision.selected_file is not None:
            selected_file = decision.selected_file
            consumed = self.pending_actions.consume(pending.action_id)
            if consumed is None:
                return AgentResult(
                    response="That pending file selection is no longer active.",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            # Revalidate file before acting on selection.
            from pathlib import Path

            sel_path = str(selected_file.get("path") or "")
            if not sel_path or not Path(sel_path).exists():
                return AgentResult(
                    response="That selected file or folder is no longer available.",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            self.action_context.record_file_context(
                "select_file",
                selected_file=selected_file,
                source_path=sel_path,
            )

            if consumed.followup_action:
                f_tool = consumed.followup_action
                f_args = dict(consumed.followup_arguments)
                if f_tool in ("copy_file_or_folder", "prepare_move_file", "prepare_rename_file", "prepare_recycle_file"):
                    f_args["source_path"] = sel_path
                else:
                    # Clean query/filter args now that exact validated path is selected.
                    for k in ("query", "location", "extensions", "file_category", "item_type", "sort_by"):
                        f_args.pop(k, None)
                    f_args["target_path"] = sel_path

                if consumed.missing_slots:
                    return self._create_slot_filling_task(
                        original_text=consumed.original_request,
                        tool_name=f_tool,
                        arguments=f_args,
                        missing_slots=consumed.missing_slots,
                        target_file=selected_file,
                    )

                res = self._execute_direct_command(tool_name=f_tool, arguments=f_args)
                if (
                    f_tool in ("prepare_move_file", "prepare_rename_file", "prepare_recycle_file")
                    and res.success
                    and isinstance(res.data, dict)
                    and res.data.get("status") == "confirmation_required"
                ):
                    msg = self._create_file_confirmation(consumed.original_request, res.data)
                    return AgentResult(
                        response=msg,
                        tool_results=[res],
                        iterations=0,
                        execution_time_s=perf_counter() - start_time,
                    )
                self._record_file_outcome(f_tool, res)
                return AgentResult(
                    response=ResponseFormatter.format(res),
                    tool_results=[res],
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            return AgentResult(
                response=f"I selected {selected_file.get('name', 'that file')}.",
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        if decision.decision == "fill_slot" and pending.confirmation_type == "slot_filling":
            # Allow explicit clear replacement commands (e.g. 'Open Chrome', 'Show desktop') to replace stale task,
            # but never cancel slot-filling just because a short answer looks like a standalone drive name ('D drive').
            replacement_cmd = self.command_router.route(text)
            if (
                replacement_cmd is not None
                and replacement_cmd.tool_name not in ("__clarify_drive__", "__clarify_contextual__", "__clarify_suggestion__")
            ):
                self.pending_actions.clear()
                print("[CONFIRMATION] Pending slot-filling task replaced by new command")
                return None

            consumed = self.pending_actions.consume(pending.action_id)
            if consumed is None:
                return AgentResult(
                    response="That pending task is no longer active.",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            merged_args = dict(consumed.arguments)
            merged_args.update(decision.filled_slots)

            # Resolve contextual or named entity locations (e.g. 'Inside Project X', 'Inside it') during slot filling.
            if "location" in decision.filled_slots and consumed.tool_name in ("create_folder", "create_empty_file"):
                ctx_dir = self._resolve_location_via_context(str(decision.filled_slots["location"]))
                if ctx_dir is not None:
                    merged_args["parent_path"] = ctx_dir
                    merged_args.pop("location", None)
            if "destination_location" in decision.filled_slots and consumed.tool_name in ("copy_file_or_folder", "prepare_move_file"):
                ctx_dest = self._resolve_location_via_context(str(decision.filled_slots["destination_location"]))
                if ctx_dest is not None:
                    merged_args["destination_dir"] = ctx_dest
                    merged_args.pop("destination_location", None)

            remaining = consumed.missing_slots[1:]

            if remaining:
                return self._create_slot_filling_task(
                    original_text=consumed.original_request,
                    tool_name=consumed.tool_name,
                    arguments=merged_args,
                    missing_slots=remaining,
                    target_file=consumed.target_file,
                    pending_plan=consumed.pending_plan,
                )

            if consumed.tool_name == "create_empty_file":
                merged_args.pop("file_category", None)

            res = self._execute_direct_command(
                tool_name=consumed.tool_name,
                arguments=merged_args,
            )
            if consumed.pending_plan:
                plan_steps = list(consumed.pending_plan.get("steps") or [])
                if len(plan_steps) > 1:
                    return self._continue_task_plan(
                        step1_tool=consumed.tool_name,
                        step1_result=res,
                        remaining_steps=plan_steps[1:],
                        start_time=start_time,
                    )
            if (
                consumed.tool_name in ("prepare_move_file", "prepare_rename_file", "prepare_recycle_file")
                and res.success
                and isinstance(res.data, dict)
                and res.data.get("status") == "confirmation_required"
            ):
                msg = self._create_file_confirmation(consumed.original_request, res.data)
                return AgentResult(
                    response=msg,
                    tool_results=[res],
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )
            self._record_file_outcome(consumed.tool_name, res)
            return AgentResult(
                response=ResponseFormatter.format(res),
                tool_results=[res],
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        if decision.decision in ("approve", "select_candidate"):
            consumed = self.pending_actions.consume(pending.action_id)
            if consumed is None:
                return AgentResult(
                    response="That pending action is no longer active.",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            if consumed.confirmation_type == "close_window":
                return self._execute_confirmed_close(consumed, start_time)

            if consumed.confirmation_type in ("move_file", "rename_file", "recycle_file"):
                return self._execute_confirmed_file_action(consumed, start_time)

            if consumed.tool_name == "create_folder" and consumed.confirmation_type == "contextual_open":
                if consumed.missing_slots:
                    return self._create_slot_filling_task(
                        original_text=consumed.original_request,
                        tool_name=consumed.tool_name,
                        arguments=dict(consumed.arguments),
                        missing_slots=consumed.missing_slots,
                        pending_plan=consumed.pending_plan,
                    )

            if consumed.tool_name in ("open_file_or_folder", "open_folder_in_editor"):
                from pathlib import Path

                t_path = str(consumed.arguments.get("target_path") or "")
                if t_path and not Path(t_path).exists():
                    return AgentResult(
                        response="That file or folder is no longer available.",
                        iterations=0,
                        execution_time_s=perf_counter() - start_time,
                    )
                result = self._execute_direct_command(
                    tool_name=consumed.tool_name,
                    arguments=dict(consumed.arguments),
                )
                self._record_file_outcome(consumed.tool_name, result)
                return AgentResult(
                    response=ResponseFormatter.format(result),
                    tool_results=[result],
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            if consumed.tool_name == "focus_window" and consumed.confirmation_type == "contextual_open":
                result = self._execute_direct_command(
                    tool_name="focus_window",
                    arguments=dict(consumed.arguments),
                )
                override = self._maybe_create_pending_action(
                    original_text=consumed.original_request,
                    tool_name="focus_window",
                    arguments=dict(consumed.arguments),
                    result=result,
                )
                self._record_outcome_context("focus_window", result)
                return AgentResult(
                    response=override if override is not None else ResponseFormatter.format(result),
                    tool_results=[result],
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            selected = decision.selected_app
            if not selected or consumed.tool_name != "open_application":
                return AgentResult(
                    response="That pending action is no longer active.",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            expected_id = consumed.candidate_identities.get(selected)
            if expected_id and self.registry.exists("find_application"):
                verify = self._execute_agent_tool(
                    "find_application",
                    {"app_name": selected},
                )
                if (
                    verify.success
                    and isinstance(verify.data, dict)
                    and verify.data.get("status") == "found"
                ):
                    current_id = verify.data.get("executable_path", "")
                    if current_id and (
                        os.path.normcase(current_id)
                        != os.path.normcase(expected_id)
                    ):
                        print(
                            f"[SECURITY] Application identity changed for {selected}: "
                            f"{expected_id} -> {current_id}"
                        )
                        return AgentResult(
                            response=(
                                f"The target for {selected} changed since confirmation "
                                "was requested, so I didn't open it."
                            ),
                            tool_results=[verify],
                            iterations=0,
                            execution_time_s=perf_counter() - start_time,
                        )

            print("[CONFIRMATION] Pending application action confirmed")
            result = self._execute_direct_command(
                tool_name=consumed.tool_name,
                arguments={"app_name": selected},
            )
            print("[CONFIRMATION] Pending action consumed")

            self._record_outcome_context("open_application", result)

            response = ResponseFormatter.format(result)
            return AgentResult(
                response=response,
                tool_results=[result],
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        if decision.decision == "clarify_candidate":
            if pending.confirmation_type == "multiple_files":
                count = len(pending.file_candidates)
                req = pending.requested_app_name or "items"
                return AgentResult(
                    response=f"I found {ResponseFormatter._number_word(count)} matching items for {req}. Which one would you like?",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )
            if pending.confirmation_type == "multiple_windows":
                app_name = pending.suggested_app_name or pending.requested_app_name
                count = len(pending.window_candidates)
                verb = (
                    "close"
                    if pending.followup_action == "prepare_close_window"
                    else "choose"
                )
                return AgentResult(
                    response=f"There are {count} {app_name} windows. Which one should I {verb}?",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            choices = ", ".join(pending.candidates[:3])
            return AgentResult(
                response=f"Which application did you mean: {choices}?",
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        if decision.decision == "reject":
            is_close = pending.confirmation_type == "close_window"
            is_file = pending.confirmation_type in ("move_file", "rename_file", "recycle_file")
            is_slot = pending.confirmation_type == "slot_filling"
            self.pending_actions.reject()
            print("[CONFIRMATION] Pending action canceled")
            if is_slot:
                msg = "Understood. I've canceled that request."
            elif is_file:
                msg = "Understood. I'll leave the file unchanged."
            elif is_close:
                msg = "Understood. I'll leave it open."
            else:
                msg = "Understood. I won't open it."
            return AgentResult(
                response=msg,
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        routed = self.command_router.route(text)
        if routed is not None:
            self.pending_actions.clear()
            print("[CONFIRMATION] Pending action replaced by new command")
            return None

        is_close = pending.confirmation_type == "close_window"
        self.pending_actions.clear()
        if decision.reason == "contradictory_or_conditional":
            return AgentResult(
                response=(
                    "Understood. I'll leave it open."
                    if is_close
                    else "Understood. I won't open it."
                ),
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        return None

    def _resolve_contextual_target(self, target_ref: str) -> Optional[str]:
        if target_ref == "foreground" and self.window_manager is not None:
            fg_name = getattr(
                self.window_manager,
                "get_foreground_application_name",
                None,
            )
            if callable(fg_name):
                resolved = fg_name()
                if isinstance(resolved, str) and resolved:
                    return resolved
        if target_ref == "last_controlled":
            return self.action_context.get_last_controlled_app()
        return None

    def _handle_contextual_app_request(
        self,
        text: str,
        start_time: float,
    ) -> Optional[AgentResult]:
        if not self.action_context.is_application_workflow_active():
            return None

        standalone = self.command_router.preprocessor.extract_standalone_app_candidate(text)
        if not standalone:
            return None

        lookup = self._execute_agent_tool(
            "find_application",
            {"app_name": standalone},
        )
        self._log_tool_outcome(lookup)

        if not lookup.success or not isinstance(lookup.data, dict):
            return None

        status = lookup.data.get("status")
        identities = lookup.data.get("candidate_identities")
        if not isinstance(identities, dict):
            identities = {}

        if status == "found":
            app_name = lookup.data["name"]
            self.pending_actions.create(
                tool_name="open_application",
                arguments={"app_name": app_name},
                original_request=text,
                requested_app_name=standalone,
                suggested_app_name=app_name,
                candidates=[app_name],
                confirmation_type="contextual_open",
                candidate_identities=identities,
            )
            return AgentResult(
                response=f"Would you like me to open {app_name}?",
                tool_results=[lookup],
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        if status in ("suggestion", "ambiguous"):
            alternatives = lookup.data.get("alternatives") or []
            if alternatives:
                self.pending_actions.create(
                    tool_name="open_application",
                    arguments={"app_name": alternatives[0]},
                    original_request=text,
                    requested_app_name=standalone,
                    suggested_app_name=(
                        alternatives[0] if len(alternatives) == 1 else None
                    ),
                    candidates=alternatives,
                    confirmation_type="contextual_open",
                    candidate_identities=identities,
                )
                if len(alternatives) == 1:
                    msg = f"Would you like me to open {alternatives[0]}?"
                else:
                    msg = f"Which application did you mean: {', '.join(alternatives[:3])}?"
                return AgentResult(
                    response=msg,
                    tool_results=[lookup],
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

        return None

    @staticmethod
    def _classify_unresolved_action_request(text: str) -> Optional[str]:
        """Prevent unresolved imperative mutation requests from reaching Qwen and fabricating execution."""
        cleaned = (text or "").strip()
        if not cleaned or "?" in cleaned:
            return None
        if re.match(r"^(?:what|why|how|when|where|who|explain|describe|tell|maybe|if|suppose)\b", cleaned, re.IGNORECASE):
            return None
        m = re.match(
            r"^(?:(?:please|can\s+you|could\s+you|now|and)\s+)*(?P<verb>create|make|delete|remove|trash|recycle|rename|move|copy)\s+(?P<rest>.+)$",
            cleaned,
            re.IGNORECASE,
        )
        if not m:
            return None
        rest = m.group("rest")
        if re.search(r"\b(?:file|folder|directory|document|item|project|desktop|documents|downloads|drive)\b|\.[a-z0-9]{1,8}\b", rest, re.IGNORECASE):
            return (
                "I couldn't extract the exact target or destination for that action. "
                "Please name the specific file or folder and where to apply it."
            )
        return None

    def _enforce_response_grounding(
        self,
        response: str,
        tool_results: list[ToolResult],
    ) -> str:
        if not response:
            return response

        has_verified_action = any(
            res.tool_name in self._ACTION_EXECUTION_TOOLS
            and res.success
            and isinstance(res.data, dict)
            and res.data.get("status") in self._VERIFIED_ACTION_STATUSES
            for res in tool_results
        )
        if not has_verified_action and self._UNGROUNDED_ACTION_COMPLETION_RE.search(response):
            return (
                "I haven't executed that action yet. "
                "Tell me the exact target and location and I'll run it directly."
            )

        ran_app_tool = any(
            res.tool_name in self._APP_INSPECTION_TOOLS
            for res in tool_results
        )
        if not ran_app_tool and self._UNGROUNDED_LIVE_STATE_RE.search(response):
            return (
                "I haven't checked live application or window state for that yet. "
                "Ask me to check or switch to a specific application."
            )
        if not ran_app_tool and self._UNGROUNDED_APP_CLAIM_RE.search(response):
            return (
                "I haven't checked the application catalogue for that yet. "
                "Ask me to find or open a specific application if you'd like me to check."
            )

        ran_file_tool = any(
            res.tool_name in self._FILE_INSPECTION_TOOLS or res.tool_name == "get_disk_usage"
            for res in tool_results
        )
        if not ran_file_tool and self._UNGROUNDED_FILE_CLAIM_RE.search(response):
            return (
                "I haven't checked your files or drives for that yet. "
                "Tell me the specific drive, folder, or filename and I'll check directly."
            )

        return response

    def _select_relevant_schemas(self, text: str) -> list[dict]:
        has_file_ctx = bool(self.action_context.get_selected_file())
        return ContextToolSelector.select_read_only_schemas(
            query=text,
            registry=self.registry,
            has_active_file_context=has_file_ctx,
        )

    def _run_deterministic_stages(
        self,
        text: str,
        start_time: float,
        response_id: str,
        cancel_event: Optional[Event],
    ) -> tuple[str, Optional[AgentResult]]:
        """Run Precedence 1-8 deterministic stages; returns (effective_text, result_or_None)."""
        if self._is_cancelled(response_id, cancel_event):
            return text, AgentResult(
                response="",
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        if self.window_manager is not None:
            capture = getattr(self.window_manager, "capture_foreground_context", None)
            if callable(capture):
                capture()

        # Precedence 1: Standalone / repeated Mute control command.
        mute_precheck = self.command_router.route(text)
        if mute_precheck is not None and mute_precheck.tool_name == "__control_mute__":
            followup = mute_precheck.arguments.get("followup_text", "").strip()
            if not followup:
                self.on_interrupted()
                return "", AgentResult(
                    response="",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )
            # Clear stale pending confirmation before running the post-Mute follow-up under this response_id.
            self.pending_actions.clear()
            text = followup

        # Precedence 3: Pending confirmations, multi-selection, and slot-filling tasks.
        pending = self.pending_actions.get_active()
        if pending is not None:
            pending_result = self._handle_pending_action(
                text,
                pending,
                start_time,
            )
            if pending_result is not None:
                return text, pending_result
        elif self.pending_actions.consume_expired_close_notice(text):
            return text, AgentResult(
                response="That confirmation has expired.",
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        if self._is_cancelled(response_id, cancel_event):
            return text, AgentResult(response="", iterations=0, execution_time_s=perf_counter() - start_time)

        # Precedence 4-7: Deterministic file, window, app, and system commands.
        routed_command = self.command_router.route(text)
        if routed_command is not None:
            if routed_command.tool_name in ("__unsupported_browser__", "__unsupported_coding__"):
                return text, AgentResult(
                    response=routed_command.arguments.get("message") or "That capability isn't available yet.",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            if routed_command.tool_name == "__clarify_apps__":
                print("[ROUTER] Clarification required")
                return text, AgentResult(
                    response="What would you like me to do with those applications?",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            if routed_command.tool_name == "__clarify_ambiguous_app__":
                print("[PREPROCESSOR] Possible recognition ambiguity")
                print("[ROUTER] Clarification required")
                raw_app = str(routed_command.arguments.get("app_name") or "that application")
                app_display = raw_app.title() if raw_app.islower() and raw_app not in ("vscode", "vs code") else raw_app
                if app_display.casefold() in ("vscode", "vs code"):
                    app_display = "VS Code"
                kind = routed_command.arguments.get("kind")
                if kind == "garbled_switch":
                    self.pending_actions.create(
                        tool_name="focus_window",
                        arguments={"app_name": raw_app},
                        original_request=text,
                        requested_app_name=raw_app,
                        suggested_app_name=app_display,
                        candidates=[app_display],
                        confirmation_type="contextual_open",
                    )
                    return text, AgentResult(
                        response=f"Did you mean switch back to {app_display}?",
                        iterations=0,
                        execution_time_s=perf_counter() - start_time,
                    )
                return text, AgentResult(
                    response=f"What would you like me to do with {app_display}?",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            if routed_command.tool_name == "__clarify_drive__":
                drives = list(routed_command.arguments.get("drives") or [])
                if len(drives) > 1:
                    msg = "What would you like me to do with those drives?"
                elif drives:
                    msg = f"What would you like me to do with {drives[0]}?"
                else:
                    msg = "What would you like me to do with that drive?"
                return text, AgentResult(
                    response=msg,
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            if routed_command.tool_name == "get_disk_usage":
                res = self._execute_direct_command("get_disk_usage", dict(routed_command.arguments))
                return text, AgentResult(
                    response=ResponseFormatter.format(res),
                    tool_results=[res],
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            if routed_command.tool_name == "__execute_task_plan__" and getattr(routed_command, "task_plan", None) is not None:
                return text, self._execute_task_plan(routed_command.task_plan, text, start_time)

            if routed_command.tool_name == "__clarify_suggestion__":
                sug = routed_command.arguments.get("suggestion", "")
                return text, AgentResult(
                    response=f"Did you mean {sug}?" if sug else "Could you repeat that?",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            if getattr(routed_command, "file_command", None) is not None or routed_command.tool_name == "__file_bulk_blocked__":
                return text, self._execute_file_command(routed_command, text, start_time)

            preprocessed = getattr(routed_command, "preprocessed", None)
            if (
                preprocessed is not None
                and preprocessed.normalized_candidate
                and preprocessed.normalized_candidate != text.strip().casefold()
            ):
                print(f"[PREPROCESSOR] Original: {preprocessed.original_text}")
                print(f"[PREPROCESSOR] Normalized: {preprocessed.normalized_candidate}")

            if routed_command.tool_name == "__clarify_application__":
                print("[ROUTER] Ambiguous application command")
                return text, AgentResult(
                    response="Which application would you like me to open?",
                    tool_results=[],
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

            arguments = dict(routed_command.arguments)
            if preprocessed is not None and preprocessed.target_ref is not None:
                resolved_app = self._resolve_contextual_target(
                    preprocessed.target_ref
                )
                if not resolved_app:
                    return text, AgentResult(
                        response="Which application window did you mean?",
                        tool_results=[],
                        iterations=0,
                        execution_time_s=perf_counter() - start_time,
                    )
                arguments["app_name"] = resolved_app

            # Unspecified target ("Open Project X"): check contextual/validated folder entities
            # before failing open_application, and ask if both an app and a folder share the name.
            if (
                routed_command.tool_name == "open_application"
                and arguments.get("app_name")
                and self.registry.exists("open_file_or_folder")
            ):
                ent = self.action_context.resolve_entity_by_name(str(arguments["app_name"]))
                if ent is not None and ent.path:
                    app_found = None
                    if self.registry.exists("find_application"):
                        chk = self._execute_agent_tool("find_application", {"app_name": str(arguments["app_name"])})
                        if chk.success and isinstance(chk.data, dict) and chk.data.get("status") == "found":
                            app_found = chk.data.get("name")
                    if app_found:
                        return text, AgentResult(
                            response=f"Did you mean the {app_found} application or the {ent.name} {ent.entity_type}?",
                            iterations=0,
                            execution_time_s=perf_counter() - start_time,
                        )
                    fs_res = self._execute_direct_command("open_file_or_folder", {"target_path": ent.path})
                    self._record_file_outcome("open_file_or_folder", fs_res)
                    return text, AgentResult(
                        response=ResponseFormatter.format(fs_res),
                        tool_results=[fs_res],
                        iterations=0,
                        execution_time_s=perf_counter() - start_time,
                    )

            result = self._execute_direct_command(
                tool_name=routed_command.tool_name,
                arguments=arguments,
            )

            # Fallback for unspecified targets ("Open Project X") when not in app catalogue
            # and not yet in ActionContext, but directly present in known folders/projects.
            if (
                routed_command.tool_name == "open_application"
                and (not result.success or (isinstance(result.data, dict) and result.data.get("status") == "not_found"))
                and self.file_manager is not None
                and arguments.get("app_name")
                and self.registry.exists("open_file_or_folder")
            ):
                resolved_dir = self.file_manager.discovery.resolve_named_location(str(arguments["app_name"]))
                if resolved_dir is not None and resolved_dir.exists():
                    fs_res = self._execute_direct_command("open_file_or_folder", {"target_path": str(resolved_dir)})
                    self._record_file_outcome("open_file_or_folder", fs_res)
                    return text, AgentResult(
                        response=ResponseFormatter.format(fs_res),
                        tool_results=[fs_res],
                        iterations=0,
                        execution_time_s=perf_counter() - start_time,
                    )

            if not self._is_cancelled(response_id, cancel_event):
                override_response = self._maybe_create_pending_action(
                    original_text=text,
                    tool_name=routed_command.tool_name,
                    arguments=arguments,
                    result=result,
                )
                self._record_outcome_context(routed_command.tool_name, result)
            else:
                override_response = None

            response = (
                override_response
                if override_response is not None
                else ResponseFormatter.format(result)
            )
            return text, AgentResult(
                response=response,
                tool_results=[result],
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        # Compound command guard.
        if self.command_router.preprocessor.is_compound_desktop_command(text):
            return text, AgentResult(
                response="Please provide one command at a time.",
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        # Precedence 8: Contextual "open it" / follow-ups.
        if re.fullmatch(r"(?:can\s+you\s+|could\s+you\s+|please\s+)*(?:open|launch|show)\s+(?:it|that)[.?]*", text, re.IGNORECASE):
            ambig = self.action_context.check_pronoun_ambiguity()
            if ambig:
                return text, AgentResult(
                    response=f"Did you mean {ambig[0]} or {ambig[1]}?",
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )
            sel_file = self.action_context.get_selected_file()
            if sel_file and sel_file.get("path") and self.registry.exists("open_file_or_folder"):
                res = self._execute_direct_command("open_file_or_folder", {"target_path": sel_file["path"]})
                self._record_file_outcome("open_file_or_folder", res)
                return text, AgentResult(
                    response=ResponseFormatter.format(res),
                    tool_results=[res],
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )
            last_app = self.action_context.get_last_controlled_app()
            if last_app and self.registry.exists("open_application"):
                res = self._execute_direct_command("open_application", {"app_name": last_app})
                self._record_outcome_context("open_application", res)
                return text, AgentResult(
                    response=ResponseFormatter.format(res),
                    tool_results=[res],
                    iterations=0,
                    execution_time_s=perf_counter() - start_time,
                )

        contextual_result = self._handle_contextual_app_request(
            text,
            start_time,
        )
        if contextual_result is not None:
            return text, contextual_result

        unresolved_msg = self._classify_unresolved_action_request(text)
        if unresolved_msg is not None:
            return text, AgentResult(
                response=unresolved_msg,
                iterations=0,
                execution_time_s=perf_counter() - start_time,
            )

        return text, None

    def _run_llm_stage(
        self,
        text: str,
        schemas: list[dict],
        start_time: float,
        response_id: str,
        cancel_event: Optional[Event],
    ) -> AgentResult:
        messages = self._build_messages(
            text,
            include_agent_instructions=bool(schemas),
        )
        tool_results: list[ToolResult] = []
        num_ctx = int(self.llm.DEFAULT_OPTIONS.get("num_ctx", ContextBudgetManager.DEFAULT_NUM_CTX))
        num_predict = int(self.llm.DEFAULT_OPTIONS.get("num_predict", 256))

        for iteration in range(1, self.max_iterations + 1):
            if self._is_cancelled(response_id, cancel_event):
                return AgentResult(
                    response="",
                    tool_results=tool_results,
                    iterations=iteration - 1,
                    execution_time_s=perf_counter() - start_time,
                )

            budgeted_messages = ContextBudgetManager.budget_messages(
                messages,
                schemas=schemas,
                num_ctx=num_ctx,
                num_predict=num_predict,
            )

            chat_kwargs = {
                "model": self.llm.model,
                "messages": budgeted_messages,
                "stream": False,
                "options": dict(self.llm.DEFAULT_OPTIONS),
                "keep_alive": self.llm.keep_alive,
            }
            if schemas:
                chat_kwargs["tools"] = schemas

            try:
                response = self.llm.client.chat(**chat_kwargs)
            except Exception as err:
                if "exceeds" in str(err).lower() and len(budgeted_messages) > 2:
                    # Fallback overflow recovery: keep system + latest user message only.
                    chat_kwargs["messages"] = [budgeted_messages[0], budgeted_messages[-1]]
                    response = self.llm.client.chat(**chat_kwargs)
                else:
                    raise

            if self._is_cancelled(response_id, cancel_event):
                return AgentResult(
                    response="",
                    tool_results=tool_results,
                    iterations=iteration,
                    execution_time_s=perf_counter() - start_time,
                )

            message = response.message
            tool_calls = message.tool_calls or []

            if not tool_calls:
                final_response = self._clean_response(message.content or "")
                final_response = self._enforce_response_grounding(
                    final_response,
                    tool_results,
                )
                return AgentResult(
                    response=final_response,
                    tool_results=tool_results,
                    iterations=iteration,
                    execution_time_s=perf_counter() - start_time,
                )

            remaining_calls = self.max_tool_calls - len(tool_results)
            if len(tool_calls) > remaining_calls:
                return AgentResult(
                    response="I've reached my tool execution limit. Please narrow down your request.",
                    tool_results=tool_results,
                    iterations=iteration,
                    execution_time_s=perf_counter() - start_time,
                )

            if iteration == self.max_iterations:
                break

            messages.append(message.model_dump(exclude_none=True))

            for tool_call in tool_calls:
                if self._is_cancelled(response_id, cancel_event):
                    return AgentResult(
                        response="",
                        tool_results=tool_results,
                        iterations=iteration,
                        execution_time_s=perf_counter() - start_time,
                    )

                name = tool_call.function.name
                raw_arguments = tool_call.function.arguments
                print(f"[AGENT] Requested tool: {name}")

                if not isinstance(raw_arguments, dict):
                    result = ToolResult(
                        success=False,
                        tool_name=name,
                        error="Tool arguments must be a dictionary.",
                    )
                else:
                    arguments = dict(raw_arguments)
                    print(f"[AGENT] Arguments: {arguments}")
                    result = self._execute_agent_tool(
                        name=name,
                        arguments=arguments,
                    )

                tool_results.append(result)
                self._log_tool_outcome(result)

                compact_payload = ContextBudgetManager.compact_tool_result(
                    name,
                    asdict(result),
                )
                messages.append({
                    "role": "tool",
                    "tool_name": name,
                    "content": json.dumps(
                        compact_payload,
                        ensure_ascii=False,
                    ),
                })

        return AgentResult(
            response="I couldn't complete that request within my reasoning limit.",
            tool_results=tool_results,
            iterations=self.max_iterations,
            execution_time_s=perf_counter() - start_time,
        )

    def run(
        self,
        text: str,
        cancel_event: Optional[Event] = None,
    ) -> AgentResult:
        start_time = perf_counter()
        text = text.strip()
        if not text:
            return AgentResult(response="")

        response_id = self._begin_response()
        effective_text, det_result = self._run_deterministic_stages(
            text=text,
            start_time=start_time,
            response_id=response_id,
            cancel_event=cancel_event,
        )
        if det_result is not None:
            return det_result

        schemas = self._select_relevant_schemas(effective_text)
        return self._run_llm_stage(
            text=effective_text,
            schemas=schemas,
            start_time=start_time,
            response_id=response_id,
            cancel_event=cancel_event,
        )

    def generate_stream(
        self,
        text: str,
        metrics: Optional[LLMStreamMetrics] = None,
        cancel_event: Optional[Event] = None,
    ) -> Iterator[str]:
        text = text.strip()
        if not text:
            return
        if cancel_event is not None and cancel_event.is_set():
            return

        start_time = perf_counter()
        response_id = self._begin_response()
        try:
            if self.file_manager is not None and hasattr(self.file_manager, "set_search_cancel_event"):
                self.file_manager.set_search_cancel_event(cancel_event)

            effective_text, det_result = self._run_deterministic_stages(
                text=text,
                start_time=start_time,
                response_id=response_id,
                cancel_event=cancel_event,
            )
            if self._is_cancelled(response_id, cancel_event):
                return

            if det_result is not None:
                print(
                    f"[AGENT] Iterations: {det_result.iterations} | "
                    f"Tools: {len(det_result.tool_results)} | "
                    f"Total: {det_result.execution_time_s:.2f}s"
                )
                response = det_result.response.strip()
                if not response:
                    return
                if metrics is not None:
                    elapsed = perf_counter() - start_time
                    metrics.ttft_s = elapsed
                    metrics.first_chunk_s = elapsed
                yield response
                return

            schemas = self._select_relevant_schemas(effective_text)

            # FAST STREAMING PATH: Stream non-claim tokens immediately; buffer only if the opening
            # prefix starts with an ungrounded claim/action starter so hallucinations never reach TTS.
            if not schemas:
                buf: list[str] = []
                released = False
                suspicious_prefixes = (
                    "i ", "i'", "coul", "not ", "desk", "file", "crea", "made",
                    "adde", "open", "laun", "star", "move", "copi", "rena",
                    "dele", "recy", "clos", "mini", "maxi", "rest", "swit",
                    "brin", "you'", "you ", "unab", "the ",
                )
                for delta in self.llm.generate_stream(
                    effective_text,
                    metrics=metrics,
                    cancel_event=cancel_event,
                ):
                    if self._is_cancelled(response_id, cancel_event):
                        return
                    if released:
                        yield delta
                        continue
                    buf.append(delta)
                    joined = "".join(buf)
                    joined_l = joined.lstrip().casefold()
                    has_state_hint = " is " in joined_l or " are " in joined_l
                    # Wait for at least 2 words so single-word deltas like "Chrome " + "is active." are validated together.
                    if (
                        not released
                        and len(joined_l.split()) >= 2
                        and not has_state_hint
                        and not joined_l.startswith(suspicious_prefixes)
                    ):
                        released = True
                        yield joined
                        continue
                    if any(p in delta for p in (".", "!", "?", "\n")) or len(joined) >= 160:
                        grounded = self._enforce_response_grounding(joined, [])
                        released = True
                        if grounded != joined:
                            yield grounded
                            return
                        yield joined
                if not released and buf:
                    joined = "".join(buf)
                    yield self._enforce_response_grounding(joined, [])
                return

            result = self._run_llm_stage(
                text=effective_text,
                schemas=schemas,
                start_time=start_time,
                response_id=response_id,
                cancel_event=cancel_event,
            )
            if self._is_cancelled(response_id, cancel_event):
                return

            print(
                f"[AGENT] Iterations: {result.iterations} | "
                f"Tools: {len(result.tool_results)} | "
                f"Total: {result.execution_time_s:.2f}s"
            )
            response = result.response.strip()
            if not response:
                return
            if metrics is not None:
                elapsed = perf_counter() - start_time
                metrics.ttft_s = elapsed
                metrics.first_chunk_s = elapsed
            yield response
        finally:
            if self.file_manager is not None and hasattr(self.file_manager, "set_search_cancel_event"):
                self.file_manager.set_search_cancel_event(None)
            if metrics is not None:
                metrics.total_s = perf_counter() - start_time
