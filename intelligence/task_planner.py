import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from intelligence.file_commands import FileCommandParser


@dataclass(frozen=True)
class TaskStep:
    """Single validated step inside a dependent deterministic task plan."""

    step_index: int
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    target_ref: Optional[str] = None
    entity_kind: Optional[str] = None
    depends_on_previous: bool = False
    bind_target_path_from_prev: bool = False
    expected_prev_statuses: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskPlan:
    """Bounded, deterministic multi-step execution plan for safe dependent operations."""

    plan_id: str
    original_request: str
    steps: tuple[TaskStep, ...]
    missing_slots: tuple[str, ...] = ()
    entity_kind: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "original_request": self.original_request,
            "entity_kind": self.entity_kind,
            "steps": [
                {
                    "step_index": s.step_index,
                    "tool_name": s.tool_name,
                    "arguments": dict(s.arguments),
                    "target_ref": s.target_ref,
                    "entity_kind": s.entity_kind,
                    "depends_on_previous": s.depends_on_previous,
                    "bind_target_path_from_prev": s.bind_target_path_from_prev,
                    "expected_prev_statuses": list(s.expected_prev_statuses),
                }
                for s in self.steps
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskPlan":
        steps = tuple(
            TaskStep(
                step_index=int(s["step_index"]),
                tool_name=str(s["tool_name"]),
                arguments=dict(s.get("arguments") or {}),
                target_ref=s.get("target_ref"),
                entity_kind=s.get("entity_kind"),
                depends_on_previous=bool(s.get("depends_on_previous", False)),
                bind_target_path_from_prev=bool(s.get("bind_target_path_from_prev", False)),
                expected_prev_statuses=tuple(s.get("expected_prev_statuses") or ()),
            )
            for s in (data.get("steps") or [])
        )
        return cls(
            plan_id=str(data.get("plan_id") or uuid4().hex[:10]),
            original_request=str(data.get("original_request") or ""),
            steps=steps,
            entity_kind=data.get("entity_kind"),
        )


class TaskPlanner:
    """Recognize only safe, bounded, dependent two-step file/editor workflows deterministically."""

    _NEGATION_OR_QUESTION_RE = re.compile(
        r"^(?:don't|dont|do\s+not|never|not|why|how|what|when|where|who|should|explain|if|suppose|imagine)\b",
        re.IGNORECASE,
    )

    _EDITOR_OPEN_STEP_RE = re.compile(
        r"^(?:then\s+)?(?:open|launch)(?:\s+(?:it|that|that\s+folder|the\s+folder|this\s+folder|that\s+project|this\s+project))?\s+in\s+"
        r"(?P<editor>vs\s*code|vscode|visual\s+studio\s+code|antigravity(?:\s+ide)?|notepad\+\+|pycharm|cursor)$",
        re.IGNORECASE,
    )

    _EXPLORER_OPEN_STEP_RE = re.compile(
        r"^(?:then\s+)?(?:open|show)\s+(?:it|that|that\s+folder|the\s+folder|this\s+folder|that\s+file|the\s+file|this\s+file)$",
        re.IGNORECASE,
    )

    @classmethod
    def plan(cls, original_text: str) -> Optional[TaskPlan]:
        cleaned = FileCommandParser._strip_wrappers(original_text)
        if not cleaned:
            return None
        if cls._NEGATION_OR_QUESTION_RE.search(cleaned):
            return None

        # Split only on a single safe " and [then] " / ", and [then] " separator.
        parts = re.split(r"\s*,?\s+\band\b\s+", cleaned, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) != 2:
            return None

        first_raw = re.sub(r"^(?:now|please)\s+", "", parts[0].strip(), flags=re.IGNORECASE).strip(" ,;.")
        second_raw = parts[1].strip(" ,;.")
        if not first_raw or not second_raw:
            return None

        # Reject nested compound clauses inside either half.
        if re.search(r"\b(?:and|or|delete|remove|trash|recycle|move|after|before|if|unless)\b", second_raw, re.IGNORECASE):
            # Allow "or" only inside normal text? No, safest to keep step 2 clean & restricted.
            if not re.fullmatch(r"(?:then\s+)?open\b.+", second_raw, re.IGNORECASE):
                return None
            if re.search(r"\b(?:and|delete|remove|trash|recycle|move|after|before|if|unless)\b", second_raw, re.IGNORECASE):
                return None

        step1_cmd = FileCommandParser.parse(first_raw)
        if step1_cmd is None or step1_cmd.intent not in ("create_folder", "create_empty_file"):
            return None

        m_editor = cls._EDITOR_OPEN_STEP_RE.fullmatch(second_raw)
        if m_editor and step1_cmd.intent == "create_folder":
            editor = m_editor.group("editor").strip()
            s1 = TaskStep(
                step_index=0,
                tool_name="create_folder",
                arguments=dict(step1_cmd.arguments),
                target_ref=step1_cmd.target_ref,
                entity_kind="folder",
            )
            s2 = TaskStep(
                step_index=1,
                tool_name="open_folder_in_editor",
                arguments={"editor_name": editor},
                entity_kind="folder",
                depends_on_previous=True,
                bind_target_path_from_prev=True,
                expected_prev_statuses=("created_folder",),
            )
            return TaskPlan(
                plan_id=uuid4().hex[:10],
                original_request=original_text,
                steps=(s1, s2),
                missing_slots=step1_cmd.missing_slots,
                entity_kind="folder",
            )

        if cls._EXPLORER_OPEN_STEP_RE.fullmatch(second_raw):
            expected_status = "created_folder" if step1_cmd.intent == "create_folder" else "created_file"
            s1 = TaskStep(
                step_index=0,
                tool_name=step1_cmd.intent,
                arguments=dict(step1_cmd.arguments),
                target_ref=step1_cmd.target_ref,
                entity_kind=step1_cmd.entity_kind,
            )
            s2 = TaskStep(
                step_index=1,
                tool_name="open_file_or_folder",
                arguments={},
                entity_kind="folder" if step1_cmd.intent == "create_folder" else "file",
                depends_on_previous=True,
                bind_target_path_from_prev=True,
                expected_prev_statuses=(expected_status,),
            )
            return TaskPlan(
                plan_id=uuid4().hex[:10],
                original_request=original_text,
                steps=(s1, s2),
                missing_slots=step1_cmd.missing_slots,
                entity_kind=step1_cmd.entity_kind,
            )

        return None
