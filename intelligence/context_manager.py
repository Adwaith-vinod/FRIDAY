import json
import math
import re
from typing import Any

from tools.registry import PermissionLevel, ToolRegistry


class ContextToolSelector:
    """Select only relevant READ_ONLY tool schemas per query so LLM context stays lean."""

    TOOL_GROUPS: dict[str, frozenset[str]] = {
        "system": frozenset({
            "get_current_time",
            "get_current_date",
            "get_battery_status",
            "get_cpu_usage",
            "get_ram_usage",
            "get_disk_usage",
        }),
        "application": frozenset({
            "find_application",
            "list_applications",
        }),
        "process_window": frozenset({
            "get_application_status",
            "get_application_memory",
            "get_top_memory_processes",
            "list_open_applications",
            "get_active_window",
            "get_application_window_status",
        }),
        "file": frozenset({
            "resolve_known_folder",
            "search_files",
            "list_directory",
            "get_file_info",
        }),
    }

    _GROUP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
        (
            "system",
            re.compile(
                r"\b(?:time|clock|date|day|today|battery|power|charge|charging|"
                r"cpu|processor|ram|memory|disk|storage|free\s+space)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "application",
            re.compile(
                r"\b(?:installed|application|applications|apps|program|software|"
                r"find\s+app|list\s+app)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "process_window",
            re.compile(
                r"\b(?:running|open\s+app|open\s+application|active\s+window|foreground|"
                r"window|windows|minimized|maximized|top\s+memory|process|processes|using\s+ram|ram\s+usage)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "file",
            re.compile(
                r"\b(?:file|files|folder|folders|directory|directories|path|paths|"
                r"downloads|documents|desktop|pictures|videos|music|resume|pdf|"
                r"word|excel|powerpoint|python\s+file|modified|how\s+large|how\s+many\s+files)\b",
                re.IGNORECASE,
            ),
        ),
    )

    # Purely conceptual/explanatory questions generally need 0 tools.
    _CONCEPTUAL_PREFIX_RE = re.compile(
        r"^(?:explain|what\s+is\s+(?:a|an|the)?\s*(?:difference|meaning|concept)|"
        r"define|describe|why\s+does|how\s+does\s+(?:a|an)\s+|tell\s+me\s+about|teach\s+me)\b",
        re.IGNORECASE,
    )

    @classmethod
    def select_groups(
        cls,
        query: str,
        has_active_file_context: bool = False,
    ) -> set[str]:
        q = (query or "").strip()
        if not q:
            return set()

        selected: set[str] = set()
        for group_name, pattern in cls._GROUP_PATTERNS:
            if pattern.search(q):
                selected.add(group_name)

        # Avoid dragging file/process tools into pure educational queries like
        # "Explain what a mute button does" or "Explain machine learning".
        if cls._CONCEPTUAL_PREFIX_RE.match(q) and not re.search(
            r"\b(?:my|this|selected|current|inside|in\s+[a-z]\s+drive|downloads|documents|desktop)\b",
            q,
            re.IGNORECASE,
        ):
            selected.discard("file")
            selected.discard("application")
            selected.discard("process_window")

        if has_active_file_context and re.search(r"\b(?:it|this|that|selected|size|modified)\b", q, re.IGNORECASE):
            if "file" not in selected and not cls._CONCEPTUAL_PREFIX_RE.match(q):
                selected.add("file")

        return selected

    @classmethod
    def select_read_only_schemas(
        cls,
        query: str,
        registry: ToolRegistry,
        has_active_file_context: bool = False,
    ) -> list[dict]:
        groups = cls.select_groups(query, has_active_file_context=has_active_file_context)
        if not groups:
            return []

        allowed_names: set[str] = set()
        for grp in groups:
            allowed_names.update(cls.TOOL_GROUPS.get(grp, ()))

        return [
            tool.to_schema()
            for tool in registry.list_tools()
            if tool.permission == PermissionLevel.READ_ONLY and tool.name in allowed_names
        ]


class ContextBudgetManager:
    """Conservative Qwen token estimator and message/tool-result compactor."""

    CHARS_PER_TOKEN = 2.8
    MESSAGE_OVERHEAD_TOKENS = 12
    DEFAULT_NUM_CTX = 4096
    DEFAULT_SAFETY_MARGIN = 320
    MAX_TOOL_RESULT_CHARS = 1400

    @classmethod
    def estimate_text_tokens(cls, text: str) -> int:
        if not text:
            return 0
        return math.ceil(len(text) / cls.CHARS_PER_TOKEN)

    @classmethod
    def estimate_schemas_tokens(cls, schemas: list[dict]) -> int:
        if not schemas:
            return 0
        serialized = json.dumps(schemas, ensure_ascii=False, separators=(",", ":"))
        return math.ceil(len(serialized) / cls.CHARS_PER_TOKEN) + 24

    @classmethod
    def estimate_messages_tokens(cls, messages: list[dict[str, Any]]) -> int:
        total = 0
        for msg in messages:
            content = msg.get("content") or ""
            total += cls.estimate_text_tokens(str(content)) + cls.MESSAGE_OVERHEAD_TOKENS
            if msg.get("tool_calls"):
                total += cls.estimate_text_tokens(
                    json.dumps(msg["tool_calls"], ensure_ascii=False, separators=(",", ":"))
                )
        return total

    @classmethod
    def estimate_total_tokens(
        cls,
        messages: list[dict[str, Any]],
        schemas: list[dict] | None = None,
    ) -> int:
        return cls.estimate_messages_tokens(messages) + cls.estimate_schemas_tokens(schemas or [])

    @classmethod
    def compact_tool_result(cls, tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Shrink oversized tool payloads (e.g. list_directory/search_files) before LLM serialization."""
        compacted = dict(payload)
        data = compacted.get("data")
        if isinstance(data, dict):
            d = dict(data)
            if isinstance(d.get("entries"), list) and len(d["entries"]) > 8:
                trimmed = [
                    {
                        "name": e.get("name"),
                        "is_dir": e.get("is_dir"),
                        "size_bytes": e.get("size_bytes"),
                    }
                    for e in d["entries"][:8]
                    if isinstance(e, dict)
                ]
                d["entries"] = trimmed
                d["truncated_for_context"] = True
            if isinstance(d.get("searched_locations"), list) and len(d["searched_locations"]) > 3:
                d["searched_locations"] = d["searched_locations"][:3]
            compacted["data"] = d

        raw_json = json.dumps(compacted, ensure_ascii=False)
        if len(raw_json) > cls.MAX_TOOL_RESULT_CHARS and isinstance(compacted.get("data"), dict):
            d = dict(compacted["data"])
            if isinstance(d.get("entries"), list):
                d["entries"] = [
                    {"name": e.get("name"), "is_dir": e.get("is_dir")}
                    for e in d["entries"][:4]
                    if isinstance(e, dict)
                ]
                d["truncated_for_context"] = True
            compacted["data"] = d

        return compacted

    @classmethod
    def budget_messages(
        cls,
        messages: list[dict[str, Any]],
        schemas: list[dict] | None = None,
        num_ctx: int = DEFAULT_NUM_CTX,
        num_predict: int = 256,
        safety_margin: int = DEFAULT_SAFETY_MARGIN,
    ) -> list[dict[str, Any]]:
        """Guarantee total prompt + schemas + reserve stays strictly under num_ctx before every LLM call."""
        if not messages:
            return []

        budget = max(512, num_ctx - num_predict - safety_margin)
        schema_tokens = cls.estimate_schemas_tokens(schemas or [])
        avail_for_msgs = max(256, budget - schema_tokens)

        working = [dict(m) for m in messages]
        # Truncate any single absurdly large user prompt if necessary.
        max_single_msg_chars = int(avail_for_msgs * 0.55 * cls.CHARS_PER_TOKEN)
        for idx, msg in enumerate(working):
            if idx == 0:
                continue
            content = msg.get("content")
            if isinstance(content, str) and len(content) > max_single_msg_chars and msg.get("role") == "user":
                msg["content"] = content[:max_single_msg_chars] + "... [truncated]"

        if cls.estimate_messages_tokens(working) <= avail_for_msgs:
            return working

        # Preserve system prompt (index 0) and trim oldest history/tool turns cleanly.
        system_msg = working[0]
        rest = working[1:]

        # Always keep the latest turn / latest tool chain if possible, dropping from index 0 of rest.
        while len(rest) > 1 and cls.estimate_messages_tokens([system_msg, *rest]) > avail_for_msgs:
            # Drop complete old user+assistant pairs cleanly when dropping history, else oldest message.
            if len(rest) >= 2 and rest[0].get("role") == "user" and rest[1].get("role") == "assistant" and not rest[1].get("tool_calls"):
                rest = rest[2:]
            else:
                rest = rest[1:]

        return [system_msg, *rest]
