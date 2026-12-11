from dataclasses import dataclass
from typing import Callable, Any
from enum import Enum


class PermissionLevel(str, Enum):

    READ_ONLY = "read_only"
    SAFE_ACTION = "safe_action"
    CONFIRMATION_REQUIRED = "confirmation_required"
    RESTRICTED = "restricted"


@dataclass(frozen=True)
class Tool:

    name: str
    description: str
    parameters: dict
    handler: Callable[..., Any]

    permission: PermissionLevel = PermissionLevel.RESTRICTED

    def to_schema(self) -> dict:

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:

    def __init__(self):

        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool):

        if not tool.name.strip():
            raise ValueError("Tool name cannot be empty.")

        if tool.name in self._tools:

            raise ValueError(
                f"Tool already registered: {tool.name}"
            )

        if not callable(tool.handler):

            raise TypeError(
                "Tool handler must be callable."
            )

        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:

        if name not in self._tools:

            raise KeyError(
                f"Unknown tool: {name}"
            )

        return self._tools[name]

    def exists(self, name: str) -> bool:

        return name in self._tools

    def list_tools(self) -> list[Tool]:

        return list(self._tools.values())

    def get_schemas(self) -> list[dict]:

        return [
            tool.to_schema()
            for tool in self._tools.values()
        ]

    @property
    def tool_count(self) -> int:

        return len(self._tools)