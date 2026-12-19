from dataclasses import dataclass
from time import perf_counter
from typing import Any, Optional

from tools.permissions import (
    ConfirmationAuthorization,
    FileConfirmationAuthorization,
    PermissionManager,
)
from tools.registry import ToolRegistry


@dataclass
class ToolResult:

    success: bool
    tool_name: str
    data: Any = None
    error: str | None = None
    execution_time_s: float = 0.0
    action_outcome: str | None = None

    def __post_init__(self):
        if self.action_outcome is None:
            if isinstance(self.data, dict) and isinstance(self.data.get("status"), str):
                self.action_outcome = self.data["status"]
            elif self.success:
                self.action_outcome = "completed"
            else:
                self.action_outcome = "failed"


class ToolExecutor:

    def __init__(
        self,
        registry: ToolRegistry,
        permissions: PermissionManager,
    ):
        self.registry = registry
        self.permissions = permissions

    def _validate_arguments(
        self,
        schema: dict,
        arguments: dict,
    ):
        if not isinstance(arguments, dict):
            raise TypeError("Tool arguments must be a dictionary.")

        properties = schema.get("properties", {})
        required = schema.get("required", [])

        for name in required:
            if name not in arguments:
                raise ValueError(f"Missing required argument: {name}")

        for name, value in arguments.items():
            if name not in properties:
                raise ValueError(f"Unexpected argument: {name}")

            expected_type = properties[name].get("type")

            type_map = {
                "string": str,
                "integer": int,
                "number": (int, float),
                "boolean": bool,
                "object": dict,
                "array": list,
            }

            if expected_type not in type_map:
                raise ValueError(f"Unsupported argument type: {expected_type}")

            valid = isinstance(value, type_map[expected_type])

            if expected_type in ("integer", "number") and isinstance(value, bool):
                valid = False

            if not valid:
                raise TypeError(f"Invalid type for argument: {name}")

    def execute(
        self,
        name: str,
        arguments: dict | None = None,
        authorization: Optional[ConfirmationAuthorization | FileConfirmationAuthorization] = None,
        session_id: Optional[str] = None,
    ) -> ToolResult:
        start_time = perf_counter()

        if arguments is None:
            arguments = {}

        try:
            tool = self.registry.get(name)

            try:
                decision = self.permissions.evaluate(
                    tool,
                    authorization=authorization,
                    arguments=arguments,
                    session_id=session_id,
                )
            except TypeError:
                # Backward compatibility for simple mocked PermissionManager subclasses.
                decision = self.permissions.evaluate(tool)

            if not decision.allowed:
                return ToolResult(
                    success=False,
                    tool_name=name,
                    error=decision.reason,
                    execution_time_s=perf_counter() - start_time,
                )

            self._validate_arguments(
                tool.parameters,
                arguments,
            )

            data = tool.handler(**arguments)

            return ToolResult(
                success=True,
                tool_name=name,
                data=data,
                execution_time_s=perf_counter() - start_time,
            )

        except Exception as error:
            return ToolResult(
                success=False,
                tool_name=name,
                error=str(error),
                execution_time_s=perf_counter() - start_time,
            )
