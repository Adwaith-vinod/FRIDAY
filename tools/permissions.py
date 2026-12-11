from dataclasses import dataclass

from tools.registry import (
    Tool,
    PermissionLevel,
)


@dataclass(frozen=True)
class PermissionDecision:

    allowed: bool
    reason: str


class PermissionManager:

    def evaluate(
        self,
        tool: Tool,
    ) -> PermissionDecision:

        if tool.permission == PermissionLevel.READ_ONLY:

            return PermissionDecision(
                allowed=True,
                reason="Read-only operation allowed.",
            )

        if tool.permission == PermissionLevel.SAFE_ACTION:

            return PermissionDecision(
                allowed=False,
                reason=(
                    "Action execution is not enabled yet."
                ),
            )

        if (
            tool.permission
            == PermissionLevel.CONFIRMATION_REQUIRED
        ):

            return PermissionDecision(
                allowed=False,
                reason="User confirmation is required.",
            )

        return PermissionDecision(
            allowed=False,
            reason="This operation is restricted.",
        )