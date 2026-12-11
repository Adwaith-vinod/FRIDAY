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

    ALLOWED_SAFE_ACTIONS = frozenset({
        "open_application",
    })

    def evaluate(
        self,
        tool: Tool,
    ) -> PermissionDecision:

        if (
            tool.permission
            == PermissionLevel.READ_ONLY
        ):

            return PermissionDecision(
                allowed=True,
                reason="Read-only operation allowed.",
            )

        if (
            tool.permission
            == PermissionLevel.SAFE_ACTION
        ):

            if tool.name in self.ALLOWED_SAFE_ACTIONS:

                return PermissionDecision(
                    allowed=True,
                    reason="Approved safe action.",
                )

            return PermissionDecision(
                allowed=False,
                reason="Safe action is not enabled.",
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