import unittest

from unittest.mock import Mock

from tools.registry import (
    Tool,
    ToolRegistry,
    PermissionLevel,
)

from tools.permissions import PermissionManager
from tools.executor import ToolExecutor
from tools.system_tools import register_system_tools


class TestToolExecutor(unittest.TestCase):

    def setUp(self):

        self.registry = ToolRegistry()

        register_system_tools(self.registry)

        self.permissions = PermissionManager()

        self.executor = ToolExecutor(
            registry=self.registry,
            permissions=self.permissions,
        )

    def test_current_time(self):

        result = self.executor.execute(
            "get_current_time"
        )

        self.assertTrue(result.success)

        self.assertIn("time", result.data)

    def test_current_date(self):

        result = self.executor.execute(
            "get_current_date"
        )

        self.assertTrue(result.success)

        self.assertIn("date", result.data)

    def test_ram_usage(self):

        result = self.executor.execute(
            "get_ram_usage"
        )

        self.assertTrue(result.success)

        self.assertGreater(
            result.data["total_gib"],
            0,
        )

    def test_unknown_tool(self):

        result = self.executor.execute(
            "unknown_tool"
        )

        self.assertFalse(result.success)

    def test_missing_argument(self):

        result = self.executor.execute(
            "get_disk_usage"
        )

        self.assertFalse(result.success)

        self.assertIn(
            "Missing required argument",
            result.error,
        )

    def test_invalid_argument_type(self):

        result = self.executor.execute(
            "get_disk_usage",
            {"drive": 123},
        )

        self.assertFalse(result.success)

    def test_unexpected_argument(self):

        result = self.executor.execute(
            "get_current_time",
            {"unknown": "value"},
        )

        self.assertFalse(result.success)

    def test_invalid_arguments_container(self):

        result = self.executor.execute(
            "get_current_time",
            [],
        )

        self.assertFalse(result.success)

    def test_restricted_tool(self):

        handler = Mock()

        self.registry.register(
            Tool(
                name="restricted_tool",
                description="Restricted operation",
                parameters={
                    "type": "object",
                    "properties": {},
                },
                handler=handler,
                permission=PermissionLevel.RESTRICTED,
            )
        )

        result = self.executor.execute(
            "restricted_tool"
        )

        self.assertFalse(result.success)

        handler.assert_not_called()

    def test_confirmation_required(self):

        handler = Mock()

        self.registry.register(
            Tool(
                name="install_application",
                description="Install an application",
                parameters={
                    "type": "object",
                    "properties": {},
                },
                handler=handler,
                permission=(
                    PermissionLevel.CONFIRMATION_REQUIRED
                ),
            )
        )

        result = self.executor.execute(
            "install_application"
        )

        self.assertFalse(result.success)

        handler.assert_not_called()

    def test_safe_action_disabled(self):

        handler = Mock()

        self.registry.register(
            Tool(
                name="open_application",
                description="Open an application",
                parameters={
                    "type": "object",
                    "properties": {},
                },
                handler=handler,
                permission=PermissionLevel.SAFE_ACTION,
            )
        )

        result = self.executor.execute(
            "open_application"
        )

        self.assertFalse(result.success)

        handler.assert_not_called()

    def test_handler_exception(self):

        handler = Mock(
            side_effect=RuntimeError("Tool failed")
        )

        self.registry.register(
            Tool(
                name="failing_tool",
                description="Failing function",
                parameters={
                    "type": "object",
                    "properties": {},
                },
                handler=handler,
                permission=PermissionLevel.READ_ONLY,
            )
        )

        result = self.executor.execute(
            "failing_tool"
        )

        self.assertFalse(result.success)

        self.assertEqual(
            result.error,
            "Tool failed",
        )


if __name__ == "__main__":

    unittest.main()