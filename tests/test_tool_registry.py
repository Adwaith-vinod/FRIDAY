import unittest

from tools.registry import (
    Tool,
    ToolRegistry,
    PermissionLevel,
)

from tools.system_tools import register_system_tools


class TestToolRegistry(unittest.TestCase):

    def setUp(self):

        self.registry = ToolRegistry()

        register_system_tools(self.registry)

    def test_tool_count(self):

        self.assertEqual(
            self.registry.tool_count,
            6,
        )

    def test_existing_tool(self):

        self.assertTrue(
            self.registry.exists("get_current_time")
        )

    def test_unknown_tool(self):

        with self.assertRaises(KeyError):

            self.registry.get("unknown_tool")

    def test_duplicate_registration(self):

        tool = self.registry.get("get_current_time")

        with self.assertRaises(ValueError):

            self.registry.register(tool)

    def test_tool_schema(self):

        tool = self.registry.get("get_disk_usage")

        schema = tool.to_schema()

        self.assertEqual(
            schema["type"],
            "function",
        )

        self.assertEqual(
            schema["function"]["name"],
            "get_disk_usage",
        )

        self.assertEqual(
            schema["function"]["parameters"]["required"],
            ["drive"],
        )

    def test_all_schemas(self):

        self.assertEqual(
            len(self.registry.get_schemas()),
            6,
        )

    def test_read_only_permissions(self):

        for tool in self.registry.list_tools():

            self.assertEqual(
                tool.permission,
                PermissionLevel.READ_ONLY,
            )

    def test_default_permission_is_restricted(self):

        tool = Tool(
            name="test_tool",
            description="Test function",
            parameters={},
            handler=lambda: None,
        )

        self.assertEqual(
            tool.permission,
            PermissionLevel.RESTRICTED,
        )


if __name__ == "__main__":

    unittest.main()