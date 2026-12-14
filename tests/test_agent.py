import unittest

from unittest.mock import Mock, patch

from intelligence.agent import FridayAgent
from intelligence.llm import LocalLLM

from tools.registry import ToolRegistry
from tools.system_tools import register_system_tools
from tools.permissions import PermissionManager
from tools.executor import ToolExecutor


def create_response(content="", tool_calls=None):

    message = Mock()

    message.content = content

    message.tool_calls = tool_calls or []

    message.model_dump.return_value = {
        "role": "assistant",
        "content": content,
    }

    response = Mock()

    response.message = message

    return response


def create_tool_call(name, arguments=None):

    tool_call = Mock()

    tool_call.function.name = name

    tool_call.function.arguments = (
        arguments if arguments is not None else {}
    )

    return tool_call


class TestFridayAgent(unittest.TestCase):

    def setUp(self):

        self.registry = ToolRegistry()

        register_system_tools(self.registry)

        self.executor = ToolExecutor(
            registry=self.registry,
            permissions=PermissionManager(),
        )

        with patch("intelligence.llm.Client"):

            self.llm = LocalLLM()

        self.agent = FridayAgent(
            llm=self.llm,
            registry=self.registry,
            executor=self.executor,
        )

    def test_normal_conversation(self):

        self.llm.client.chat.return_value = (
            create_response(
                content="Hello, boss."
            )
        )

        result = self.agent.run("Hello")

        self.assertEqual(
            result.response,
            "Hello, boss.",
        )

        self.assertEqual(
            result.tool_results,
            [],
        )

        self.assertEqual(
            result.iterations,
            1,
        )

    def test_single_tool_call(self):

        self.llm.client.chat.side_effect = [

            create_response(
                tool_calls=[
                    create_tool_call(
                        "get_current_time"
                    )
                ]
            ),

            create_response(
                content="Here is the current time, boss."
            ),
        ]

        result = self.agent.run(
            "Could you check the local clock for me?"
        )

        self.assertEqual(
            len(result.tool_results),
            1,
        )

        self.assertTrue(
            result.tool_results[0].success
        )

        self.assertEqual(
            result.iterations,
            2,
        )

    def test_multiple_tool_calls(self):

        self.llm.client.chat.side_effect = [

            create_response(
                tool_calls=[
                    create_tool_call(
                        "get_current_time"
                    ),
                    create_tool_call(
                        "get_ram_usage"
                    ),
                ]
            ),

            create_response(
                content="System check complete, boss."
            ),
        ]

        result = self.agent.run(
            "Check the time and RAM."
        )

        self.assertEqual(
            len(result.tool_results),
            2,
        )

        self.assertTrue(
            all(
                item.success
                for item in result.tool_results
            )
        )

    def test_unknown_tool(self):

        self.llm.client.chat.side_effect = [

            create_response(
                tool_calls=[
                    create_tool_call(
                        "unknown_tool"
                    )
                ]
            ),

            create_response(
                content="That tool is unavailable, boss."
            ),
        ]

        result = self.agent.run(
            "Perform an unknown operation."
        )

        self.assertFalse(
            result.tool_results[0].success
        )

    def test_invalid_tool_arguments(self):

        self.llm.client.chat.side_effect = [

            create_response(
                tool_calls=[
                    create_tool_call(
                        "get_disk_usage",
                        {"drive": 123},
                    )
                ]
            ),

            create_response(
                content="Invalid drive, boss."
            ),
        ]

        result = self.agent.run(
            "Check my disk."
        )

        self.assertFalse(
            result.tool_results[0].success
        )

    def test_iteration_limit(self):

        self.llm.client.chat.return_value = (
            create_response(
                tool_calls=[
                    create_tool_call(
                        "get_current_time"
                    )
                ]
            )
        )

        result = self.agent.run(
            "Check the time repeatedly."
        )

        self.assertEqual(
            result.iterations,
            3,
        )

        self.assertIn(
            "reasoning limit",
            result.response,
        )

    def test_tool_call_limit(self):

        self.llm.client.chat.return_value = (
            create_response(
                tool_calls=[
                    create_tool_call(
                        "get_current_time"
                    )
                    for _ in range(7)
                ]
            )
        )

        result = self.agent.run(
            "Check the time."
        )

        self.assertEqual(
            len(result.tool_results),
            0,
        )

        self.assertIn(
            "execution limit",
            result.response,
        )

    def test_empty_request(self):

        result = self.agent.run("   ")

        self.assertEqual(
            result.response,
            "",
        )

        self.llm.client.chat.assert_not_called()

    def test_tool_results_returned_to_model(self):

        self.llm.client.chat.side_effect = [

            create_response(
                tool_calls=[
                    create_tool_call(
                        "get_current_date"
                    )
                ]
            ),

            create_response(
                content="Here is today's date, boss."
            ),
        ]

        self.agent.run(
            "Do you know which day of the month it is right now?"
        )

        messages = (
            self.llm.client.chat
            .call_args.kwargs["messages"]
        )

        self.assertEqual(
            messages[-1]["role"],
            "tool",
        )

        self.assertEqual(
            messages[-1]["tool_name"],
            "get_current_date",
        )

        self.assertIn(
            '"success": true',
            messages[-1]["content"],
        )

    def test_invalid_configuration(self):

        with self.assertRaises(ValueError):

            FridayAgent(
                llm=self.llm,
                registry=self.registry,
                executor=self.executor,
                max_iterations=0,
            )

        with self.assertRaises(ValueError):

            FridayAgent(
                llm=self.llm,
                registry=self.registry,
                executor=self.executor,
                max_tool_calls=0,
            )

    def test_deterministic_time_and_date_routing(self):

        time_result = self.agent.run("What time is it?")
        date_result = self.agent.run("What is today's date?")

        self.assertEqual(time_result.iterations, 0)
        self.assertEqual(len(time_result.tool_results), 1)
        self.assertEqual(time_result.tool_results[0].tool_name, "get_current_time")
        self.assertTrue(time_result.tool_results[0].success)
        self.assertTrue(time_result.response.startswith("It's "))

        self.assertEqual(date_result.iterations, 0)
        self.assertEqual(len(date_result.tool_results), 1)
        self.assertEqual(date_result.tool_results[0].tool_name, "get_current_date")
        self.assertTrue(date_result.tool_results[0].success)
        self.assertTrue(date_result.response.startswith("Today is "))

        self.llm.client.chat.assert_not_called()

    def test_agent_blocks_non_read_only_tools_from_llm_fallback(self):

        from tools.registry import PermissionLevel, Tool

        safe_handler = Mock(return_value={"status": "launch_requested"})
        self.registry.register(
            Tool(
                name="open_application",
                description="Launch app",
                parameters={
                    "type": "object",
                    "properties": {"app_name": {"type": "string"}},
                    "required": ["app_name"],
                },
                handler=safe_handler,
                permission=PermissionLevel.SAFE_ACTION,
            )
        )

        self.llm.client.chat.side_effect = [
            create_response(
                tool_calls=[
                    create_tool_call("open_application", {"app_name": "Chrome"})
                ]
            ),
            create_response(content="I can't run that directly without an explicit command."),
        ]

        result = self.agent.run("Maybe think about opening Chrome?")

        self.assertEqual(len(result.tool_results), 1)
        self.assertFalse(result.tool_results[0].success)
        self.assertIn("authorized command", result.tool_results[0].error)
        safe_handler.assert_not_called()


if __name__ == "__main__":

    unittest.main()