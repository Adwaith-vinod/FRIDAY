import unittest

from tools.executor import ToolResult
from intelligence.response_formatter import ResponseFormatter


class TestResponseFormatter(unittest.TestCase):

    def test_successful_launch(self):

        result = ToolResult(
            success=True,
            tool_name="open_application",
            data={
                "status": "launch_requested",
                "name": "Google Chrome",
            },
        )

        self.assertEqual(
            ResponseFormatter.format(result),
            "Opening Google Chrome.",
        )

    def test_application_not_found(self):

        result = ToolResult(
            success=True,
            tool_name="open_application",
            data={
                "status": "not_found",
                "requested_name": "Chrome",
            },
        )

        self.assertEqual(
            ResponseFormatter.format(result),
            "I couldn't find Chrome.",
        )

    def test_launch_failure(self):

        result = ToolResult(
            success=True,
            tool_name="open_application",
            data={
                "status": "failed",
                "name": "Chrome",
            },
        )

        self.assertEqual(
            ResponseFormatter.format(result),
            "I couldn't open Chrome.",
        )

    def test_execution_failure(self):

        result = ToolResult(
            success=False,
            tool_name="open_application",
            error="Permission denied",
        )

        self.assertEqual(
            ResponseFormatter.format(result),
            "I couldn't complete that request.",
        )

    def test_clarification(self):

        result = ToolResult(
            success=True,
            tool_name="open_application",
            data={
                "status": "clarification_required",
                "alternatives": ["Google Chrome"],
            },
        )

        self.assertEqual(
            ResponseFormatter.format(result),
            "Did you mean Google Chrome?",
        )

    def test_battery(self):

        result = ToolResult(
            success=True,
            tool_name="get_battery_status",
            data={
                "available": True,
                "percentage": 65.0,
            },
        )

        self.assertEqual(
            ResponseFormatter.format(result),
            "Your battery is at 65 percent.",
        )

    def test_active_application(self):

        result = ToolResult(
            success=True,
            tool_name="get_active_window",
            data={
                "status": "detected",
                "application": "Visual Studio Code",
            },
        )

        self.assertEqual(
            ResponseFormatter.format(result),
            "You're currently using Visual Studio Code.",
        )

    def test_open_applications(self):

        result = ToolResult(
            success=True,
            tool_name="list_open_applications",
            data={
                "applications": [
                    {"application": "Chrome"},
                    {"application": "Notepad"},
                ],
            },
        )

        self.assertEqual(
            ResponseFormatter.format(result),
            "Chrome and Notepad are open.",
        )

    def test_unknown_status(self):

        result = ToolResult(
            success=True,
            tool_name="open_application",
            data={"status": "unknown"},
        )

        self.assertEqual(
            ResponseFormatter.format(result),
            "I couldn't confirm the launch request.",
        )


if __name__ == "__main__":

    unittest.main()