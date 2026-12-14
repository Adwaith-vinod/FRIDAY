from tools.executor import ToolResult


class ResponseFormatter:

    @staticmethod
    def format(result: ToolResult) -> str:

        if not result.success:

            return "I couldn't complete that request."

        data = result.data

        if not isinstance(data, dict):

            return "I couldn't interpret the result."

        tool_name = result.tool_name

        if tool_name == "open_application":

            return ResponseFormatter._format_application(
                data
            )

        if tool_name == "get_current_time":

            time = data.get("time")

            if time:
                return f"It's {time}."

        if tool_name == "get_current_date":

            date = data.get("date")
            day = data.get("day")

            if date and day:
                return f"Today is {day}, {date}."

        if tool_name == "get_battery_status":

            if not data.get("available"):

                return "Battery information is unavailable."

            percentage = data.get("percentage")

            if percentage is not None:

                return (
                    f"Your battery is at "
                    f"{percentage:g} percent."
                )

        if tool_name == "get_cpu_usage":

            usage = data.get("usage_percent")

            if usage is not None:

                return (
                    f"CPU usage is currently "
                    f"{usage:g} percent."
                )

        if tool_name == "get_ram_usage":

            usage = data.get("usage_percent")

            if usage is not None:

                return (
                    f"Memory usage is currently "
                    f"{usage:g} percent."
                )

        if tool_name == "get_active_window":

            if data.get("status") == "detected":

                application = data.get("application")

                if application:

                    return (
                        f"You're currently using "
                        f"{application}."
                    )

            return "I couldn't detect the active application."

        if tool_name == "list_open_applications":

            applications = data.get(
                "applications", []
            )

            names = [
                app["application"]
                for app in applications
                if app.get("application")
            ]

            if not names:

                return "I couldn't detect any open applications."

            if len(names) == 1:

                return f"{names[0]} is open."

            names_text = (
                ", ".join(names[:-1])
                + " and "
                + names[-1]
            )

            return f"{names_text} are open."

        return "I couldn't interpret the tool result."

    @staticmethod
    def _format_application(data: dict) -> str:

        status = data.get("status")

        name = (
            data.get("name")
            or data.get("requested_name")
            or "that application"
        )

        if status == "launch_requested":

            return f"Opening {name}."

        if status == "not_found":

            return f"I couldn't find {name}."

        if status == "clarification_required":

            alternatives = data.get(
                "alternatives", []
            )

            if len(alternatives) == 1:

                return (
                    f"Did you mean "
                    f"{alternatives[0]}?"
                )

            if alternatives:

                choices = ", ".join(
                    alternatives[:3]
                )

                return (
                    f"Which application did you mean: "
                    f"{choices}?"
                )

            return "Which application did you mean?"

        if status == "failed":

            return f"I couldn't open {name}."

        if status == "invalid_request":

            return "Which application should I open?"

        return "I couldn't confirm the launch request."