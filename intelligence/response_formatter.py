from tools.executor import ToolResult


class ResponseFormatter:

    _NUMBER_WORDS = {
        1: "one",
        2: "two",
        3: "three",
        4: "four",
        5: "five",
    }

    @classmethod
    def _number_word(cls, count: int) -> str:
        return cls._NUMBER_WORDS.get(count, str(count))

    @staticmethod
    def format(result: ToolResult) -> str:
        if not result.success:
            err = (result.error or "").lower()
            if "expired" in err:
                return "That confirmation has expired."
            return "I couldn't complete that request."

        data = result.data

        if not isinstance(data, dict):
            return "I couldn't interpret the result."

        tool_name = result.tool_name

        if tool_name == "open_application":
            return ResponseFormatter._format_application(data)

        if tool_name in (
            "minimize_window",
            "maximize_window",
            "restore_window",
            "focus_window",
            "prepare_close_window",
            "close_window",
            "show_desktop",
            "switch_previous_window",
        ):
            return ResponseFormatter._format_window_action(tool_name, data)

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
                return f"Your battery is at {percentage:g} percent."

        if tool_name == "get_cpu_usage":
            usage = data.get("usage_percent")
            if usage is not None:
                return f"CPU usage is currently {usage:g} percent."

        if tool_name == "get_ram_usage":
            usage = data.get("usage_percent")
            if usage is not None:
                return f"Memory usage is currently {usage:g} percent."

        if tool_name == "get_active_window":
            if data.get("status") == "detected":
                application = data.get("application")
                if application:
                    return f"You're currently using {application}."

            return "I couldn't detect the active application."

        if tool_name == "list_open_applications":
            applications = data.get("applications", [])
            names = [
                app["application"]
                for app in applications
                if app.get("application")
            ]

            if not names:
                return "I couldn't detect any open applications."

            if len(names) == 1:
                return f"{names[0]} is open."

            names_text = ", ".join(names[:-1]) + " and " + names[-1]
            return f"{names_text} are open."

        return "I couldn't interpret the tool result."

    @staticmethod
    def _format_application(data: dict) -> str:
        status = data.get("status")

        name = (
            data.get("name")
            or data.get("application")
            or data.get("requested_name")
            or "that application"
        )

        if status == "launch_requested":
            if data.get("running_without_detected_window"):
                return f"{name} is running in the background. Requesting Windows to open it."
            if data.get("new_window"):
                return f"Opening a new {name} window."
            return f"Opening {name}."

        if status == "focused":
            return f"Bringing {name} to the front."

        if status == "already_focused":
            return f"{name} is already in focus."

        if status == "focus_unconfirmed":
            return "Windows didn't confirm the window switch."

        if status == "already_running":
            return f"{name} is already running."

        if status == "not_found":
            return f"I couldn't find {name}."

        if status == "broken_shortcut":
            return f"The application shortcut for {name} appears to be broken."

        if status == "clarification_required":
            if data.get("clarification_kind") == "window_selection":
                count = int(data.get("window_count", 2))
                return (
                    f"There are {ResponseFormatter._number_word(count)} "
                    f"{name} windows. Which one should I bring to the front?"
                )

            alternatives = data.get("alternatives", [])

            if len(alternatives) == 1:
                return f"Did you mean {alternatives[0]}?"

            if alternatives:
                choices = ", ".join(alternatives[:3])
                return f"Which application did you mean: {choices}?"

            return "Which application did you mean?"

        if status == "launch_cancelled":
            return "The application launch was canceled."

        if status == "elevation_required":
            return "Windows requires additional permission to open that application."

        if status == "permission_denied":
            return f"Permission was denied to open {name}."

        if status in ("failed", "launch_failed"):
            return f"I couldn't open {name}."

        if status == "invalid_request":
            return "Which application should I open?"

        return "I couldn't confirm the launch request."

    @staticmethod
    def _format_window_action(tool_name: str, data: dict) -> str:
        status = data.get("status")
        app = (
            data.get("application")
            or data.get("requested_name")
            or "that application"
        )

        if status == "minimized":
            return f"{app} is minimized."

        if status == "maximized":
            return f"{app} is maximized."

        if status == "restored":
            return f"{app} is restored."

        if status == "focused":
            if data.get("already_focused"):
                return f"{app} is already in focus."
            return f"Bringing {app} to the front."

        if status == "focus_unconfirmed":
            return "Windows didn't confirm the window switch."

        if status == "state_change_unconfirmed":
            return f"Windows didn't confirm the window change for {app}."

        if status == "window_not_found":
            return f"I couldn't find an open {app} window."

        if status == "window_unavailable":
            return "That window is no longer available."

        if status == "previous_window_unavailable":
            return "I couldn't find a previous application window to switch back to."

        if status == "clarification_required":
            count = int(data.get("window_count", 2))
            count_word = ResponseFormatter._number_word(count)
            if tool_name == "prepare_close_window":
                return f"There are {count_word} {app} windows. Which one should I close?"
            return f"There are {count_word} {app} windows. Which one did you mean?"

        if status == "confirmation_required":
            ordinal = data.get("ordinal_label")
            if ordinal:
                return f"Should I close the {ordinal} {app} window?"
            return f"Should I close {app}?"

        if status == "close_verified":
            return f"Closed {app}."

        if status == "close_requested":
            if data.get("ordinal_label"):
                return f"I've requested that {app} window to close."
            return f"I've requested {app} to close."

        if status == "close_failed":
            return f"I couldn't close {app}."

        if status == "desktop_shown":
            return "Showing the desktop."

        if status == "desktop_action_unconfirmed":
            return "I requested Windows to show the desktop, though I couldn't verify all windows minimized."

        if status == "desktop_action_failed":
            return "I couldn't show the desktop."

        if status == "window_action_failed":
            return f"I couldn't update the {app} window."

        if status == "invalid_request":
            return "Which application window did you mean?"

        return "I couldn't complete that window action."
