import re

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RoutedCommand:

    tool_name: str

    arguments: dict[str, Any] = field(
        default_factory=dict
    )


class CommandRouter:

    APPLICATION_PATTERN = re.compile(
        r"^(?:(?:can|could|would) you )?"
        r"(?:please )?"
        r"(?:open|launch|start)\s+"
        r"(?P<app_name>.+)$",
        re.IGNORECASE,
    )

    UNSAFE_TARGET_PATTERN = re.compile(
        r"\b(?:and|then|after|before|if|unless|"
        r"without|while|but|or|not|never|"
        r"don't|dont|do not|instead)\b",
        re.IGNORECASE,
    )

    EXACT_COMMANDS = {

        "what time is it": "get_current_time",
        "what is the time": "get_current_time",
        "tell me the time": "get_current_time",
        "current time": "get_current_time",

        "what is today's date": "get_current_date",
        "what is the date": "get_current_date",
        "what day is it": "get_current_date",
        "today's date": "get_current_date",

        "what is my battery percentage": "get_battery_status",
        "check my battery": "get_battery_status",
        "check battery": "get_battery_status",
        "battery status": "get_battery_status",
        "how much battery is left": "get_battery_status",

        "check cpu usage": "get_cpu_usage",
        "what is my cpu usage": "get_cpu_usage",

        "check ram usage": "get_ram_usage",
        "what is my ram usage": "get_ram_usage",
        "check memory usage": "get_ram_usage",

        "which applications are open": "list_open_applications",
        "what applications are open": "list_open_applications",
        "list open applications": "list_open_applications",
        "which apps are open": "list_open_applications",

        "which application am i using": "get_active_window",
        "which application am i currently using": "get_active_window",
        "what application am i using": "get_active_window",
        "which app am i using": "get_active_window",
        "what is the active window": "get_active_window",

    }

    def normalize(self, text: str) -> str:

        text = text.strip().casefold()

        text = text.replace("’", "'")

        text = re.sub(r"\s+", " ", text)

        text = text.rstrip(".?!").strip()

        return text

    def route(
        self,
        text: str,
    ) -> RoutedCommand | None:

        normalized = self.normalize(text)

        if not normalized:

            return None

        tool_name = self.EXACT_COMMANDS.get(
            normalized
        )

        if tool_name:

            return RoutedCommand(
                tool_name=tool_name,
            )

        application_match = (
            self.APPLICATION_PATTERN.fullmatch(
                normalized
            )
        )

        if application_match:

            app_name = application_match.group(
                "app_name"
            ).strip()

            if app_name.endswith(" please"):

                app_name = app_name[:-7].strip()

            if not app_name:

                return None

            if self.UNSAFE_TARGET_PATTERN.search(
                app_name
            ):

                return None

            if not re.fullmatch(
                r"[\w .+-]{1,80}",
                app_name,
            ):

                return None

            return RoutedCommand(
                tool_name="open_application",
                arguments={
                    "app_name": app_name,
                },
            )

        return None