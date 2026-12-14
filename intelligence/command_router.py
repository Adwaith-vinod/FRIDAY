import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from intelligence.command_preprocessor import (
    CommandPreprocessor,
    PreprocessedCommand,
)


@dataclass(frozen=True)
class RoutedCommand:

    tool_name: str

    arguments: dict[str, Any] = field(
        default_factory=dict
    )

    preprocessed: Optional[PreprocessedCommand] = None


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

        "show desktop": "show_desktop",
        "show the desktop": "show_desktop",
        "go to desktop": "show_desktop",
        "go to the desktop": "show_desktop",
        "minimize all windows": "show_desktop",
        "minimise all windows": "show_desktop",

        "switch back to the previous application": "switch_previous_window",
        "switch back to previous application": "switch_previous_window",
        "switch to the previous application": "switch_previous_window",
        "switch to previous application": "switch_previous_window",
        "switch back to the previous window": "switch_previous_window",
        "switch to the previous window": "switch_previous_window",
        "switch to previous window": "switch_previous_window",
        "return to the previous window": "switch_previous_window",
        "return to previous window": "switch_previous_window",
        "return to the previous application": "switch_previous_window",
        "return to previous application": "switch_previous_window",
        "go back to the previous application": "switch_previous_window",
        "go back to the previous window": "switch_previous_window",
        "previous window": "switch_previous_window",
        "previous application": "switch_previous_window",

    }

    DEFAULT_KNOWN_ALIASES = (
        "chrome",
        "google chrome",
        "notepad",
        "calculator",
        "calc",
        "spotify",
        "antigravity",
        "antigravity ide",
        "vscode",
        "vs code",
        "visual studio code",
        "edge",
        "microsoft edge",
        "msedge",
        "brave",
        "brave browser",
        "file explorer",
        "explorer",
        "task manager",
        "taskmgr",
        "paint",
        "mspaint",
        "discord",
        "whatsapp",
    )

    _WINDOW_INTENTS = frozenset({
        "open_application",
        "minimize_window",
        "maximize_window",
        "restore_window",
        "focus_window",
        "prepare_close_window",
    })

    def __init__(
        self,
        known_apps_provider: Optional[Callable[[], Iterable[str]]] = None,
        known_aliases: Optional[Iterable[str]] = None,
    ):
        aliases = (
            self.DEFAULT_KNOWN_ALIASES
            if known_aliases is None
            else known_aliases
        )
        self.preprocessor = CommandPreprocessor(
            known_apps_provider=known_apps_provider,
            known_aliases=aliases,
        )

    def normalize(self, text: str) -> str:
        text = text.strip().casefold()
        text = text.replace("\u2019", "'")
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

        tool_name = self.EXACT_COMMANDS.get(normalized)
        if tool_name:
            return RoutedCommand(tool_name=tool_name)

        preprocessed = self.preprocessor.preprocess(text)

        if preprocessed.normalized_candidate in self.EXACT_COMMANDS:
            return RoutedCommand(
                tool_name=self.EXACT_COMMANDS[
                    preprocessed.normalized_candidate
                ],
                preprocessed=preprocessed,
            )

        if preprocessed.is_ambiguous:
            return RoutedCommand(
                tool_name="__clarify_application__",
                arguments={
                    "reason": preprocessed.ambiguity_reason or "Ambiguous command.",
                    "original_text": preprocessed.original_text,
                },
                preprocessed=preprocessed,
            )

        if preprocessed.intent in self._WINDOW_INTENTS:
            return RoutedCommand(
                tool_name=preprocessed.intent,
                arguments=dict(preprocessed.arguments),
                preprocessed=preprocessed,
            )

        return None
