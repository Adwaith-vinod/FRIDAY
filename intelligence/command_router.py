import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from intelligence.command_preprocessor import (
    CommandPreprocessor,
    PreprocessedCommand,
)
from intelligence.domain_classifier import CommandDomainClassifier
from intelligence.file_commands import (
    FileCommandParser,
    ParsedFileCommand,
)
from intelligence.task_planner import TaskPlan, TaskPlanner
from speech.interruption_detector import InterruptionDetector


@dataclass(frozen=True)
class RoutedCommand:

    tool_name: str

    arguments: dict[str, Any] = field(
        default_factory=dict
    )

    preprocessed: Optional[PreprocessedCommand] = None
    file_command: Optional[ParsedFileCommand] = None
    task_plan: Optional[TaskPlan] = None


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
        "go back": "switch_previous_window",
        "switch back": "switch_previous_window",
        "switch to the last application": "switch_previous_window",
        "switch to last application": "switch_previous_window",
        "last application": "switch_previous_window",
        "last window": "switch_previous_window",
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

        # Precedence 1: Interruption / standalone Mute control command (including repeated Mute).
        stripped_raw = text.strip()
        mute_parsed = InterruptionDetector.parse_mute_command(stripped_raw)
        if mute_parsed is not None:
            _, followup = mute_parsed
            return RoutedCommand(
                tool_name="__control_mute__",
                arguments={"followup_text": followup},
            )

        # Precedence 2 / 7: Exact system / session / desktop navigation commands.
        tool_name = self.EXACT_COMMANDS.get(normalized)
        if tool_name:
            return RoutedCommand(tool_name=tool_name)

        # Precedence 3.5: Domain classification (browser/web & unsupported code editing)
        # Checked BEFORE FileCommandParser so "Search for ML in Chrome" never routes to search_files.
        domain_cls = CommandDomainClassifier.classify(text)
        if domain_cls.domain == "browser":
            return RoutedCommand(
                tool_name="__unsupported_browser__",
                arguments={"message": domain_cls.message or "Browser automation isn't available yet.", "target": domain_cls.target or "browser"},
            )
        if domain_cls.domain == "coding":
            return RoutedCommand(
                tool_name="__unsupported_coding__",
                arguments={"message": domain_cls.message or "Editing file contents isn't supported yet.", "target": domain_cls.target or ""},
            )

        preprocessed = self.preprocessor.preprocess(text)

        if preprocessed.normalized_candidate in self.EXACT_COMMANDS:
            return RoutedCommand(
                tool_name=self.EXACT_COMMANDS[
                    preprocessed.normalized_candidate
                ],
                preprocessed=preprocessed,
            )

        # Conservative clarification for app-only utterances ("Chrome, Notepad")
        app_only = self.preprocessor.detect_app_only_utterance(text)
        if app_only is not None:
            return RoutedCommand(
                tool_name="__clarify_apps__",
                arguments={"apps": app_only},
                preprocessed=preprocessed,
            )

        # Conservative clarification for ambiguous phonetic/garbled app commands ("Prose, Chrome", "It's back to Chrome")
        ambig_asr = self.preprocessor.detect_ambiguous_asr_app_command(text)
        if ambig_asr is not None:
            return RoutedCommand(
                tool_name="__clarify_ambiguous_app__",
                arguments=ambig_asr,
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

        # Precedence 4: Safe multi-step task planner BEFORE generic compound rejection,
        # plus read-only file questions and explicit file/folder commands.
        stripped_text = preprocessed.original_text.strip()
        task_plan = TaskPlanner.plan(stripped_text)
        if task_plan is not None:
            return RoutedCommand(
                tool_name="__execute_task_plan__",
                arguments={"plan_id": task_plan.plan_id},
                preprocessed=preprocessed,
                task_plan=task_plan,
            )

        read_only_info = FileCommandParser.parse_read_only_question(stripped_text)
        if read_only_info is not None:
            return RoutedCommand(
                tool_name=read_only_info.intent,
                arguments=dict(read_only_info.arguments),
                preprocessed=preprocessed,
                file_command=read_only_info,
            )

        uncertain_asr = FileCommandParser.parse_uncertain_asr(stripped_text)
        if uncertain_asr is not None:
            return RoutedCommand(
                tool_name=uncertain_asr.intent,
                arguments=dict(uncertain_asr.arguments),
                preprocessed=preprocessed,
                file_command=uncertain_asr,
            )

        drive_mention = FileCommandParser.parse_incomplete_drive_mention(stripped_text)
        if drive_mention is not None:
            return RoutedCommand(
                tool_name=drive_mention.intent,
                arguments=dict(drive_mention.arguments),
                preprocessed=preprocessed,
                file_command=drive_mention,
            )

        if (
            not self.preprocessor._EXPLICIT_NEGATION_OR_QUESTION_RE.search(stripped_text)
            and not self.preprocessor.is_compound_desktop_command(stripped_text)
        ):
            file_cmd = FileCommandParser.parse(stripped_text)
            if file_cmd is not None:
                if file_cmd.is_rejected_bulk:
                    return RoutedCommand(
                        tool_name="__file_bulk_blocked__",
                        arguments={"reason": file_cmd.ambiguity_reason or "Bulk deletion is not allowed."},
                        preprocessed=preprocessed,
                        file_command=file_cmd,
                    )
                return RoutedCommand(
                    tool_name=file_cmd.intent,
                    arguments=dict(file_cmd.arguments),
                    preprocessed=preprocessed,
                    file_command=file_cmd,
                )

        # Precedence 5 & 6: Window and application operations.
        if preprocessed.intent in self._WINDOW_INTENTS:
            return RoutedCommand(
                tool_name=preprocessed.intent,
                arguments=dict(preprocessed.arguments),
                preprocessed=preprocessed,
            )

        # Conservative ASR hint ONLY when text clearly mangles a safe well-known command (never auto-executes).
        suggestion = self.preprocessor.suggest_safe_correction(stripped_text)
        if suggestion is not None:
            return RoutedCommand(
                tool_name="__clarify_suggestion__",
                arguments={"suggestion": suggestion},
                preprocessed=preprocessed,
            )

        return None
