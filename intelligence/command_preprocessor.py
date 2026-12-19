import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional


@dataclass(frozen=True)
class PreprocessedCommand:
    """Structured result of deterministic command preprocessing."""

    original_text: str
    normalized_candidate: str
    intent: Optional[str] = None
    app_name: Optional[str] = None
    arguments: dict[str, Any] = field(default_factory=dict)
    is_ambiguous: bool = False
    ambiguity_reason: Optional[str] = None
    target_ref: Optional[str] = None  # "foreground" | "last_controlled" | None


class CommandPreprocessor:
    """Normalize speech transcripts cleanly without mutating conversational inputs."""

    _EXPLICIT_NEGATION_OR_QUESTION_RE = re.compile(
        r"^(?:don't|dont|do\s+not|never|not|why|how|what|when|where|who|"
        r"should|explain|if|suppose|imagine|i\s+opened|we\s+opened|they\s+opened|"
        r"you\s+opened|i\s+(?:don't|dont|do\s+not|wouldn't|would\s+not|never)\s+want)\b",
        re.IGNORECASE,
    )

    _UNSAFE_TARGET_CONNECTOR_RE = re.compile(
        r"\b(?:and|then|after|before|if|unless|without|while|but|or|"
        r"not|never|don't|dont|do\s+not|instead|because|when|"
        r"is|are|was|were|has|have|had|does|do|did|will|would|"
        r"should|can|could|may|might|must)\b",
        re.IGNORECASE,
    )

    _COMPOUND_DESKTOP_COMMAND_RE = re.compile(
        r"\b(?:open|launch|start|close|exit|quit|minimize|minimise|"
        r"maximize|maximise|restore|focus|switch\s+to|bring|"
        r"find|search|create|make|copy|move|rename|delete|remove|trash|recycle)\b.+\b(?:and|then)\b.+\b"
        r"(?:open|launch|start|close|exit|quit|minimize|minimise|"
        r"maximize|maximise|restore|focus|switch\s+to|bring|"
        r"find|search|create|make|copy|move|rename|delete|remove|trash|recycle|[a-z]+)\b",
        re.IGNORECASE,
    )

    _NON_APP_PHRASES = frozenset({
        "source",
        "source software",
        "source code",
        "mind",
        "minded",
        "up",
        "it",
        "that",
        "this",
        "them",
        "the door",
        "a window",
        "the window",
        "desktop",
        "the desktop",
        "sleep",
        "bed",
    })

    _FOREGROUND_REFS = frozenset({
        "this window",
        "the current window",
        "current window",
        "this application",
        "the current application",
        "current application",
        "this app",
        "the current app",
        "current app",
    })

    _LAST_CONTROLLED_REFS = frozenset({
        "it",
        "that window",
        "that application",
        "that app",
    })

    _CONVERSATIONAL_STOPWORDS = frozenset({
        "i", "me", "my", "we", "our", "you", "your", "he", "she", "they", "it",
        "is", "are", "was", "were", "am", "be", "been", "being",
        "has", "have", "had", "do", "does", "did",
        "can", "could", "would", "should", "will", "shall", "may", "might", "must",
        "what", "why", "how", "when", "where", "who", "which",
        "tell", "explain", "describe", "compare", "prefer", "like", "love",
        "hate", "think", "know", "want", "need", "use", "used", "using",
        "about", "between", "versus", "vs", "than", "better", "features",
        "and", "or", "but", "if", "unless", "not", "never", "dont", "don't",
        "a", "an", "the", "this", "that", "these", "those",
        "yes", "yeah", "yep", "yup", "no", "nope", "nah", "ok", "okay",
        "thanks", "thank", "hello", "hi", "hey", "bye", "goodbye", "please",
        "browser", "editor", "software", "program", "application", "app",
    })

    _UNICODE_REPLACEMENTS = str.maketrans({
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    })

    _WINDOW_PHRASE_PATTERNS: tuple[tuple[str, re.Pattern[str], dict[str, Any]], ...] = (
        (
            "open_application",
            re.compile(
                r"^(?:open|launch|start)[\s,;]+(?:a\s+new|another)\s+(?P<target>.+?)\s+window$",
                re.IGNORECASE,
            ),
            {"new_window": True},
        ),
        (
            "minimize_window",
            re.compile(
                r"^(?:minimize|minimise)(?:[\s,;:\-]+(?P<target>.+)|(?P<joined>[A-Za-z0-9].+))$",
                re.IGNORECASE,
            ),
            {},
        ),
        (
            "maximize_window",
            re.compile(
                r"^(?:maximize|maximise)(?:[\s,;:\-]+(?P<target>.+)|(?P<joined>[A-Za-z0-9].+))$",
                re.IGNORECASE,
            ),
            {},
        ),
        (
            "maximize_window",
            re.compile(
                r"^make[\s,;]+(?P<target>.+?)\s+(?:full\s*size|fullscreen|full\s+screen)$",
                re.IGNORECASE,
            ),
            {},
        ),
        (
            "restore_window",
            re.compile(
                r"^return[\s,;]+(?P<target>.+?)\s+to\s+normal\s+size$",
                re.IGNORECASE,
            ),
            {"normal_size": True},
        ),
        (
            "restore_window",
            re.compile(
                r"^unmaximize[\s,;:\-]+(?P<target>.+)$",
                re.IGNORECASE,
            ),
            {"normal_size": True},
        ),
        (
            "restore_window",
            re.compile(
                r"^restore(?:[\s,;:\-]+(?P<target>.+)|(?P<joined>[A-Za-z0-9].+))$",
                re.IGNORECASE,
            ),
            {"normal_size": False},
        ),
        (
            "focus_window",
            re.compile(
                r"^bring[\s,;]+(?P<target>.+?)\s+(?:to\s+(?:the\s+)?front|forward|back|up)$",
                re.IGNORECASE,
            ),
            {},
        ),
        (
            "focus_window",
            re.compile(
                r"^(?:bring\s+up|show\s+me)(?:[\s,;:\-]+(?P<target>.+))$",
                re.IGNORECASE,
            ),
            {},
        ),
        (
            "focus_window",
            re.compile(
                r"^(?:(?:switch\s+(?:back|over)\s+to|switch[\s,;]+back\s+to|switch\s+to|"
                r"go\s+back\s+to|go\s+to|return\s+to|change\s+to|"
                r"take\s+me\s+(?:back\s+)?to|get\s+me\s+(?:back\s+)?to|"
                r"focus\s+on|focus))"
                r"(?:[\s,;:\-]+(?P<target>.+)|(?P<joined>[A-Za-z0-9].+))$",
                re.IGNORECASE,
            ),
            {},
        ),
        (
            "prepare_close_window",
            re.compile(
                r"^(?:close|exit|quit)(?:[\s,;:\-]+(?P<target>.+)|(?P<joined>[A-Za-z0-9].+))$",
                re.IGNORECASE,
            ),
            {},
        ),
    )

    _OPEN_VERB_RE = re.compile(
        r"^(?P<verb>open|launch|start)"
        r"(?:[\s,;:\-]+(?P<rest>.+)|(?P<joined>[A-Za-z0-9].+))$",
        re.IGNORECASE,
    )

    def __init__(
        self,
        known_apps_provider: Optional[Callable[[], Iterable[str]]] = None,
        known_aliases: Optional[Iterable[str]] = None,
    ):
        self._known_apps_provider = known_apps_provider
        self._static_aliases = {
            self._canonical_key(alias): alias.lower()
            for alias in (known_aliases or ())
            if alias
        }

    @staticmethod
    def _canonical_key(text: str) -> str:
        return re.sub(r"[^a-z0-9]", "", text.casefold())

    def _clean_unicode_and_spaces(self, text: str) -> str:
        cleaned = text.translate(self._UNICODE_REPLACEMENTS)
        return re.sub(r"\s+", " ", cleaned).strip()

    def _strip_outer_punctuation(self, text: str) -> str:
        return text.strip(" \t\r\n.,?!;:\"'")

    def _known_target_keys(self) -> dict[str, str]:
        targets = dict(self._static_aliases)
        if self._known_apps_provider is not None:
            try:
                for name in self._known_apps_provider() or ():
                    if not name:
                        continue
                    cleaned = self._strip_outer_punctuation(
                        self._clean_unicode_and_spaces(name)
                    ).casefold()
                    key = self._canonical_key(cleaned)
                    if key and key not in targets:
                        targets[key] = cleaned
            except Exception:
                pass
        return targets

    def _resolve_joined_target(self, suffix: str) -> Optional[str]:
        """Split a joined verb+app token (e.g. OpenNotepad) only when target is known."""
        candidate = self._strip_outer_punctuation(suffix).casefold()
        if not candidate:
            return None

        key = self._canonical_key(candidate)
        if not key:
            return None

        targets = self._known_target_keys()
        if key in targets:
            return targets[key]

        spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", suffix).strip().casefold()
        spaced_key = self._canonical_key(spaced)
        if spaced_key in targets:
            return targets[spaced_key]

        return None

    def _detect_ambiguous_leading_phrase(
        self,
        normalized_text: str,
    ) -> Optional[PreprocessedCommand]:
        """Detect patterns like 'Edge, Open, Antigravity' without executing either."""
        match = re.match(
            r"^(?P<prefix>[^,;]+)[,;]+\s*(?P<verb>open|launch|start|close|minimize|minimise|maximize|maximise|restore)[\s,;]+(?P<target>.+)$",
            normalized_text,
            re.IGNORECASE,
        )
        if not match:
            return None

        prefix = match.group("prefix").strip().casefold()
        if prefix in {"friday", "hey friday", "please", "okay", "ok", "now", "well", "no", "sorry", "actually", "oops"}:
            return None

        if self._EXPLICIT_NEGATION_OR_QUESTION_RE.search(prefix):
            return None

        return PreprocessedCommand(
            original_text=normalized_text,
            normalized_candidate=normalized_text,
            intent="clarify_application",
            is_ambiguous=True,
            ambiguity_reason="Multiple possible application targets or leading context.",
        )

    def _strip_self_correction(self, text: str) -> str:
        """Strip safe leading conversational self-corrections when followed by an explicit command."""
        candidate = self._strip_outer_punctuation(text)
        if not candidate:
            return candidate

        # Handle "No, I am not back in Chrome, switch back to Chrome"
        m_not_in = re.match(
            r"^no[\s,;]+i\s+(?:am|'m)\s+not\s+(?:back\s+)?in\s+[^,;]+[,;]+\s*(?P<rest>.+)$",
            candidate,
            re.IGNORECASE,
        )
        if m_not_in:
            rest = m_not_in.group("rest").strip(" ,;:")
            if not self._EXPLICIT_NEGATION_OR_QUESTION_RE.search(rest) and not re.search(r"\bjust\s+explain\b", rest, re.IGNORECASE):
                return rest

        # Handle "No, switch to Chrome", "No, I meant minimize Chrome", "Actually, open Brave"
        m_lead = re.match(
            r"^(?:no|sorry|actually|oops)[\s,;]+(?:(?:i\s+meant|i\s+want\s+(?:you\s+)?to|please)[\s,;]+)?(?P<rest>.+)$",
            candidate,
            re.IGNORECASE,
        )
        if m_lead:
            rest = m_lead.group("rest").strip(" ,;:")
            if (
                rest
                and not self._EXPLICIT_NEGATION_OR_QUESTION_RE.search(rest)
                and not re.search(r"\bjust\s+explain\b", rest, re.IGNORECASE)
                and re.match(
                    r"^(?:open|launch|start|close|exit|quit|minimize|minimise|maximize|maximise|"
                    r"restore|focus|switch|go|return|bring|change|take\s+me|get\s+me|show\s+me)\b",
                    rest,
                    re.IGNORECASE,
                )
            ):
                return rest

        return candidate

    def _strip_polite_wrappers(self, text: str) -> str:
        result = self._strip_self_correction(text)
        for _ in range(2):
            m = re.match(
                r"^(?:(?:can|could|would|will)\s+you[\s,;]*|i\s+want\s+(?:you\s+)?to[\s,;]*|please[\s,;]+)(?P<rest>.+)$",
                result,
                re.IGNORECASE,
            )
            if not m:
                break
            result = m.group("rest").strip(" ,;:")
        result = re.sub(
            r"[\s,;]+(?:please|instead)$",
            "",
            result,
            flags=re.IGNORECASE,
        ).strip(" ,;:")
        return result

    def _validate_target(
        self,
        raw_target: Optional[str],
        raw_joined: Optional[str],
        allow_contextual: bool = False,
    ) -> tuple[Optional[str], Optional[str], bool]:
        """Return (resolved_app_name, target_ref, is_comma_ambiguous)."""
        if raw_joined is not None:
            resolved = self._resolve_joined_target(raw_joined)
            return resolved, None, False

        if raw_target is None:
            return None, None, False

        cleaned = self._strip_outer_punctuation(raw_target).casefold()
        if "," in cleaned or ";" in cleaned:
            return None, None, True

        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            return None, None, False

        if allow_contextual:
            if cleaned in self._FOREGROUND_REFS:
                return None, "foreground", False
            if cleaned in self._LAST_CONTROLLED_REFS:
                return None, "last_controlled", False

        if cleaned in self._NON_APP_PHRASES or cleaned.startswith("source "):
            return None, None, False

        if re.match(r"^(?:(?:the|my|a)\s+)?(?:folder|directory|document|the\s+file)\b", cleaned) or (
            cleaned.startswith("file ") and cleaned != "file explorer"
        ) or cleaned.endswith((" folder", " directory", " file", " pdf")):
            return None, None, False

        if self._UNSAFE_TARGET_CONNECTOR_RE.search(cleaned):
            return None, None, False

        if not re.fullmatch(r"[\w .+-]{1,80}", cleaned):
            return None, None, False

        return cleaned, None, False

    def is_compound_desktop_command(self, text: str) -> bool:
        """Detect unsupported multi-action desktop commands like 'Close Chrome and Notepad'."""
        if not text or not text.strip():
            return False
        cleaned = self._strip_outer_punctuation(
            self._clean_unicode_and_spaces(text).casefold()
        )
        if self._EXPLICIT_NEGATION_OR_QUESTION_RE.search(cleaned):
            return False
        return bool(self._COMPOUND_DESKTOP_COMMAND_RE.search(cleaned))

    def preprocess(self, original_text: str) -> PreprocessedCommand:
        """Analyze raw transcript and return normalized command metadata safely."""
        if not original_text or not original_text.strip():
            return PreprocessedCommand(
                original_text=original_text or "",
                normalized_candidate="",
            )

        cleaned = self._clean_unicode_and_spaces(original_text)
        lowered = cleaned.casefold()
        stripped = self._strip_outer_punctuation(lowered)

        if not stripped:
            return PreprocessedCommand(
                original_text=original_text,
                normalized_candidate="",
            )

        if self._EXPLICIT_NEGATION_OR_QUESTION_RE.search(stripped):
            return PreprocessedCommand(
                original_text=original_text,
                normalized_candidate=stripped,
            )

        ambiguous = self._detect_ambiguous_leading_phrase(stripped)
        if ambiguous is not None:
            return PreprocessedCommand(
                original_text=original_text,
                normalized_candidate=stripped,
                intent=ambiguous.intent,
                is_ambiguous=True,
                ambiguity_reason=ambiguous.ambiguity_reason,
            )

        exact_candidate = re.sub(
            r"\s+",
            " ",
            self._strip_polite_wrappers(stripped),
        ).strip(" .,?!")

        tail_candidate = self._strip_polite_wrappers(cleaned)

        # 1. Check window management & explicit new-window phrases first.
        for intent, pattern, extra_args in self._WINDOW_PHRASE_PATTERNS:
            m = pattern.fullmatch(tail_candidate)
            if not m:
                continue

            groups = m.groupdict()
            raw_target = groups.get("target")
            raw_joined = groups.get("joined")
            allow_ctx = intent != "open_application"

            app_name, target_ref, comma_ambig = self._validate_target(
                raw_target,
                raw_joined,
                allow_contextual=allow_ctx,
            )
            if comma_ambig:
                return PreprocessedCommand(
                    original_text=original_text,
                    normalized_candidate=exact_candidate,
                    intent="clarify_application",
                    is_ambiguous=True,
                    ambiguity_reason="Multiple comma-separated targets in command.",
                )

            if target_ref is not None:
                return PreprocessedCommand(
                    original_text=original_text,
                    normalized_candidate=exact_candidate,
                    intent=intent,
                    arguments=dict(extra_args),
                    target_ref=target_ref,
                )

            if app_name is not None:
                args = {"app_name": app_name}
                args.update(extra_args)
                return PreprocessedCommand(
                    original_text=original_text,
                    normalized_candidate=exact_candidate,
                    intent=intent,
                    app_name=app_name,
                    arguments=args,
                )

            return PreprocessedCommand(
                original_text=original_text,
                normalized_candidate=exact_candidate,
            )

        # 2. Standard open / launch / start application matching.
        verb_match = self._OPEN_VERB_RE.fullmatch(tail_candidate)
        if not verb_match:
            return PreprocessedCommand(
                original_text=original_text,
                normalized_candidate=exact_candidate,
            )

        verb = verb_match.group("verb").casefold()
        app_name, _, comma_ambig = self._validate_target(
            verb_match.group("rest"),
            verb_match.group("joined"),
            allow_contextual=False,
        )
        if comma_ambig:
            return PreprocessedCommand(
                original_text=original_text,
                normalized_candidate=exact_candidate,
                intent="clarify_application",
                is_ambiguous=True,
                ambiguity_reason="Multiple comma-separated targets in command.",
            )

        if app_name is None:
            return PreprocessedCommand(
                original_text=original_text,
                normalized_candidate=exact_candidate,
            )

        normalized_cmd = f"{verb} {app_name}"
        return PreprocessedCommand(
            original_text=original_text,
            normalized_candidate=normalized_cmd,
            intent="open_application",
            app_name=app_name,
            arguments={"app_name": app_name},
        )

    _CLOSE_PHONETIC_LOOKALIKES = frozenset({
        "prose", "vos", "cloz", "clows", "cloes", "clothes", "blows", "glows", "flows",
    })

    def detect_app_only_utterance(self, text: str) -> Optional[list[str]]:
        """Detect utterances consisting strictly of 2+ known app names (e.g. 'Chrome, Notepad')."""
        if not text or not text.strip():
            return None
        cleaned = self._strip_outer_punctuation(self._clean_unicode_and_spaces(text)).casefold()
        if not cleaned or "?" in text:
            return None
        parts = [
            p.strip(" ,;:")
            for p in re.split(r"(?:\s*,\s*|\s+and\s+)", cleaned, flags=re.IGNORECASE)
            if p.strip(" ,;:")
        ]
        if len(parts) < 2:
            return None
        targets = self._known_target_keys()
        resolved: list[str] = []
        for part in parts:
            key = self._canonical_key(part)
            if not key or key not in targets:
                return None
            resolved.append(targets[key])
        return resolved

    def detect_ambiguous_asr_app_command(self, text: str) -> Optional[dict[str, str]]:
        """Conservatively detect likely misrecognized app commands without auto-executing."""
        if not text or not text.strip():
            return None
        cleaned = self._strip_outer_punctuation(self._clean_unicode_and_spaces(text)).casefold()
        if not cleaned or "?" in text:
            return None

        # Example: "It's back to Chrome" / "Its back to Chrome"
        m_garbled_switch = re.fullmatch(r"(?:it's|its)\s+back\s+to\s+(?P<app>.+)", cleaned, re.IGNORECASE)
        if m_garbled_switch:
            raw_app = m_garbled_switch.group("app").strip()
            key = self._canonical_key(raw_app)
            targets = self._known_target_keys()
            if key in targets:
                return {
                    "app_name": targets[key],
                    "possible_verb": "switch",
                    "kind": "garbled_switch",
                }

        # Example: "Prose, Chrome" / "Vos, Chrome" (close phonetic lookalikes for "close")
        m_phonetic = re.fullmatch(r"(?P<word>[a-z]+)[\s,;]+(?P<app>.+)", cleaned, re.IGNORECASE)
        if m_phonetic:
            first_word = m_phonetic.group("word").casefold()
            if first_word in self._CLOSE_PHONETIC_LOOKALIKES:
                raw_app = m_phonetic.group("app").strip()
                key = self._canonical_key(raw_app)
                targets = self._known_target_keys()
                if key in targets:
                    return {
                        "app_name": targets[key],
                        "possible_verb": "close",
                        "kind": "phonetic_ambiguity",
                    }

        return None

    @staticmethod
    def suggest_safe_correction(text: str) -> Optional[str]:
        """Conservatively suggest a likely command when ASR produces a close phonetic error without executing."""
        cf = re.sub(r"[^a-z0-9\s]", "", text.casefold()).strip()
        if cf in ("pop and downloads", "pop in downloads", "open download"):
            return "Open Downloads"
        if cf in ("pop and documents", "pop in documents"):
            return "Open Documents"
        return None

    def extract_standalone_app_candidate(self, text: str) -> Optional[str]:
        """Return a standalone app candidate only when text is not a sentence/question."""
        if not text or not text.strip():
            return None

        cleaned = self._clean_unicode_and_spaces(text)
        if "?" in cleaned:
            return None

        candidate = self._strip_outer_punctuation(cleaned).casefold()
        if not candidate or len(candidate) > 50:
            return None

        if "," in candidate or ";" in candidate:
            return None

        if not re.fullmatch(r"[\w .+-]{1,50}", candidate):
            return None

        words = candidate.split()
        if not 1 <= len(words) <= 4:
            return None

        if any(word in self._CONVERSATIONAL_STOPWORDS for word in words):
            return None

        key = self._canonical_key(candidate)
        if not key:
            return None

        if key in self._known_target_keys():
            return candidate

        return None
