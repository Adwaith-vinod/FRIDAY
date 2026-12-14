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


class CommandPreprocessor:
    """Normalize speech transcripts cleanly without mutating conversational inputs."""

    _COMMAND_VERBS = ("open", "launch", "start")

    _POLITE_PREFIX_RE = re.compile(
        r"^(?:(?:can|could|would|will)\s+you\s+)?"
        r"(?:please[\s,;:]+)?",
        re.IGNORECASE,
    )

    _VERB_WITH_SEPARATORS_RE = re.compile(
        r"^(?P<verb>open|launch|start)"
        r"(?:[\s,;:\-]+(?P<rest>.+)|(?P<joined>[A-Za-z0-9].+))$",
        re.IGNORECASE,
    )

    _EXPLICIT_NEGATION_OR_QUESTION_RE = re.compile(
        r"^(?:don't|dont|do\s+not|never|not|why|how|what|when|where|who|"
        r"should|explain|if|suppose|imagine|i\s+opened|we\s+opened|they\s+opened|"
        r"you\s+opened)\b",
        re.IGNORECASE,
    )

    _UNSAFE_TARGET_CONNECTOR_RE = re.compile(
        r"\b(?:and|then|after|before|if|unless|without|while|but|or|"
        r"not|never|don't|dont|do\s+not|instead|because|when|"
        r"is|are|was|were|has|have|had|does|do|did|will|would|"
        r"should|can|could|may|might|must)\b",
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
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def _strip_outer_punctuation(self, text: str) -> str:
        # Remove trailing sentence punctuation and stray commas at edges.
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

        # Also handle joined multi-word camelCase like "OpenVisualStudioCode"
        spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", suffix).strip().casefold()
        spaced_key = self._canonical_key(spaced)
        if spaced_key in targets:
            return targets[spaced_key]

        return None

    def _detect_ambiguous_leading_phrase(self, normalized_text: str) -> Optional[PreprocessedCommand]:
        """Detect patterns like 'Edge, Open, Antigravity' without executing either."""
        # Look for a verb appearing after a leading comma/phrase, e.g. "edge, open, antigravity".
        match = re.match(
            r"^(?P<prefix>[^,;]+)[,;]+\s*(?P<verb>open|launch|start)[\s,;]+(?P<target>.+)$",
            normalized_text,
            re.IGNORECASE,
        )
        if not match:
            return None

        prefix = match.group("prefix").strip().casefold()
        # Ignore harmless polite/wake words as prefix.
        if prefix in {"friday", "hey friday", "please", "okay", "ok", "now", "well"}:
            return None

        # Only treat as ambiguous if prefix isn't a question/negation starter.
        if self._EXPLICIT_NEGATION_OR_QUESTION_RE.search(prefix):
            return None

        return PreprocessedCommand(
            original_text=normalized_text,
            normalized_candidate=normalized_text,
            intent="clarify_application",
            is_ambiguous=True,
            ambiguity_reason="Multiple possible application targets or leading context.",
        )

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

        # Reject obvious questions, negatives, conditionals, and past-tense statements early.
        if self._EXPLICIT_NEGATION_OR_QUESTION_RE.search(stripped):
            return PreprocessedCommand(
                original_text=original_text,
                normalized_candidate=stripped,
            )

        # Check ambiguous leading-target phrasing such as "Edge, Open, Antigravity".
        ambiguous = self._detect_ambiguous_leading_phrase(stripped)
        if ambiguous is not None:
            return PreprocessedCommand(
                original_text=original_text,
                normalized_candidate=stripped,
                intent=ambiguous.intent,
                is_ambiguous=True,
                ambiguity_reason=ambiguous.ambiguity_reason,
            )

        # Strip optional polite prefix ("can you please ", "could you ", "please, ").
        without_polite = stripped
        # Loop at most twice for "can you, please, open ...".
        for _ in range(2):
            m_polite = re.match(
                r"^(?:(?:can|could|would|will)\s+you[\s,;]*|please[\s,;]+)(?P<rest>.+)$",
                without_polite,
                re.IGNORECASE,
            )
            if not m_polite:
                break
            without_polite = m_polite.group("rest").strip(" ,;:")

        # Strip trailing polite/replacement suffix ("open chrome, please", "open chrome instead").
        without_polite = re.sub(
            r"[\s,;]+(?:please|instead)$",
            "",
            without_polite,
            flags=re.IGNORECASE,
        ).strip()

        # Check for exact-command compatibility (normalized without inner commas at start/end).
        exact_candidate = re.sub(r"\s+", " ", without_polite).strip(" .,?!")

        # Attempt application-launch verb matching on the original-case tail (for camelCase)
        # after stripping the polite prefix in case-insensitive manner.
        prefix_len = len(stripped) - len(without_polite)
        original_tail = self._strip_outer_punctuation(cleaned)
        if prefix_len > 0:
            # Strip matching polite prefix cleanly from cleaned preserving case for camelCase check.
            tail_candidate = re.sub(
                r"^(?:(?:can|could|would|will)\s+you[\s,;]*|please[\s,;]+)+",
                "",
                original_tail,
                flags=re.IGNORECASE,
            )
            tail_candidate = re.sub(
                r"[\s,;]+(?:please|instead)$",
                "",
                tail_candidate,
                flags=re.IGNORECASE,
            ).strip(" ,;:")
        else:
            tail_candidate = re.sub(
                r"[\s,;]+(?:please|instead)$",
                "",
                original_tail,
                flags=re.IGNORECASE,
            ).strip(" ,;:")

        verb_match = self._VERB_WITH_SEPARATORS_RE.fullmatch(tail_candidate)
        if not verb_match:
            return PreprocessedCommand(
                original_text=original_text,
                normalized_candidate=exact_candidate,
            )

        verb = verb_match.group("verb").casefold()
        raw_rest = verb_match.group("rest")
        raw_joined = verb_match.group("joined")

        if raw_joined is not None:
            resolved = self._resolve_joined_target(raw_joined)
            if resolved is None:
                # Do not blindly split ordinary words like "openness" or unknown tokens.
                return PreprocessedCommand(
                    original_text=original_text,
                    normalized_candidate=exact_candidate,
                )
            app_name = resolved
        else:
            app_name = self._strip_outer_punctuation(raw_rest).casefold()
            # Collapse internal commas/spaces only if it doesn't hide multiple targets.
            # Example: "open, antigravity" -> raw_rest is "antigravity" (comma was before app).
            # If raw_rest itself contains a comma (e.g. "open chrome, notepad"), reject as ambiguous!
            if "," in app_name or ";" in app_name:
                return PreprocessedCommand(
                    original_text=original_text,
                    normalized_candidate=f"{verb} {app_name}",
                    intent="clarify_application",
                    is_ambiguous=True,
                    ambiguity_reason="Multiple comma-separated targets in command.",
                )
            app_name = re.sub(r"\s+", " ", app_name).strip()

        if (
            not app_name
            or app_name in self._NON_APP_PHRASES
            or app_name.startswith("source ")
        ):
            return PreprocessedCommand(
                original_text=original_text,
                normalized_candidate=exact_candidate,
            )

        if self._UNSAFE_TARGET_CONNECTOR_RE.search(app_name):
            return PreprocessedCommand(
                original_text=original_text,
                normalized_candidate=exact_candidate,
            )

        # Reject arbitrary file paths or executable command lines.
        if not re.fullmatch(r"[\w .+-]{1,80}", app_name):
            return PreprocessedCommand(
                original_text=original_text,
                normalized_candidate=exact_candidate,
            )

        # Normalize "open,   File   Explorer" -> "open file explorer".
        normalized_cmd = f"{verb} {app_name}"
        return PreprocessedCommand(
            original_text=original_text,
            normalized_candidate=normalized_cmd,
            intent="open_application",
            app_name=app_name,
            arguments={"app_name": app_name},
        )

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
