import re
from dataclasses import dataclass
from typing import Optional

from intelligence.file_commands import FileCommandParser


@dataclass(frozen=True)
class DomainClassification:
    """Deterministic high-level command-domain classification before tool selection."""

    domain: str  # "browser" | "coding" | "conversation" | "other"
    target: Optional[str] = None
    message: Optional[str] = None


class CommandDomainClassifier:
    """
    Separate browser/web, unsupported code-editing, and filesystem domains cleanly
    before any tool routing or LLM fallback can misinterpret targets like Chrome.
    """

    BROWSER_PLATFORM_PATTERN = (
        r"chrome|google\s+chrome|edge|microsoft\s+edge|brave(?:\s+browser)?|"
        r"firefox|mozilla\s+firefox|safari|opera|youtube|google|bing|"
        r"duckduckgo|wikipedia|reddit|github|(?:the\s+)?web|(?:the\s+)?internet|"
        r"online|(?:a\s+|my\s+)?browser"
    )

    _BROWSER_SEARCH_RE = re.compile(
        rf"^(?:search(?:\s+for)?|look\s+up|find)\s+(?P<query>.+?)\s+(?:in|on|using|via)\s+"
        rf"(?P<platform>{BROWSER_PLATFORM_PATTERN})(?!\s+(?:folder|directory)\b)$",
        re.IGNORECASE,
    )

    _BROWSER_DIRECT_RE = re.compile(
        r"^(?:(?:google|youtube|bing)\s+.+|"
        r"search\s+(?:the\s+)?(?:web|internet|online)\s+for\s+.+|"
        r"search\s+(?:chrome|google|youtube|edge|brave|firefox)\s+for\s+.+|"
        r"open\s+(?:a\s+)?new\s+(?:browser\s+)?tab|"
        r"open\s+(?:https?://\S+|www\.\S+)|"
        r"browse\s+(?:to\s+)?\S+)$",
        re.IGNORECASE,
    )

    _QUESTION_ABOUT_RE = re.compile(
        r"^(?:explain|what\s+is|what\s+are|define|describe|why\s+does|how\s+does)\b",
        re.IGNORECASE,
    )

    _CODING_WRITE_IN_FILE_RE = re.compile(
        r"^(?:write|generate|put|insert|append|add|implement|code|program)\s+(?P<what>.+?)\s+"
        r"(?:in|into|inside|to)\s+(?:the\s+file\s+|my\s+|the\s+)?"
        r"(?P<target>[^\s/\\]+?\.(?:py|js|ts|tsx|jsx|html|css|json|md|txt|yaml|yml|csv|log|java|cpp|c|cs|go|rs)|"
        r"(?:this|that|the\s+selected|the)\s+file)$",
        re.IGNORECASE,
    )

    _CODING_EDIT_FILE_RE = re.compile(
        r"^(?:edit|modify|update|change|rewrite|refactor|fix)\s+(?:(?:the\s+)?(?:code|content|contents)\s+(?:in|of)\s+)?"
        r"(?P<target>[^\s/\\]+?\.(?:py|js|ts|tsx|jsx|html|css|json|md|txt|yaml|yml|csv|log|java|cpp|c|cs|go|rs)|"
        r"(?:this|that|the\s+selected|the)\s+file)(?:\s+(?:to|with)\s+.+)?$",
        re.IGNORECASE,
    )

    @classmethod
    def classify(cls, original_text: str) -> DomainClassification:
        cleaned = FileCommandParser._strip_wrappers(original_text or "")
        if not cleaned:
            return DomainClassification(domain="other")

        if cls._QUESTION_ABOUT_RE.match(cleaned):
            return DomainClassification(domain="conversation")

        m_browser = cls._BROWSER_SEARCH_RE.fullmatch(cleaned)
        if m_browser:
            platform = m_browser.group("platform").strip()
            plat_display = cls._format_platform(platform)
            return DomainClassification(
                domain="browser",
                target=plat_display,
                message=(
                    f"Browser automation and web search aren't available yet, "
                    f"so I can't search {plat_display} right now."
                ),
            )

        if cls._BROWSER_DIRECT_RE.fullmatch(cleaned):
            return DomainClassification(
                domain="browser",
                target="browser",
                message="Browser automation and web search aren't available yet.",
            )

        m_write_code = cls._CODING_WRITE_IN_FILE_RE.fullmatch(cleaned)
        if m_write_code:
            target = m_write_code.group("target").strip(" \"'")
            return DomainClassification(
                domain="coding",
                target=target,
                message=(
                    f"I can create empty files like {target}, "
                    "but writing code or editing file contents isn't supported yet."
                )
                if "." in target
                else "I can create empty files, but writing code or editing file contents isn't supported yet.",
            )

        m_edit_code = cls._CODING_EDIT_FILE_RE.fullmatch(cleaned)
        if m_edit_code:
            target = m_edit_code.group("target").strip(" \"'")
            return DomainClassification(
                domain="coding",
                target=target,
                message=(
                    f"I can create empty files like {target}, "
                    "but editing file contents isn't supported yet."
                )
                if "." in target
                else "I can create empty files, but editing file contents isn't supported yet.",
            )

        return DomainClassification(domain="other")

    @staticmethod
    def _format_platform(platform: str) -> str:
        cf = re.sub(r"\s+", " ", platform.casefold()).strip()
        names = {
            "chrome": "Chrome",
            "google chrome": "Google Chrome",
            "edge": "Microsoft Edge",
            "microsoft edge": "Microsoft Edge",
            "brave": "Brave",
            "brave browser": "Brave",
            "firefox": "Firefox",
            "mozilla firefox": "Firefox",
            "safari": "Safari",
            "opera": "Opera",
            "youtube": "YouTube",
            "google": "Google",
            "bing": "Bing",
            "duckduckgo": "DuckDuckGo",
            "wikipedia": "Wikipedia",
            "reddit": "Reddit",
            "github": "GitHub",
        }
        return names.get(cf, platform)
