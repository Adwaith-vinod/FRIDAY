import re

from dataclasses import dataclass, field
from difflib import SequenceMatcher

from desktop.discovery import Application


@dataclass
class AppMatch:

    status: str

    application: Application | None = None

    confidence: float = 0.0

    alternatives: list[str] = field(
        default_factory=list
    )


class ApplicationMatcher:

    ALIASES = {
        "chrome": "google chrome",
        "google chrome": "google chrome",
        "vs code": "visual studio code",
        "vscode": "visual studio code",
        "code": "visual studio code",
        "edge": "microsoft edge",
        "msedge": "microsoft edge",
        "brave": "brave browser",
        "explorer": "file explorer",
        "file manager": "file explorer",
        "taskmgr": "task manager",
        "calc": "calculator",
        "mspaint": "paint",
    }

    def __init__(
        self,
        minimum_similarity: float = 0.70,
    ):

        if not 0 < minimum_similarity <= 1:

            raise ValueError(
                "Invalid similarity threshold."
            )

        self.minimum_similarity = (
            minimum_similarity
        )

    def normalize(
        self,
        name: str,
    ) -> str:

        name = name.lower().strip()

        name = re.sub(
            r"\.exe$",
            "",
            name,
        )

        name = re.sub(
            r"[^a-z0-9\s]",
            " ",
            name,
        )

        name = " ".join(
            name.split()
        )

        return self.ALIASES.get(
            name,
            name,
        )

    def _source_priority(
        self,
        application: Application,
    ) -> int:

        priorities = {
            "start_menu": 3,
            "registry": 2,
            "system_path": 1,
        }

        return priorities.get(
            application.source,
            0,
        )

    def match(
        self,
        query: str,
        applications: list[Application],
    ) -> AppMatch:

        normalized_query = self.normalize(query)

        if not normalized_query:

            return AppMatch(
                status="not_found"
            )

        candidates = {}

        for application in applications:

            normalized_name = self.normalize(
                application.name
            )

            if not normalized_name:

                continue

            existing = candidates.get(
                normalized_name
            )

            if (
                existing is None
                or self._source_priority(application)
                > self._source_priority(existing)
            ):

                candidates[normalized_name] = (
                    application
                )

        # Exact and alias matching

        if normalized_query in candidates:

            return AppMatch(
                status="matched",
                application=candidates[
                    normalized_query
                ],
                confidence=1.0,
            )

        # Fuzzy matching

        scored = []

        for name, application in candidates.items():

            similarity = SequenceMatcher(
                None,
                normalized_query,
                name,
            ).ratio()

            if similarity >= self.minimum_similarity:

                scored.append(
                    (similarity, application)
                )

        scored.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        if not scored:

            return AppMatch(
                status="not_found"
            )

        best_score, best_app = scored[0]

        # If two applications are similarly ranked,
        # ask the user instead of guessing.

        if len(scored) > 1:

            second_score = scored[1][0]

            if best_score - second_score < 0.10:

                return AppMatch(
                    status="ambiguous",
                    confidence=best_score,
                    alternatives=[
                        app.name
                        for _, app in scored[:3]
                    ],
                )

        # Approximate matches require clarification.

        return AppMatch(
            status="suggestion",
            application=best_app,
            confidence=best_score,
            alternatives=[best_app.name],
        )