import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from desktop.discovery import Application


@dataclass
class AppMatch:

    status: str

    application: Application | None = None

    confidence: float = 0.0

    alternatives: list[str] = field(
        default_factory=list
    )

    issue: str | None = None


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
            raise ValueError("Invalid similarity threshold.")

        self.minimum_similarity = minimum_similarity

    def normalize(
        self,
        name: str,
    ) -> str:
        name = name.lower().strip()
        name = re.sub(r"\.exe$", "", name)
        name = re.sub(r"[^a-z0-9\s]", " ", name)
        name = " ".join(name.split())
        return self.ALIASES.get(name, name)

    @staticmethod
    def _normalize_raw(name: str) -> str:
        name = name.lower().strip()
        name = re.sub(r"\.exe$", "", name)
        name = re.sub(r"[^a-z0-9\s]", " ", name)
        return " ".join(name.split())

    def _source_priority(
        self,
        application: Application,
    ) -> int:
        priorities = {
            "start_menu": 3,
            "registry": 2,
            "system_path": 1,
        }
        return priorities.get(application.source, 0)

    def _candidate_keys(self, application: Application) -> set[str]:
        """Return normalized lookup keys for an application without stripping product suffixes."""
        keys: set[str] = set()

        for raw in (
            application.name,
            application.display_name,
            Path(application.executable_name).stem if application.executable_name else "",
        ):
            if not raw:
                continue
            norm = self.normalize(raw)
            if norm:
                keys.add(norm)
            raw_norm = self._normalize_raw(raw)
            if raw_norm:
                keys.add(raw_norm)

        return keys

    def _best_for_key(
        self,
        apps: list[Application],
    ) -> dict[str, Application]:
        candidates: dict[str, Application] = {}
        for app in apps:
            if not app.is_valid:
                continue
            for key in self._candidate_keys(app):
                existing = candidates.get(key)
                if (
                    existing is None
                    or self._source_priority(app)
                    > self._source_priority(existing)
                ):
                    candidates[key] = app
        return candidates

    def match(
        self,
        query: str,
        applications: list[Application],
        invalid_applications: list[Application] | None = None,
    ) -> AppMatch:
        normalized_query = self.normalize(query)
        raw_query = self._normalize_raw(query)

        if not normalized_query:
            return AppMatch(status="not_found")

        valid_apps = [app for app in applications if app.is_valid]
        broken_apps = [app for app in applications if not app.is_valid]
        if invalid_applications:
            broken_apps.extend(
                app for app in invalid_applications if not app.is_valid
            )

        candidates = self._best_for_key(valid_apps)

        # 1. Exact, alias, and validated-executable match among valid entries.
        for q_key in (normalized_query, raw_query):
            if q_key in candidates:
                return AppMatch(
                    status="matched",
                    application=candidates[q_key],
                    confidence=1.0,
                )

        # Check if the query exactly matched a broken/invalid entry.
        broken_exact: Application | None = None
        for app in broken_apps:
            if normalized_query in self._candidate_keys(app) or raw_query in self._candidate_keys(app):
                broken_exact = app
                break

        # 2. Fuzzy / identity matching across distinct valid applications.
        best_by_app: dict[str, tuple[float, Application]] = {}
        for key, app in candidates.items():
            similarity = SequenceMatcher(None, normalized_query, key).ratio()
            # Boost strong token-prefix matches (e.g. "Antigravity" -> "Antigravity IDE")
            # without auto-launching when suffix differs.
            if key.startswith(normalized_query + " "):
                similarity = max(similarity, 0.80)

            if similarity >= self.minimum_similarity:
                app_id = app.name.casefold()
                prev = best_by_app.get(app_id)
                if prev is None or similarity > prev[0]:
                    best_by_app[app_id] = (similarity, app)

        scored = sorted(
            best_by_app.values(),
            key=lambda item: (item[0], self._source_priority(item[1])),
            reverse=True,
        )

        if not scored:
            if broken_exact is not None:
                return AppMatch(
                    status="broken_shortcut",
                    application=broken_exact,
                    confidence=1.0,
                    issue=broken_exact.validation_status,
                )
            return AppMatch(status="not_found")

        best_score, best_app = scored[0]

        if len(scored) > 1:
            second_score = scored[1][0]
            if best_score - second_score < 0.10:
                return AppMatch(
                    status="ambiguous",
                    confidence=best_score,
                    alternatives=[app.name for _, app in scored[:3]],
                    issue=broken_exact.validation_status if broken_exact else None,
                )

        # Approximate or broken-fallback match requires user confirmation ("Did you mean ...?").
        return AppMatch(
            status="suggestion",
            application=best_app,
            confidence=best_score,
            alternatives=[best_app.name],
            issue=broken_exact.validation_status if broken_exact else None,
        )
