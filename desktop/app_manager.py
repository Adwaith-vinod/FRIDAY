import os
from pathlib import Path
from time import perf_counter

from desktop.app_matcher import AppMatch, ApplicationMatcher
from desktop.discovery import Application, ApplicationDiscovery


class ApplicationManager:

    def __init__(
        self,
        discovery: ApplicationDiscovery,
        matcher: ApplicationMatcher,
        process_manager=None,
        window_manager=None,
    ):
        self.discovery = discovery
        self.matcher = matcher
        self.process_manager = process_manager
        self.window_manager = window_manager

    def _get_invalid_applications(self) -> list[Application]:
        getter = getattr(self.discovery, "get_invalid_applications", None)
        if callable(getter):
            invalid = getter()
            if isinstance(invalid, list):
                return invalid
        return []

    def _validate_before_launch(self, application: Application) -> tuple[str, str]:
        path = Path(application.launch_path)

        if path.suffix.lower() not in (".exe", ".lnk"):
            return "unsupported", "Unsupported application launch type."

        validator = getattr(self.discovery, "validate_application", None)
        if callable(validator):
            result = validator(application)
            if (
                isinstance(result, tuple)
                and len(result) == 2
                and isinstance(result[0], str)
            ):
                if result[0] == "valid" and not path.is_file():
                    return (
                        "broken_shortcut" if path.suffix.lower() == ".lnk" else "missing_executable",
                        "Application launch file is unavailable.",
                    )
                return result

        if not path.is_file():
            return (
                "broken_shortcut" if path.suffix.lower() == ".lnk" else "missing_executable",
                "Application launch file is unavailable.",
            )

        return "valid", ""

    def _match_with_bounded_refresh(
        self,
        query: str,
    ) -> tuple[AppMatch, bool, float, float]:
        t0 = perf_counter()
        applications = self.discovery.discover()
        invalid_apps = self._get_invalid_applications()
        discovery_s = perf_counter() - t0

        t1 = perf_counter()
        match = self._call_matcher(query, applications, invalid_apps)
        match_s = perf_counter() - t1
        refreshed = False

        if match.status in ("not_found", "broken_shortcut"):
            t2 = perf_counter()
            applications = self.discovery.discover(force_refresh=True)
            invalid_apps = self._get_invalid_applications()
            discovery_s += perf_counter() - t2

            t3 = perf_counter()
            match = self._call_matcher(query, applications, invalid_apps)
            match_s += perf_counter() - t3
            refreshed = True

        return match, refreshed, discovery_s, match_s

    def _call_matcher(
        self,
        query: str,
        applications: list[Application],
        invalid_apps: list[Application],
    ) -> AppMatch:
        if invalid_apps:
            try:
                return self.matcher.match(
                    query,
                    applications,
                    invalid_applications=invalid_apps,
                )
            except TypeError:
                pass
        return self.matcher.match(query, applications)

    def list_applications(
        self,
        refresh: bool = False,
    ) -> list[str]:
        applications = self.discovery.discover(force_refresh=refresh)
        names = {application.name for application in applications}
        return sorted(names, key=str.casefold)

    def _collect_candidate_identities(
        self,
        candidate_names: list[str],
    ) -> dict[str, str]:
        """Map candidate display names to normalized executable/launch identities."""
        if not candidate_names:
            return {}
        wanted = set(candidate_names)
        identities: dict[str, str] = {}
        for app in self.discovery.discover():
            if app.name in wanted:
                target = app.executable_path or app.launch_path
                if target:
                    identities[app.name] = os.path.normcase(target)
        return identities

    def find_application(
        self,
        app_name: str,
    ) -> dict:
        if not app_name.strip():
            return {
                "status": "invalid_request",
                "message": "Application name is required.",
            }

        match, _, _, _ = self._match_with_bounded_refresh(app_name)

        if match.status == "matched" and match.application is not None:
            target = (
                match.application.executable_path
                or match.application.launch_path
            )
            return {
                "status": "found",
                "name": match.application.name,
                "source": match.application.source,
                "executable_name": match.application.executable_name,
                "executable_path": os.path.normcase(target) if target else "",
                "candidate_identities": (
                    {match.application.name: os.path.normcase(target)}
                    if target
                    else {}
                ),
            }

        if match.status == "broken_shortcut" and match.application is not None:
            return {
                "status": "broken_shortcut",
                "name": match.application.name,
                "reason": match.application.validation_reason or "Broken application entry.",
            }

        if match.status in ("ambiguous", "suggestion"):
            return {
                "status": match.status,
                "alternatives": match.alternatives,
                "candidate_identities": self._collect_candidate_identities(
                    match.alternatives
                ),
            }

        return {
            "status": "not_found",
            "requested_name": app_name,
            "message": "Application was not found in the discovered catalogue.",
        }

    def open_application(
        self,
        app_name: str,
        new_window: bool = False,
    ) -> dict:
        total_start = perf_counter()

        if not app_name.strip():
            return {
                "status": "invalid_request",
                "message": "Application name is required.",
            }

        match, refreshed, discovery_s, match_s = self._match_with_bounded_refresh(app_name)

        if match.status in ("ambiguous", "suggestion"):
            return {
                "status": "clarification_required",
                "requested_name": app_name,
                "alternatives": match.alternatives,
                "candidate_identities": self._collect_candidate_identities(
                    match.alternatives
                ),
                "message": "Ask the user which application they want to open.",
            }

        if match.status == "broken_shortcut" and match.application is not None:
            return {
                "status": "broken_shortcut",
                "name": match.application.name,
                "requested_name": app_name,
                "message": match.application.validation_reason or "Application shortcut appears broken.",
            }

        if match.status != "matched" or match.application is None:
            return {
                "status": "not_found",
                "requested_name": app_name,
                "message": "Application was not found in the discovered catalogue.",
            }

        application = match.application
        if not new_window and self.window_manager is not None:
            existing_windows = self.window_manager.find_application_windows(
                application.name
            )
            if len(existing_windows) == 1:
                focus_result = self.window_manager.focus_window(
                    application.name,
                    hwnd=existing_windows[0].hwnd,
                )
                status = focus_result.get("status")
                if status == "focused":
                    return {
                        "status": (
                            "already_focused"
                            if focus_result.get("already_focused")
                            else "focused"
                        ),
                        "name": application.name,
                        "application": application.name,
                        "already_running": True,
                        "hwnd": focus_result.get("hwnd"),
                    }
                return focus_result

            if len(existing_windows) > 1:
                active_window = self.window_manager.get_active_window()
                if active_window is not None and any(
                    w.hwnd == active_window.hwnd and w.pid == active_window.pid
                    for w in existing_windows
                ):
                    return {
                        "status": "already_focused",
                        "name": application.name,
                        "application": application.name,
                        "already_running": True,
                        "hwnd": active_window.hwnd,
                    }

                snapshot_fn = getattr(
                    self.window_manager,
                    "_window_snapshot",
                    None,
                )
                windows_payload = [
                    snapshot_fn(w)
                    if callable(snapshot_fn)
                    else {
                        "hwnd": w.hwnd,
                        "pid": w.pid,
                        "title": w.title,
                        "process_name": w.process_name,
                        "application": application.name,
                    }
                    for w in existing_windows
                ]
                return {
                    "status": "clarification_required",
                    "clarification_kind": "window_selection",
                    "name": application.name,
                    "application": application.name,
                    "requested_name": app_name,
                    "window_count": len(existing_windows),
                    "windows": windows_payload,
                }

        t_val0 = perf_counter()
        val_status, val_reason = self._validate_before_launch(application)
        validate_s = perf_counter() - t_val0

        # If cached entry became invalid after discovery, refresh cache once and retry resolution.
        if val_status != "valid" and not refreshed:
            t_ref0 = perf_counter()
            applications = self.discovery.discover(force_refresh=True)
            invalid_apps = self._get_invalid_applications()
            discovery_s += perf_counter() - t_ref0

            t_rematch0 = perf_counter()
            retry_match = self._call_matcher(app_name, applications, invalid_apps)
            match_s += perf_counter() - t_rematch0

            if retry_match.status in ("ambiguous", "suggestion"):
                return {
                    "status": "clarification_required",
                    "requested_name": app_name,
                    "alternatives": retry_match.alternatives,
                    "candidate_identities": self._collect_candidate_identities(
                        retry_match.alternatives
                    ),
                    "message": "Ask the user which application they want to open.",
                }

            if retry_match.status == "broken_shortcut" and retry_match.application is not None:
                return {
                    "status": "broken_shortcut",
                    "name": retry_match.application.name,
                    "requested_name": app_name,
                    "message": retry_match.application.validation_reason or "Application shortcut appears broken.",
                }

            if retry_match.status != "matched" or retry_match.application is None:
                return {
                    "status": "not_found",
                    "requested_name": app_name,
                    "message": "Application was not found in the discovered catalogue.",
                }

            application = retry_match.application
            t_val1 = perf_counter()
            val_status, val_reason = self._validate_before_launch(application)
            validate_s += perf_counter() - t_val1

        if val_status != "valid":
            if val_status == "broken_shortcut":
                return {
                    "status": "broken_shortcut",
                    "name": application.name,
                    "message": val_reason or "Application shortcut appears broken.",
                }
            return {
                "status": "failed",
                "name": application.name,
                "reason": val_status,
                "message": val_reason or "Application launch file is unavailable.",
            }

        running_without_window = False
        if not new_window and self.window_manager is not None:
            if self.process_manager is not None:
                try:
                    running_procs = self.process_manager.find_processes(
                        application.name
                    )
                    running_without_window = bool(running_procs)
                except Exception:
                    running_without_window = False

        t_launch0 = perf_counter()
        try:
            os.startfile(str(Path(application.launch_path)))
        except OSError as error:
            winerror = getattr(error, "winerror", None)
            if winerror == 1223:
                return {
                    "status": "launch_cancelled",
                    "name": application.name,
                    "message": "Launch request was canceled by Windows.",
                }
            if winerror == 740:
                return {
                    "status": "elevation_required",
                    "name": application.name,
                    "message": "Windows requires administrator permission to open this application.",
                }
            if winerror == 5:
                return {
                    "status": "permission_denied",
                    "name": application.name,
                    "message": "Windows denied permission to open this application.",
                }
            if winerror in (2, 3):
                is_lnk = Path(application.launch_path).suffix.lower() == ".lnk"
                return {
                    "status": "broken_shortcut" if is_lnk else "failed",
                    "name": application.name,
                    "reason": "missing_executable",
                    "message": str(error),
                }
            return {
                "status": "failed",
                "name": application.name,
                "message": str(error),
            }

        startfile_s = perf_counter() - t_launch0
        total_s = perf_counter() - total_start
        internal_ms = (discovery_s + match_s + validate_s) * 1000.0
        startfile_ms = startfile_s * 1000.0

        print(
            f"[PERF] discovery={discovery_s*1000:.2f}ms | match={match_s*1000:.2f}ms | "
            f"validate={validate_s*1000:.2f}ms | internal={internal_ms:.2f}ms | "
            f"os_startfile={startfile_ms:.2f}ms | total={total_s*1000:.2f}ms"
        )

        return {
            "status": "launch_requested",
            "name": application.name,
            "new_window": new_window,
            "running_without_detected_window": running_without_window,
            "timings_ms": {
                "discovery": round(discovery_s * 1000.0, 2),
                "match": round(match_s * 1000.0, 2),
                "validate": round(validate_s * 1000.0, 2),
                "internal": round(internal_ms, 2),
                "os_startfile": round(startfile_ms, 2),
                "total": round(total_s * 1000.0, 2),
            },
            "message": "Windows accepted the application launch request.",
        }
