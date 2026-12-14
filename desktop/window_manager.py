from dataclasses import dataclass

import psutil
import win32gui
import win32process

from desktop.process_manager import ProcessManager


@dataclass(frozen=True)
class WindowInfo:

    hwnd: int
    pid: int
    title: str
    process_name: str
    is_minimized: bool
    is_maximized: bool


class WindowManager:
    IGNORED_PROCESSES = frozenset({
        "applicationframehost.exe",
        "textinputhost.exe",
        "nvidia share.exe",
        "searchhost.exe",
        "startmenuexperiencehost.exe",
        "shellexperiencehost.exe",
    })

    DISPLAY_NAMES = {
        "chrome.exe": "Google Chrome",
        "brave.exe": "Brave",
        "code.exe": "Visual Studio Code",
        "notepad.exe": "Notepad",
        "msedge.exe": "Microsoft Edge",
        "systemsettings.exe": "Windows Settings",
        "explorer.exe": "File Explorer",
        "spotify.exe": "Spotify",
        "discord.exe": "Discord",
        "calculatorapp.exe": "Calculator",
        "taskmgr.exe": "Task Manager",
        "antigravity.exe": "Antigravity",
        "whatsapp.exe": "WhatsApp",
    }

    def __init__(
        self,
        process_manager: ProcessManager,
        discovery=None,
    ):
        self.process_manager = process_manager
        self.discovery = (
            discovery
            if discovery is not None
            else getattr(process_manager, "discovery", None)
        )

    def resolve_display_name(self, process_name: str) -> str:
        lowered = process_name.casefold()
        if lowered in self.DISPLAY_NAMES:
            return self.DISPLAY_NAMES[lowered]

        if self.discovery is not None:
            try:
                apps = self.discovery.discover()
            except Exception:
                apps = []

            for app in apps:
                if not getattr(app, "is_valid", True):
                    continue
                exe = (getattr(app, "executable_name", "") or "").casefold()
                if exe and exe == lowered:
                    return app.name

        return process_name.removesuffix(".exe")

    def _get_window_info(
        self,
        hwnd: int,
    ) -> WindowInfo | None:
        try:
            if not win32gui.IsWindowVisible(hwnd):
                return None

            title = win32gui.GetWindowText(hwnd).strip()
            if not title:
                return None

            if title.casefold() == "program manager":
                return None

            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            process = psutil.Process(pid)
            process_name = process.name()

            is_minimized = bool(win32gui.IsIconic(hwnd))
            placement = win32gui.GetWindowPlacement(hwnd)
            is_maximized = placement[1] == 3

            return WindowInfo(
                hwnd=hwnd,
                pid=pid,
                title=title,
                process_name=process_name,
                is_minimized=is_minimized,
                is_maximized=is_maximized,
            )
        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied,
            psutil.ZombieProcess,
            win32gui.error,
        ):
            return None

    def list_windows(
        self,
    ) -> list[WindowInfo]:
        windows = []

        def callback(hwnd, extra):
            window = self._get_window_info(hwnd)
            if window is not None:
                windows.append(window)
            return True

        win32gui.EnumWindows(callback, None)
        return windows

    def get_active_window(
        self,
    ) -> WindowInfo | None:
        hwnd = win32gui.GetForegroundWindow()
        if not hwnd:
            return None
        return self._get_window_info(hwnd)

    def find_application_windows(
        self,
        app_name: str,
    ) -> list[WindowInfo]:
        resolver = getattr(self.process_manager, "resolve_target_names", None)
        if callable(resolver):
            target_names = resolver(app_name)
        else:
            target = self.process_manager.normalize_name(app_name)
            target_names = {target} if target else set()

        if not target_names:
            return []

        return [
            window
            for window in self.list_windows()
            if window.process_name.casefold() in target_names
        ]

    def get_application_window_status(
        self,
        app_name: str,
    ) -> dict:
        if not app_name.strip():
            return {
                "status": "invalid_request",
                "message": "Application name is required.",
            }

        windows = self.find_application_windows(app_name)

        if windows:
            return {
                "status": "window_detected",
                "application": app_name,
                "window_count": len(windows),
                "windows": [
                    {
                        "title": window.title,
                        "minimized": window.is_minimized,
                        "maximized": window.is_maximized,
                    }
                    for window in windows
                ],
            }

        processes = self.process_manager.find_processes(app_name)

        if processes:
            return {
                "status": "running_without_detected_window",
                "application": app_name,
                "process_count": len(processes),
                "window_count": 0,
            }

        return {
            "status": "not_detected",
            "application": app_name,
            "process_count": 0,
            "window_count": 0,
        }

    def list_open_applications(self) -> list[dict]:
        applications = {}

        for window in self.list_windows():
            name = window.process_name.casefold()

            if name in self.IGNORED_PROCESSES:
                continue

            display_name = self.resolve_display_name(window.process_name)

            if name not in applications:
                applications[name] = {
                    "application": display_name,
                    "process_name": window.process_name,
                    "window_count": 0,
                    "window_titles": [],
                }

            applications[name]["window_count"] += 1
            applications[name]["window_titles"].append(window.title)

        return sorted(
            applications.values(),
            key=lambda app: app["application"].casefold(),
        )
