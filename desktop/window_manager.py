import os
from collections import deque
from dataclasses import dataclass
from time import monotonic, sleep
from typing import Optional

import psutil
import win32con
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
    process_create_time: float = 0.0
    executable_path: str = ""
    thread_id: int = 0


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

        self._own_pid = os.getpid()
        self._last_foreground_window: Optional[WindowInfo] = None
        self._previous_window: Optional[WindowInfo] = None
        self._foreground_history: deque[tuple[WindowInfo, float]] = deque(maxlen=6)
        self.history_ttl_seconds: float = 180.0

    def reset_window_history(self) -> None:
        """Clear session-scoped foreground window history on standby or session reset."""
        self._last_foreground_window = None
        self._previous_window = None
        self._foreground_history.clear()

    def _record_verified_foreground(self, window: WindowInfo) -> None:
        if not self._is_navigable_window(window):
            return
        now = monotonic()
        if (
            self._last_foreground_window is not None
            and (
                self._last_foreground_window.hwnd != window.hwnd
                or self._last_foreground_window.pid != window.pid
            )
            and self._validate_window(self._last_foreground_window)
        ):
            self._previous_window = self._last_foreground_window
            self._foreground_history.append((self._last_foreground_window, now))
        self._last_foreground_window = window

    # ==================================================
    # APPLICATION NAME RESOLUTION
    # ==================================================

    def resolve_display_name(
        self,
        process_name: str,
    ) -> str:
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

                exe = (
                    getattr(app, "executable_name", "") or ""
                ).casefold()

                if exe and exe == lowered:
                    return app.name

        return process_name.removesuffix(".exe")

    # ==================================================
    # WINDOW DISCOVERY
    # ==================================================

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

            thread_id, pid = win32process.GetWindowThreadProcessId(hwnd)

            process = psutil.Process(pid)
            process_name = process.name()

            raw_create_time = 0.0
            try:
                ct = process.create_time()
                if isinstance(ct, (int, float)):
                    raw_create_time = float(ct)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass

            raw_exe = ""
            try:
                exe = process.exe()
                if isinstance(exe, str):
                    raw_exe = exe
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass

            is_minimized = bool(win32gui.IsIconic(hwnd))
            placement = win32gui.GetWindowPlacement(hwnd)
            is_maximized = placement[1] == win32con.SW_SHOWMAXIMIZED

            return WindowInfo(
                hwnd=hwnd,
                pid=pid,
                title=title,
                process_name=process_name,
                is_minimized=is_minimized,
                is_maximized=is_maximized,
                process_create_time=raw_create_time,
                executable_path=raw_exe,
                thread_id=thread_id if isinstance(thread_id, int) else 0,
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

    def _is_navigable_window(self, window: Optional[WindowInfo]) -> bool:
        if window is None:
            return False
        if window.pid == self._own_pid:
            return False
        if window.process_name.casefold() in self.IGNORED_PROCESSES:
            return False
        return True

    def capture_foreground_context(self) -> Optional[WindowInfo]:
        """Track user foreground window transitions while ignoring FRIDAY's console."""
        try:
            active = self.get_active_window()
        except Exception:
            return self._last_foreground_window

        if not self._is_navigable_window(active):
            return self._last_foreground_window

        self._record_verified_foreground(active)
        return active

    def get_foreground_application_name(self) -> Optional[str]:
        """Return display name of the current non-FRIDAY foreground application if available."""
        active = self.get_active_window()
        if self._is_navigable_window(active):
            return self.resolve_display_name(active.process_name)
        if self._last_foreground_window is not None and self._validate_window(
            self._last_foreground_window
        ):
            return self.resolve_display_name(self._last_foreground_window.process_name)
        return None

    def find_application_windows(
        self,
        app_name: str,
    ) -> list[WindowInfo]:
        resolver = getattr(
            self.process_manager,
            "resolve_target_names",
            None,
        )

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

    # ==================================================
    # WINDOW STATUS
    # ==================================================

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

    def list_open_applications(
        self,
    ) -> list[dict]:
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

    # ==================================================
    # WINDOW SELECTION & SNAPSHOTS
    # ==================================================

    def _window_snapshot(self, window: WindowInfo) -> dict:
        return {
            "hwnd": window.hwnd,
            "pid": window.pid,
            "title": window.title,
            "process_name": window.process_name,
            "process_create_time": window.process_create_time,
            "executable_path": window.executable_path,
            "thread_id": window.thread_id,
            "application": self.resolve_display_name(window.process_name),
        }

    def _select_window(
        self,
        app_name: str,
        hwnd: Optional[int] = None,
    ) -> tuple[WindowInfo | None, dict | None]:
        if not app_name.strip():
            return None, {
                "status": "invalid_request",
                "message": "Application name is required.",
            }

        windows = [
            window
            for window in self.find_application_windows(app_name)
            if window.process_name.casefold() not in self.IGNORED_PROCESSES
        ]

        if not windows:
            return None, {
                "status": "window_not_found",
                "application": app_name,
            }

        if hwnd is not None:
            for window in windows:
                if window.hwnd == hwnd:
                    return window, None
            return None, {
                "status": "window_unavailable",
                "application": app_name,
            }

        if len(windows) == 1:
            return windows[0], None

        active_window = self.get_active_window()
        if active_window is not None:
            for window in windows:
                if (
                    window.hwnd == active_window.hwnd
                    and window.pid == active_window.pid
                ):
                    return window, None

        return None, {
            "status": "clarification_required",
            "application": self.resolve_display_name(windows[0].process_name),
            "requested_name": app_name,
            "window_count": len(windows),
            "windows": [
                self._window_snapshot(window)
                for window in windows
            ],
        }

    # ==================================================
    # WINDOW VALIDATION
    # ==================================================

    def _validate_window(
        self,
        window: WindowInfo,
    ) -> bool:
        try:
            if not win32gui.IsWindow(window.hwnd):
                return False

            current_window = self._get_window_info(window.hwnd)
            if current_window is None:
                return False

            if (
                current_window.pid != window.pid
                or current_window.process_name.casefold()
                != window.process_name.casefold()
            ):
                return False

            if (
                window.process_create_time > 0
                and current_window.process_create_time > 0
                and abs(current_window.process_create_time - window.process_create_time) > 1e-3
            ):
                return False

            if (
                window.thread_id > 0
                and current_window.thread_id > 0
                and current_window.thread_id != window.thread_id
            ):
                return False

            if (
                window.executable_path
                and current_window.executable_path
                and os.path.normcase(current_window.executable_path)
                != os.path.normcase(window.executable_path)
            ):
                return False

            return True

        except win32gui.error:
            return False

    # ==================================================
    # SHARED WINDOW STATE CONTROLLER
    # ==================================================

    def _change_window_state(
        self,
        app_name: str,
        action: str,
        hwnd: Optional[int] = None,
        normal_size: bool = False,
    ) -> dict:
        commands = {
            "minimize": win32con.SW_MINIMIZE,
            "maximize": win32con.SW_MAXIMIZE,
            "restore": win32con.SW_SHOWNORMAL if normal_size else win32con.SW_RESTORE,
        }

        if action not in commands:
            return {
                "status": "invalid_request",
                "message": "Unsupported window action.",
            }

        window, error = self._select_window(app_name, hwnd=hwnd)
        if error is not None:
            return error

        if window is None or not self._validate_window(window):
            return {
                "status": "window_unavailable",
                "application": app_name,
            }

        display_name = self.resolve_display_name(window.process_name)
        was_minimized = bool(window.is_minimized)

        try:
            if not self._validate_window(window):
                return {
                    "status": "window_unavailable",
                    "application": display_name,
                }

            win32gui.ShowWindow(
                window.hwnd,
                commands[action],
            )

            if not self._validate_window(window):
                return {
                    "status": "window_unavailable",
                    "application": display_name,
                }

            minimized = bool(win32gui.IsIconic(window.hwnd))
            placement = win32gui.GetWindowPlacement(window.hwnd)
            maximized = placement[1] == win32con.SW_SHOWMAXIMIZED

            if action == "restore" and not normal_size and was_minimized:
                # Restoring a minimized window restores its prior state (even if previously maximized).
                confirmed = not minimized
            else:
                expected_states = {
                    "minimize": minimized,
                    "maximize": maximized and not minimized,
                    "restore": not minimized and not maximized,
                }
                confirmed = expected_states[action]

            success_statuses = {
                "minimize": "minimized",
                "maximize": "maximized",
                "restore": "restored",
            }

            return {
                "status": (
                    success_statuses[action]
                    if confirmed
                    else "state_change_unconfirmed"
                ),
                "application": display_name,
                "action": action,
                "hwnd": window.hwnd,
                "minimized": minimized,
                "maximized": maximized,
            }

        except win32gui.error:
            return {
                "status": "window_action_failed",
                "application": display_name,
                "action": action,
            }

    # ==================================================
    # MINIMIZE / MAXIMIZE / RESTORE
    # ==================================================

    def minimize_window(
        self,
        app_name: str,
        hwnd: Optional[int] = None,
    ) -> dict:
        return self._change_window_state(
            app_name,
            "minimize",
            hwnd=hwnd,
        )

    def maximize_window(
        self,
        app_name: str,
        hwnd: Optional[int] = None,
    ) -> dict:
        return self._change_window_state(
            app_name,
            "maximize",
            hwnd=hwnd,
        )

    def restore_window(
        self,
        app_name: str,
        hwnd: Optional[int] = None,
        normal_size: bool = False,
    ) -> dict:
        return self._change_window_state(
            app_name,
            "restore",
            hwnd=hwnd,
            normal_size=normal_size,
        )

    # ==================================================
    # FOCUS WINDOW
    # ==================================================

    def _activate_validated_window(self, window: WindowInfo) -> dict:
        display_name = self.resolve_display_name(window.process_name)

        try:
            if not self._validate_window(window):
                return {
                    "status": "window_unavailable",
                    "application": display_name,
                }

            if win32gui.IsIconic(window.hwnd):
                win32gui.ShowWindow(window.hwnd, win32con.SW_RESTORE)

            if not self._validate_window(window):
                return {
                    "status": "window_unavailable",
                    "application": display_name,
                }

            current_fg = self.get_active_window()
            if current_fg is not None and current_fg.hwnd == window.hwnd:
                return {
                    "status": "focused",
                    "application": display_name,
                    "hwnd": window.hwnd,
                    "already_focused": True,
                }

            if self._is_navigable_window(current_fg):
                self._previous_window = current_fg
                self._foreground_history.append((current_fg, monotonic()))

            try:
                win32gui.SetForegroundWindow(window.hwnd)
            except win32gui.error:
                pass

            focused = (
                self._validate_window(window)
                and win32gui.GetForegroundWindow() == window.hwnd
            )

            if focused:
                self._last_foreground_window = window

            return {
                "status": "focused" if focused else "focus_unconfirmed",
                "application": display_name,
                "hwnd": window.hwnd,
            }

        except win32gui.error:
            return {
                "status": "window_action_failed",
                "application": display_name,
                "action": "focus",
            }

    def focus_window(
        self,
        app_name: str,
        hwnd: Optional[int] = None,
    ) -> dict:
        window, error = self._select_window(app_name, hwnd=hwnd)
        if error is not None:
            return error

        if window is None or not self._validate_window(window):
            return {
                "status": "window_unavailable",
                "application": app_name,
            }

        return self._activate_validated_window(window)

    # ==================================================
    # GRACEFUL CLOSE PREPARATION & EXECUTION
    # ==================================================

    def prepare_close_window(
        self,
        app_name: str,
        hwnd: Optional[int] = None,
    ) -> dict:
        """Inspect and snapshot candidate window(s) for closure without closing anything."""
        if not app_name.strip():
            return {
                "status": "invalid_request",
                "message": "Application name is required.",
            }

        windows = [
            window
            for window in self.find_application_windows(app_name)
            if window.process_name.casefold() not in self.IGNORED_PROCESSES
        ]

        if not windows:
            return {
                "status": "window_not_found",
                "application": app_name,
            }

        selected: Optional[WindowInfo] = None
        if hwnd is not None:
            for window in windows:
                if window.hwnd == hwnd:
                    selected = window
                    break
            if selected is None:
                return {
                    "status": "window_unavailable",
                    "application": app_name,
                }
        elif len(windows) == 1:
            selected = windows[0]
        else:
            display_name = self.resolve_display_name(windows[0].process_name)
            return {
                "status": "clarification_required",
                "application": display_name,
                "requested_name": app_name,
                "window_count": len(windows),
                "windows": [
                    self._window_snapshot(window)
                    for window in windows
                ],
            }

        if not self._validate_window(selected):
            return {
                "status": "window_unavailable",
                "application": app_name,
            }

        snapshot = self._window_snapshot(selected)
        return {
            "status": "confirmation_required",
            "application": snapshot["application"],
            "window": snapshot,
        }

    def close_window(
        self,
        app_name: str,
        hwnd: int,
        expected_pid: int,
        expected_create_time: float = 0.0,
        expected_thread_id: int = 0,
        expected_process_name: str = "",
        expected_executable_path: str = "",
    ) -> dict:
        """Send a normal WM_CLOSE message after revalidating the bound window identity."""
        target = WindowInfo(
            hwnd=hwnd,
            pid=expected_pid,
            title="",
            process_name=expected_process_name or self.process_manager.normalize_name(app_name),
            is_minimized=False,
            is_maximized=False,
            process_create_time=expected_create_time,
            executable_path=expected_executable_path,
            thread_id=expected_thread_id,
        )

        display_name = self.resolve_display_name(target.process_name)

        if not self._validate_window(target):
            return {
                "status": "window_unavailable",
                "application": display_name,
            }

        try:
            win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
        except win32gui.error:
            return {
                "status": "close_failed",
                "application": display_name,
            }

        # Short bounded observation (<= 4 checks / ~120 ms) without busy-spinning if sleep returns early.
        deadline = monotonic() + 0.12
        closed = False
        for attempt in range(4):
            if not self._validate_window(target):
                closed = True
                break
            if monotonic() >= deadline or attempt == 3:
                break
            sleep(0.03)

        return {
            "status": "close_verified" if closed else "close_requested",
            "application": display_name,
            "hwnd": hwnd,
        }

    # ==================================================
    # DESKTOP NAVIGATION
    # ==================================================

    def show_desktop(self) -> dict:
        """Minimize all windows cleanly via Shell.Application COM interface."""
        import pythoncom
        import win32com.client

        self.capture_foreground_context()
        previous_window = self._last_foreground_window

        owns_com = False
        shell_app = None
        try:
            hr = pythoncom.CoInitialize()
            owns_com = hr in (0, 1)
            shell_app = win32com.client.Dispatch("Shell.Application")
            shell_app.MinimizeAll()
        except Exception:
            return {
                "status": "desktop_action_failed",
            }
        finally:
            shell_app = None
            if owns_com:
                pythoncom.CoUninitialize()

        if previous_window is not None and self._validate_window(previous_window):
            try:
                if not win32gui.IsIconic(previous_window.hwnd):
                    return {
                        "status": "desktop_action_unconfirmed",
                    }
            except win32gui.error:
                pass

        return {
            "status": "desktop_shown",
        }

    def switch_previous_window(self) -> dict:
        """Switch back to the most recent valid, non-expired non-FRIDAY application window."""
        now = monotonic()
        try:
            current_fg = self.get_active_window()
        except Exception:
            current_fg = None

        candidates: list[WindowInfo] = []
        if self._previous_window is not None:
            candidates.append(self._previous_window)
        for win, ts in reversed(self._foreground_history):
            if (now - ts) <= self.history_ttl_seconds:
                if not any(c.hwnd == win.hwnd and c.pid == win.pid for c in candidates):
                    candidates.append(win)

        for target in candidates:
            if current_fg is not None and target.hwnd == current_fg.hwnd and target.pid == current_fg.pid:
                continue
            if not self._validate_window(target):
                if self._previous_window is not None and target.hwnd == self._previous_window.hwnd:
                    self._previous_window = None
                continue
            return self._activate_validated_window(target)

        self._previous_window = None
        return {
            "status": "previous_window_unavailable",
        }
