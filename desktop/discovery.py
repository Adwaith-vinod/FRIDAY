import os
import shutil
import winreg

from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from threading import RLock


@dataclass(frozen=True)
class Application:

    name: str

    launch_path: str

    source: str


class ApplicationDiscovery:

    BLOCKED_NAMES = (
        "uninstall",
        "uninstaller",
        "unins000",
        "setup",
        "installer",
        "update",
        "updater",
        "repair",
        "remove",
    )

    APP_PATHS_KEY = (
        r"SOFTWARE\Microsoft\Windows"
        r"\CurrentVersion\App Paths"
    )

    def __init__(
        self,
        cache_seconds: int = 300,
    ):

        if cache_seconds <= 0:

            raise ValueError(
                "Cache duration must be positive."
            )

        self.cache_seconds = cache_seconds

        self._applications: list[Application] = []

        self._last_scan: float | None = None

        self._lock = RLock()

    def _is_allowed_name(
        self,
        name: str,
    ) -> bool:

        words = (
            name.lower()
            .replace("-", " ")
            .replace("_", " ")
            .replace(".", " ")
            .split()
        )

        return not any(
            word in self.BLOCKED_NAMES
            for word in words
        )

    def _discover_start_menu(
        self,
    ) -> list[Application]:

        applications = []

        roots = []

        for variable in (
            "APPDATA",
            "PROGRAMDATA",
        ):

            base = os.environ.get(variable)

            if base:

                roots.append(
                    Path(base)
                    / "Microsoft"
                    / "Windows"
                    / "Start Menu"
                    / "Programs"
                )

        for root in roots:

            if not root.exists():

                continue

            try:

                for shortcut in root.rglob("*.lnk"):

                    if not shortcut.is_file():

                        continue

                    name = shortcut.stem

                    if not self._is_allowed_name(name):

                        continue

                    applications.append(
                        Application(
                            name=name,
                            launch_path=str(shortcut),
                            source="start_menu",
                        )
                    )

            except OSError:

                continue

        return applications

    def _discover_registry(
        self,
    ) -> list[Application]:

        applications = []

        registry_roots = (
            winreg.HKEY_CURRENT_USER,
            winreg.HKEY_LOCAL_MACHINE,
        )

        registry_views = (
            winreg.KEY_WOW64_64KEY,
            winreg.KEY_WOW64_32KEY,
        )

        for root in registry_roots:

            for view in registry_views:

                try:

                    with winreg.OpenKey(
                        root,
                        self.APP_PATHS_KEY,
                        0,
                        winreg.KEY_READ | view,
                    ) as key:

                        count = winreg.QueryInfoKey(
                            key
                        )[0]

                        for index in range(count):

                            try:

                                executable = (
                                    winreg.EnumKey(
                                        key,
                                        index,
                                    )
                                )

                                with winreg.OpenKey(
                                    key,
                                    executable,
                                ) as app_key:

                                    value, _ = (
                                        winreg.QueryValueEx(
                                            app_key,
                                            None,
                                        )
                                    )

                                if not isinstance(
                                    value,
                                    str,
                                ):

                                    continue

                                path = Path(
                                    os.path.expandvars(
                                        value.strip().strip('"')
                                    )
                                )

                                if (
                                    path.suffix.lower()
                                    != ".exe"
                                ):

                                    continue

                                if not path.is_file():

                                    continue

                                name = Path(
                                    executable
                                ).stem

                                if not self._is_allowed_name(
                                    name
                                ):

                                    continue

                                applications.append(
                                    Application(
                                        name=name,
                                        launch_path=str(path),
                                        source="registry",
                                    )
                                )

                            except OSError:

                                continue

                except OSError:

                    continue

        return applications

    def _discover_system_apps(
        self,
    ) -> list[Application]:

        applications = []

        known_apps = {
            "Notepad": "notepad.exe",
            "Calculator": "calc.exe",
            "File Explorer": "explorer.exe",
            "Task Manager": "Taskmgr.exe",
            "Paint": "mspaint.exe",
            "Visual Studio Code": "code.exe",
            "Google Chrome": "chrome.exe",
            "Brave Browser": "brave.exe",
            "Microsoft Edge": "msedge.exe",
        }

        for name, executable in known_apps.items():

            path = shutil.which(executable)

            if path:

                applications.append(
                    Application(
                        name=name,
                        launch_path=path,
                        source="system_path",
                    )
                )

        return applications

    def _deduplicate(
        self,
        applications: list[Application],
    ) -> list[Application]:

        unique = {}

        for application in applications:

            key = (
                application.name.casefold(),
                os.path.normcase(
                    application.launch_path
                ),
            )

            if key not in unique:

                unique[key] = application

        return sorted(
            unique.values(),
            key=lambda app: app.name.casefold(),
        )

    def discover(
        self,
        force_refresh: bool = False,
    ) -> list[Application]:

        with self._lock:

            current_time = monotonic()

            if (
                not force_refresh
                and self._last_scan is not None
                and current_time - self._last_scan
                < self.cache_seconds
            ):

                return list(self._applications)

            applications = []

            applications.extend(
                self._discover_start_menu()
            )

            applications.extend(
                self._discover_registry()
            )

            applications.extend(
                self._discover_system_apps()
            )

            self._applications = (
                self._deduplicate(applications)
            )

            self._last_scan = monotonic()

            return list(self._applications)