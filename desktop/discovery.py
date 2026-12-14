import os
import re
import shutil
import winreg
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import monotonic
from typing import Optional

import psutil


@dataclass(frozen=True)
class Application:

    name: str
    launch_path: str
    source: str
    executable_path: str = ""
    executable_name: str = ""
    arguments: str = ""
    working_directory: str = ""
    display_name: str = ""
    validation_status: str = "valid"
    validation_reason: str = ""
    shortcut_mtime_ns: int = 0

    @property
    def is_valid(self) -> bool:
        return self.validation_status == "valid"

    @property
    def is_broken(self) -> bool:
        return self.validation_status in (
            "broken_shortcut",
            "missing_executable",
            "invalid_path",
        )


class ApplicationDiscovery:

    BLOCKED_NAMES = (
        "uninstall",
        "uninstaller",
        "unins000",
        "setup",
        "install",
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

    UNINSTALL_KEY = (
        r"SOFTWARE\Microsoft\Windows"
        r"\CurrentVersion\Uninstall"
    )

    _IGNORED_PROCESS_EXES = frozenset({
        "system",
        "registry",
        "smss.exe",
        "csrss.exe",
        "wininit.exe",
        "services.exe",
        "lsass.exe",
        "svchost.exe",
        "fontdrvhost.exe",
        "dwm.exe",
        "conhost.exe",
        "sihost.exe",
        "taskhostw.exe",
        "ctfmon.exe",
        "runtimebroker.exe",
        "dllhost.exe",
        "searchhost.exe",
        "startmenuexperiencehost.exe",
        "shellexperiencehost.exe",
        "textinputhost.exe",
        "applicationframehost.exe",
        "msmpeng.exe",
        "nissrv.exe",
        "securityhealthservice.exe",
        "securityhealthsystray.exe",
        "audiodg.exe",
        "spoolsv.exe",
        "crashpad_handler.exe",
    })

    _IGNORED_PROCESS_SUBSTRINGS = (
        "helper",
        "updater",
        "installer",
        "uninstaller",
        "setup",
        "crashpad",
        "service",
        "broker",
    )

    _UNTRUSTED_PATH_MARKERS = (
        "\\downloads\\",
        "\\temp\\",
        "\\tmp\\",
        "\\windows\\system32\\",
        "\\windows\\syswow64\\",
    )

    _RE_QUOTED_EXE = re.compile(r'^"([^"]+?\.exe)"', re.IGNORECASE)
    _RE_UNQUOTED_EXE = re.compile(r'^(.*?\.exe)(?:\s*,|\s+|$)', re.IGNORECASE)

    def __init__(
        self,
        cache_seconds: int = 300,
    ):
        if cache_seconds <= 0:
            raise ValueError("Cache duration must be positive.")

        self.cache_seconds = cache_seconds
        self._applications: list[Application] = []
        self._invalid_applications: list[Application] = []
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

    @staticmethod
    def _clean_path_value(raw_value: str) -> str:
        """Extract an executable path from registry strings with quotes or icon indexes."""
        if not raw_value or not isinstance(raw_value, str):
            return ""

        text = raw_value.strip()
        if not text:
            return ""

        quoted = ApplicationDiscovery._RE_QUOTED_EXE.match(text)
        if quoted:
            return os.path.expandvars(quoted.group(1).strip())

        unquoted = ApplicationDiscovery._RE_UNQUOTED_EXE.match(text)
        if unquoted:
            return os.path.expandvars(unquoted.group(1).strip())

        # Fallback: strip trailing icon index like ",0" and outer quotes.
        cleaned = re.sub(r",\s*-?\d+\s*$", "", text).strip().strip('"')
        return os.path.expandvars(cleaned)

    @staticmethod
    def _resolve_shortcut_with_com(
        shortcut_path: Path,
        link=None,
        persist=None,
    ) -> tuple[str, str, str, Optional[str]]:
        """Read target path, arguments, and working directory of a .lnk via COM."""
        import pythoncom
        from win32com import storagecon
        from win32com.shell import shell

        owns_com = False
        owns_objects = link is None or persist is None

        try:
            if owns_objects:
                hr = pythoncom.CoInitialize()
                # CoInitialize returns 0 (S_OK) or 1 (S_FALSE) when this call initialized COM.
                owns_com = hr in (0, 1)
                link = pythoncom.CoCreateInstance(
                    shell.CLSID_ShellLink,
                    None,
                    pythoncom.CLSCTX_INPROC_SERVER,
                    shell.IID_IShellLink,
                )
                persist = link.QueryInterface(pythoncom.IID_IPersistFile)

            persist.Load(str(shortcut_path), storagecon.STGM_READ)
            raw_target, _ = link.GetPath(shell.SLGP_RAWPATH)
            arguments = link.GetArguments() or ""
            working_dir = link.GetWorkingDirectory() or ""
            return (
                os.path.expandvars((raw_target or "").strip()),
                arguments.strip(),
                os.path.expandvars(working_dir.strip()),
                None,
            )
        except Exception as error:
            return "", "", "", str(error)
        finally:
            if owns_objects:
                persist = None
                link = None
                if owns_com:
                    pythoncom.CoUninitialize()

    def _validate_target_exe(
        self,
        target_path: str,
        display_name: str,
        missing_status: str = "missing_executable",
    ) -> tuple[str, str]:
        """Validate a resolved executable path without executing it."""
        if not self._is_allowed_name(display_name):
            return "installer_or_uninstaller", "Name indicates installer or uninstaller."

        if not target_path:
            return "invalid_path", "Empty executable path."

        try:
            path = Path(target_path)
        except (OSError, ValueError):
            return "invalid_path", "Malformed executable path."

        if path.suffix.lower() != ".exe":
            return "unsupported", f"Unsupported target type: {path.suffix or 'non-exe'}"

        if not self._is_allowed_name(path.stem):
            return "installer_or_uninstaller", "Executable name indicates installer or uninstaller."

        try:
            if not path.exists() or not path.is_file():
                return missing_status, f"Target executable does not exist: {path}"
        except PermissionError:
            return "inaccessible", f"Permission denied inspecting: {path}"
        except OSError as error:
            return "invalid_path", str(error)

        return "valid", ""

    def validate_application(self, application: Application) -> tuple[str, str]:
        """Re-validate an Application entry right before use."""
        path = Path(application.launch_path)

        if path.suffix.lower() == ".lnk":
            if not path.is_file():
                return "broken_shortcut", "Shortcut file does not exist."

            # Fast path: if the .lnk mtime has not changed since discovery and we have
            # a cached executable_path, verify the executable directly (~0.1 ms).
            if application.executable_path and application.shortcut_mtime_ns:
                try:
                    current_mtime = path.stat().st_mtime_ns
                except OSError as error:
                    return "broken_shortcut", str(error)

                if current_mtime == application.shortcut_mtime_ns:
                    return self._validate_target_exe(
                        application.executable_path,
                        application.name,
                        missing_status="broken_shortcut",
                    )

            # Slow/fallback path (~5-70 ms): resolve .lnk via COM and ensure target/args
            # did not change unexpectedly.
            target, args, _, com_err = self._resolve_shortcut_with_com(path)
            if com_err:
                return "unsupported", f"Could not inspect shortcut: {com_err}"
            if not target:
                return "unsupported", "Shortcut has no direct executable target."
            if application.executable_path and (
                os.path.normcase(target) != os.path.normcase(application.executable_path)
                or args.strip() != application.arguments.strip()
            ):
                return "broken_shortcut", "Shortcut target or launch arguments changed since discovery."
            return self._validate_target_exe(
                target,
                application.name,
                missing_status="broken_shortcut",
            )

        if application.executable_path:
            return self._validate_target_exe(
                application.executable_path,
                application.name,
                missing_status="missing_executable",
            )

        return self._validate_target_exe(
            application.launch_path,
            application.name,
            missing_status="missing_executable",
        )

    def _discover_start_menu(
        self,
    ) -> list[Application]:
        import pythoncom
        from win32com.shell import shell

        applications: list[Application] = []
        roots: list[Path] = []

        for variable in ("APPDATA", "PROGRAMDATA"):
            base = os.environ.get(variable)
            if base:
                roots.append(
                    Path(base)
                    / "Microsoft"
                    / "Windows"
                    / "Start Menu"
                    / "Programs"
                )

        owns_com = False
        link = None
        persist = None

        try:
            try:
                hr = pythoncom.CoInitialize()
                owns_com = hr in (0, 1)
                link = pythoncom.CoCreateInstance(
                    shell.CLSID_ShellLink,
                    None,
                    pythoncom.CLSCTX_INPROC_SERVER,
                    shell.IID_IShellLink,
                )
                persist = link.QueryInterface(pythoncom.IID_IPersistFile)
            except Exception:
                link = None
                persist = None

            for root in roots:
                if not root.exists():
                    continue

                try:
                    for shortcut in root.rglob("*.lnk"):
                        if not shortcut.is_file():
                            continue

                        name = shortcut.stem
                        if not self._is_allowed_name(name):
                            applications.append(
                                Application(
                                    name=name,
                                    launch_path=str(shortcut),
                                    source="start_menu",
                                    display_name=name,
                                    validation_status="installer_or_uninstaller",
                                    validation_reason="Shortcut name indicates installer or uninstaller.",
                                )
                            )
                            continue

                        target, args, wd, com_err = self._resolve_shortcut_with_com(
                            shortcut,
                            link=link,
                            persist=persist,
                        )

                        if com_err is not None:
                            applications.append(
                                Application(
                                    name=name,
                                    launch_path=str(shortcut),
                                    source="start_menu",
                                    display_name=name,
                                    validation_status="unsupported",
                                    validation_reason=f"Could not inspect shortcut: {com_err}",
                                )
                            )
                            continue

                        if not target:
                            # UWP/Store or MSI-advertised shortcut without a direct filesystem path.
                            applications.append(
                                Application(
                                    name=name,
                                    launch_path=str(shortcut),
                                    source="start_menu",
                                    display_name=name,
                                    validation_status="unsupported",
                                    validation_reason="Shortcut has no direct filesystem target.",
                                )
                            )
                            continue

                        status, reason = self._validate_target_exe(
                            target,
                            name,
                            missing_status="broken_shortcut",
                        )

                        exe_name = (
                            Path(target).name
                            if target.lower().endswith(".exe")
                            else ""
                        )
                        try:
                            mtime_ns = shortcut.stat().st_mtime_ns
                        except OSError:
                            mtime_ns = 0

                        applications.append(
                            Application(
                                name=name,
                                launch_path=str(shortcut),
                                source="start_menu",
                                executable_path=target,
                                executable_name=exe_name,
                                arguments=args,
                                working_directory=wd,
                                display_name=name,
                                validation_status=status,
                                validation_reason=reason,
                                shortcut_mtime_ns=mtime_ns,
                            )
                        )
                except OSError:
                    continue
        finally:
            persist = None
            link = None
            if owns_com:
                pythoncom.CoUninitialize()

        return applications

    def _discover_app_paths_registry(self) -> list[Application]:
        applications: list[Application] = []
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
                        count = winreg.QueryInfoKey(key)[0]

                        for index in range(count):
                            try:
                                executable = winreg.EnumKey(key, index)
                                with winreg.OpenKey(key, executable) as app_key:
                                    value, _ = winreg.QueryValueEx(app_key, None)

                                if not isinstance(value, str):
                                    continue

                                exe_path = self._clean_path_value(value)
                                name = Path(executable).stem
                                status, reason = self._validate_target_exe(
                                    exe_path,
                                    name,
                                    missing_status="missing_executable",
                                )

                                if status == "unsupported":
                                    continue

                                applications.append(
                                    Application(
                                        name=name,
                                        launch_path=exe_path,
                                        source="registry",
                                        executable_path=exe_path,
                                        executable_name=Path(exe_path).name if exe_path else "",
                                        display_name=name,
                                        validation_status=status,
                                        validation_reason=reason,
                                    )
                                )
                            except OSError:
                                continue
                except OSError:
                    continue

        return applications

    @staticmethod
    def _read_reg_value(key, value_name: str):
        try:
            value, _ = winreg.QueryValueEx(key, value_name)
            return value
        except OSError:
            return None

    def _discover_uninstall_registry(self) -> list[Application]:
        applications: list[Application] = []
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
                        self.UNINSTALL_KEY,
                        0,
                        winreg.KEY_READ | view,
                    ) as key:
                        count = winreg.QueryInfoKey(key)[0]
                        for index in range(count):
                            try:
                                subkey_name = winreg.EnumKey(key, index)
                                with winreg.OpenKey(key, subkey_name) as subkey:
                                    sys_comp = self._read_reg_value(subkey, "SystemComponent")
                                    if sys_comp == 1:
                                        continue

                                    display_name = self._read_reg_value(subkey, "DisplayName")
                                    if not isinstance(display_name, str) or not display_name.strip():
                                        continue
                                    display_name = display_name.strip()

                                    if not self._is_allowed_name(display_name):
                                        continue

                                    display_icon = self._read_reg_value(subkey, "DisplayIcon")
                                    install_loc = self._read_reg_value(subkey, "InstallLocation")

                                    candidate_exe = ""
                                    if isinstance(display_icon, str) and display_icon.strip():
                                        candidate_exe = self._clean_path_value(display_icon)

                                    if (
                                        (not candidate_exe or not candidate_exe.lower().endswith(".exe"))
                                        and isinstance(install_loc, str)
                                        and install_loc.strip()
                                    ):
                                        loc_path = Path(
                                            os.path.expandvars(install_loc.strip().strip('"'))
                                        )
                                        try:
                                            if loc_path.is_dir():
                                                exes = [
                                                    p for p in loc_path.iterdir()
                                                    if p.is_file()
                                                    and p.suffix.lower() == ".exe"
                                                    and self._is_allowed_name(p.stem)
                                                ]
                                                if len(exes) == 1:
                                                    candidate_exe = str(exes[0])
                                        except OSError:
                                            pass

                                    if not candidate_exe or not candidate_exe.lower().endswith(".exe"):
                                        continue

                                    status, reason = self._validate_target_exe(
                                        candidate_exe,
                                        display_name,
                                        missing_status="missing_executable",
                                    )

                                    applications.append(
                                        Application(
                                            name=display_name,
                                            launch_path=candidate_exe,
                                            source="registry",
                                            executable_path=candidate_exe,
                                            executable_name=Path(candidate_exe).name,
                                            display_name=display_name,
                                            validation_status=status,
                                            validation_reason=reason,
                                        )
                                    )
                            except OSError:
                                continue
                except OSError:
                    continue

        return applications

    def _discover_registry(
        self,
    ) -> list[Application]:
        applications = self._discover_app_paths_registry()
        applications.extend(self._discover_uninstall_registry())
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
                        executable_path=path,
                        executable_name=Path(path).name,
                        display_name=name,
                        validation_status="valid",
                    )
                )

        return applications

    def _is_user_facing_process(self, name: str, exe_path: str) -> bool:
        if not name or not exe_path:
            return False

        lowered = name.casefold()
        if lowered in self._IGNORED_PROCESS_EXES:
            return False

        if any(sub in lowered for sub in self._IGNORED_PROCESS_SUBSTRINGS):
            return False

        norm_path = exe_path.casefold()
        if any(marker in norm_path for marker in self._UNTRUSTED_PATH_MARKERS):
            return False

        return True

    def _discover_running_process_evidence(self) -> dict[str, str]:
        """Collect corroborating executable paths for currently running user-facing apps."""
        evidence: dict[str, str] = {}
        try:
            iterator = psutil.process_iter(attrs=["name", "exe"])
        except Exception:
            return evidence

        for process in iterator:
            try:
                info = process.info
                name = info.get("name") or ""
                exe = info.get("exe") or ""
                if not self._is_user_facing_process(name, exe):
                    continue
                evidence.setdefault(name.casefold(), exe)
            except (
                psutil.NoSuchProcess,
                psutil.AccessDenied,
                psutil.ZombieProcess,
            ):
                continue

        return evidence

    @staticmethod
    def _source_rank(source: str) -> int:
        return {
            "start_menu": 3,
            "registry": 2,
            "system_path": 1,
        }.get(source, 0)

    def _deduplicate(
        self,
        applications: list[Application],
    ) -> list[Application]:
        # First pass: exact (name, target, args) deduplication.
        # Second pass (for valid apps with a resolved executable_path): merge entries
        # pointing to the same executable and identical arguments (e.g. Start Menu
        # "Antigravity IDE" vs Uninstall "Antigravity IDE (User)"), keeping the
        # highest-priority source and cleaner display name while preserving distinct
        # shortcut profiles/arguments or distinct executable versions.
        unique: dict[tuple[str, ...], Application] = {}

        for application in applications:
            target = (
                application.executable_path
                or application.launch_path
            )
            norm_target = os.path.normcase(target)
            norm_args = application.arguments.strip().casefold()

            if application.is_valid and application.executable_path:
                key: tuple[str, ...] = ("exe", norm_target, norm_args)
            else:
                key = ("name", application.name.casefold(), norm_target, norm_args)

            existing = unique.get(key)
            if existing is None:
                unique[key] = application
                continue

            new_score = (
                self._source_rank(application.source),
                -len(application.name),
            )
            old_score = (
                self._source_rank(existing.source),
                -len(existing.name),
            )
            if new_score > old_score:
                unique[key] = application

        return sorted(
            unique.values(),
            key=lambda app: app.name.casefold(),
        )

    def _enrich_with_process_evidence(
        self,
        applications: list[Application],
        process_evidence: dict[str, str],
    ) -> list[Application]:
        if not process_evidence:
            return applications

        enriched: list[Application] = []
        for app in applications:
            if app.is_valid and not app.executable_name:
                candidate_key = f"{app.name.casefold()}.exe"
                if candidate_key in process_evidence:
                    exe_path = process_evidence[candidate_key]
                    app = Application(
                        name=app.name,
                        launch_path=app.launch_path,
                        source=app.source,
                        executable_path=exe_path,
                        executable_name=Path(exe_path).name,
                        arguments=app.arguments,
                        working_directory=app.working_directory,
                        display_name=app.display_name or app.name,
                        validation_status=app.validation_status,
                        validation_reason=app.validation_reason,
                    )
            enriched.append(app)
        return enriched

    def get_invalid_applications(self) -> list[Application]:
        """Return invalid/broken entries seen during the most recent scan."""
        with self._lock:
            return list(self._invalid_applications)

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

            raw_applications: list[Application] = []
            raw_applications.extend(self._discover_start_menu())
            raw_applications.extend(self._discover_registry())
            raw_applications.extend(self._discover_system_apps())

            process_evidence = self._discover_running_process_evidence()
            raw_applications = self._enrich_with_process_evidence(
                raw_applications,
                process_evidence,
            )

            valid_apps = [app for app in raw_applications if app.is_valid]
            invalid_apps = [app for app in raw_applications if not app.is_valid]

            self._applications = self._deduplicate(valid_apps)
            self._invalid_applications = self._deduplicate(invalid_apps)
            self._last_scan = monotonic()

            return list(self._applications)
