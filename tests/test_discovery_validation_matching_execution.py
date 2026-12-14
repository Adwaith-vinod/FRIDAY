import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from desktop.app_manager import ApplicationManager
from desktop.app_matcher import ApplicationMatcher
from desktop.discovery import Application, ApplicationDiscovery
from desktop.process_manager import ProcessInfo, ProcessManager
from desktop.window_manager import WindowInfo, WindowManager


class TestDiscoveryValidationMatchingExecution(unittest.TestCase):
    def test_start_menu_shortcut_validation_statuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid_exe = root / "ValidApp.exe"
            valid_exe.write_bytes(b"MZ")
            setup_exe = root / "setup.exe"
            setup_exe.write_bytes(b"MZ")

            start_menu = root / "Microsoft" / "Windows" / "Start Menu" / "Programs"
            start_menu.mkdir(parents=True)
            valid_lnk = start_menu / "ValidApp.lnk"
            broken_lnk = start_menu / "Antigravity.lnk"
            uwp_lnk = start_menu / "StoreApp.lnk"
            installer_lnk = start_menu / "Some Setup.lnk"
            target_installer_lnk = start_menu / "Helper Tool.lnk"
            for p in (valid_lnk, broken_lnk, uwp_lnk, installer_lnk, target_installer_lnk):
                p.write_text("stub", encoding="utf-8")

            mapping = {
                str(valid_lnk): (str(valid_exe), "--flag", str(root), None),
                str(broken_lnk): (str(root / "Missing" / "Antigravity.exe"), "", "", None),
                str(uwp_lnk): ("", "", "", None),
                str(target_installer_lnk): (str(setup_exe), "", "", None),
            }

            discovery = ApplicationDiscovery()
            with (
                patch.dict(os.environ, {"APPDATA": str(root), "PROGRAMDATA": ""}),
                patch.object(
                    discovery,
                    "_resolve_shortcut_with_com",
                    side_effect=lambda p, **kw: mapping[str(p)],
                ),
                patch.object(discovery, "_discover_registry", return_value=[]),
                patch.object(discovery, "_discover_system_apps", return_value=[]),
                patch.object(discovery, "_discover_running_process_evidence", return_value={}),
            ):
                valid_apps = discovery.discover()
                invalid_apps = discovery.get_invalid_applications()

            self.assertEqual([a.name for a in valid_apps], ["ValidApp"])
            self.assertEqual(valid_apps[0].arguments, "--flag")
            self.assertEqual(valid_apps[0].executable_name, "ValidApp.exe")

            invalid_by_name = {a.name: a.validation_status for a in invalid_apps}
            self.assertEqual(invalid_by_name["Antigravity"], "broken_shortcut")
            self.assertEqual(invalid_by_name["StoreApp"], "unsupported")
            self.assertEqual(invalid_by_name["Some Setup"], "installer_or_uninstaller")
            self.assertEqual(invalid_by_name["Helper Tool"], "installer_or_uninstaller")

    def test_clean_path_value_handles_quotes_icon_index_and_env(self):
        with patch.dict(os.environ, {"LOCALAPPDATA": r"C:\Users\Test\AppData\Local"}):
            self.assertEqual(
                ApplicationDiscovery._clean_path_value(r'"%LOCALAPPDATA%\App\MyApp.exe" --arg'),
                r"C:\Users\Test\AppData\Local\App\MyApp.exe",
            )
            self.assertEqual(
                ApplicationDiscovery._clean_path_value(r"C:\Apps\Antigravity.exe,0"),
                r"C:\Apps\Antigravity.exe",
            )
            self.assertEqual(ApplicationDiscovery._clean_path_value("   "), "")

    def test_registry_handles_permission_errors_and_stale_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid_exe = Path(tmp) / "App.exe"
            valid_exe.write_bytes(b"MZ")
            discovery = ApplicationDiscovery()

            with patch("desktop.discovery.winreg.OpenKey", side_effect=PermissionError("denied")):
                self.assertEqual(discovery._discover_registry(), [])

            status_missing, _ = discovery._validate_target_exe(
                str(Path(tmp) / "Gone.exe"),
                "Gone App",
            )
            self.assertEqual(status_missing, "missing_executable")

            status_valid, _ = discovery._validate_target_exe(
                str(valid_exe),
                "App",
            )
            self.assertEqual(status_valid, "valid")

    def test_process_filtering_excludes_background_and_downloads(self):
        discovery = ApplicationDiscovery()
        self.assertFalse(discovery._is_user_facing_process("svchost.exe", r"C:\Windows\System32\svchost.exe"))
        self.assertFalse(discovery._is_user_facing_process("chrome_helper.exe", r"C:\Apps\helper.exe"))
        self.assertFalse(discovery._is_user_facing_process("installer.exe", r"C:\Users\me\Downloads\installer.exe"))
        self.assertTrue(discovery._is_user_facing_process("Antigravity IDE.exe", r"C:\Users\me\AppData\Local\Programs\Antigravity IDE\Antigravity IDE.exe"))

    def test_deduplicate_preserves_distinct_apps_and_versions(self):
        discovery = ApplicationDiscovery()
        apps = [
            Application("Visual Studio 2022", r"C:\VS\devenv.exe", "start_menu", executable_path=r"C:\VS\devenv.exe"),
            Application("Visual Studio Code", r"C:\VSCode\Code.exe", "start_menu", executable_path=r"C:\VSCode\Code.exe"),
            Application("Visual Studio 2022 Preview", r"C:\VSPrev\devenv.exe", "start_menu", executable_path=r"C:\VSPrev\devenv.exe"),
            Application("Microsoft Visual Studio Code (User)", r"C:\VSCode\Code.exe", "registry", executable_path=r"C:\VSCode\Code.exe"),
            Application("Chrome Profile 1", r"C:\Chrome\chrome.exe", "start_menu", executable_path=r"C:\Chrome\chrome.exe", arguments="--profile-directory=1"),
            Application("Chrome Profile 2", r"C:\Chrome\chrome.exe", "start_menu", executable_path=r"C:\Chrome\chrome.exe", arguments="--profile-directory=2"),
        ]
        deduped = discovery._deduplicate(apps)
        self.assertEqual(len(deduped), 5)
        vscode = [a for a in deduped if a.executable_path == r"C:\VSCode\Code.exe"][0]
        self.assertEqual(vscode.name, "Visual Studio Code")
        self.assertEqual(vscode.source, "start_menu")

    def test_matcher_prefers_valid_and_requests_clarification_for_broken_exact(self):
        matcher = ApplicationMatcher()
        broken = Application(
            name="Antigravity",
            launch_path=r"C:\StartMenu\Antigravity.lnk",
            source="start_menu",
            executable_path=r"C:\Missing\Antigravity.exe",
            executable_name="Antigravity.exe",
            validation_status="broken_shortcut",
            validation_reason="Target executable does not exist.",
        )
        valid_ide = Application(
            name="Antigravity IDE",
            launch_path=r"C:\StartMenu\Antigravity IDE.lnk",
            source="start_menu",
            executable_path=r"C:\Programs\Antigravity IDE\Antigravity IDE.exe",
            executable_name="Antigravity IDE.exe",
            validation_status="valid",
        )

        # Broken exact + valid alternative -> clarification ("Did you mean Antigravity IDE?")
        match = matcher.match("Antigravity", [valid_ide], invalid_applications=[broken])
        self.assertEqual(match.status, "suggestion")
        self.assertEqual(match.alternatives, ["Antigravity IDE"])

        # Broken exact with NO valid alternative -> broken_shortcut
        match_broken = matcher.match("Antigravity", [], invalid_applications=[broken])
        self.assertEqual(match_broken.status, "broken_shortcut")

        # Exact valid name -> matched
        match_exact = matcher.match("Antigravity IDE", [valid_ide], invalid_applications=[broken])
        self.assertEqual(match_exact.status, "matched")
        self.assertEqual(match_exact.application.name, "Antigravity IDE")

    def test_matcher_preserves_ambiguity_between_visual_studio_variants(self):
        matcher = ApplicationMatcher()
        apps = [
            Application("Visual Studio 2022", r"C:\VS\devenv.exe", "start_menu", executable_name="devenv.exe"),
            Application("Visual Studio Code", r"C:\Code\Code.exe", "start_menu", executable_name="Code.exe"),
            Application("Visual Studio 2022 Preview", r"C:\Prev\devenv.exe", "start_menu", executable_name="devenv.exe"),
        ]
        match = matcher.match("Visual Studio", apps)
        self.assertEqual(match.status, "ambiguous")
        self.assertGreaterEqual(len(match.alternatives), 2)

    def test_execution_winerrors_and_no_retry_after_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "MyApp.exe"
            exe.write_bytes(b"MZ")
            app = Application("MyApp", str(exe), "registry", executable_path=str(exe), executable_name="MyApp.exe")

            discovery = ApplicationDiscovery()
            with (
                patch.object(discovery, "_discover_start_menu", return_value=[app]),
                patch.object(discovery, "_discover_registry", return_value=[]),
                patch.object(discovery, "_discover_system_apps", return_value=[]),
                patch.object(discovery, "_discover_running_process_evidence", return_value={}),
            ):
                manager = ApplicationManager(discovery=discovery, matcher=ApplicationMatcher())

                # WinError 1223: canceled -> must not retry
                err_cancel = OSError("Canceled")
                err_cancel.winerror = 1223
                with patch("desktop.app_manager.os.startfile", side_effect=err_cancel) as start_mock:
                    res = manager.open_application("MyApp")
                    self.assertEqual(res["status"], "launch_cancelled")
                    start_mock.assert_called_once()

                # WinError 740: elevation required
                err_elev = OSError("Elevation required")
                err_elev.winerror = 740
                with patch("desktop.app_manager.os.startfile", side_effect=err_elev):
                    res = manager.open_application("MyApp")
                    self.assertEqual(res["status"], "elevation_required")

                # WinError 5: access denied
                err_perm = OSError("Access denied")
                err_perm.winerror = 5
                with patch("desktop.app_manager.os.startfile", side_effect=err_perm):
                    res = manager.open_application("MyApp")
                    self.assertEqual(res["status"], "permission_denied")

                # Executable removed after caching -> bounded refresh once & failure
                exe.unlink()
                with patch("desktop.app_manager.os.startfile") as start_mock:
                    res = manager.open_application("MyApp")
                    self.assertIn(res["status"], ("not_found", "failed", "broken_shortcut"))
                    start_mock.assert_not_called()

    def test_dynamic_process_and_window_identification(self):
        ide_app = Application(
            name="Antigravity IDE",
            launch_path=r"C:\Start\Antigravity IDE.lnk",
            source="start_menu",
            executable_path=r"C:\Apps\Antigravity IDE\Antigravity IDE.exe",
            executable_name="Antigravity IDE.exe",
        )
        discovery = ApplicationDiscovery()
        with (
            patch.object(discovery, "_discover_start_menu", return_value=[ide_app]),
            patch.object(discovery, "_discover_registry", return_value=[]),
            patch.object(discovery, "_discover_system_apps", return_value=[]),
            patch.object(discovery, "_discover_running_process_evidence", return_value={}),
        ):
            discovery.discover()
            pm = ProcessManager(discovery=discovery)
            wm = WindowManager(process_manager=pm, discovery=discovery)

            procs = [ProcessInfo(pid=500, name="Antigravity IDE.exe", memory_bytes=200 * 1024 ** 2)]
            wins = [WindowInfo(hwnd=1, pid=500, title="FRIDAY - Antigravity IDE", process_name="Antigravity IDE.exe", is_minimized=False, is_maximized=True)]

            with patch.object(pm, "list_processes", return_value=procs):
                status = pm.get_application_status("Antigravity")
                self.assertEqual(status["status"], "running")
                self.assertEqual(status["process_count"], 1)

            with patch.object(wm, "list_windows", return_value=wins):
                open_apps = wm.list_open_applications()
                self.assertEqual(open_apps[0]["application"], "Antigravity IDE")
                win_status = wm.get_application_window_status("Antigravity")
                self.assertEqual(win_status["status"], "window_detected")


if __name__ == "__main__":
    unittest.main()
