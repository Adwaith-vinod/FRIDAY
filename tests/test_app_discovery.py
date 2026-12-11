import unittest

from unittest.mock import patch

from desktop.discovery import (
    Application,
    ApplicationDiscovery,
)


class TestApplicationDiscovery(unittest.TestCase):

    def setUp(self):

        self.discovery = ApplicationDiscovery()

        self.chrome = Application(
            name="Google Chrome",
            launch_path=r"C:\Apps\chrome.exe",
            source="registry",
        )

    def test_allowed_application(self):

        self.assertTrue(
            self.discovery._is_allowed_name(
                "Google Chrome"
            )
        )

    def test_blocked_uninstaller(self):

        self.assertFalse(
            self.discovery._is_allowed_name(
                "Uninstall Chrome"
            )
        )

    def test_deduplicate(self):

        result = self.discovery._deduplicate([
            self.chrome,
            self.chrome,
        ])

        self.assertEqual(len(result), 1)

    def test_cache(self):

        with (
            patch.object(
                self.discovery,
                "_discover_start_menu",
                return_value=[self.chrome],
            ) as scan,

            patch.object(
                self.discovery,
                "_discover_registry",
                return_value=[],
            ),

            patch.object(
                self.discovery,
                "_discover_system_apps",
                return_value=[],
            ),
        ):

            first = self.discovery.discover()

            second = self.discovery.discover()

            self.assertEqual(first, second)

            scan.assert_called_once()

    def test_force_refresh(self):

        with (
            patch.object(
                self.discovery,
                "_discover_start_menu",
                return_value=[self.chrome],
            ) as scan,

            patch.object(
                self.discovery,
                "_discover_registry",
                return_value=[],
            ),

            patch.object(
                self.discovery,
                "_discover_system_apps",
                return_value=[],
            ),
        ):

            self.discovery.discover()

            self.discovery.discover(
                force_refresh=True
            )

            self.assertEqual(
                scan.call_count,
                2,
            )

    def test_invalid_cache_duration(self):

        with self.assertRaises(ValueError):

            ApplicationDiscovery(
                cache_seconds=0
            )


if __name__ == "__main__":

    unittest.main()