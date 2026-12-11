import os

from pathlib import Path

from desktop.discovery import ApplicationDiscovery
from desktop.app_matcher import ApplicationMatcher


class ApplicationManager:

    def __init__(
        self,
        discovery: ApplicationDiscovery,
        matcher: ApplicationMatcher,
    ):

        self.discovery = discovery

        self.matcher = matcher

    def list_applications(
        self,
        refresh: bool = False,
    ) -> list[str]:

        applications = self.discovery.discover(
            force_refresh=refresh
        )

        names = {
            application.name
            for application in applications
        }

        return sorted(
            names,
            key=str.casefold,
        )

    def find_application(
        self,
        app_name: str,
    ) -> dict:

        if not app_name.strip():

            return {
                "status": "invalid_request",
                "message": "Application name is required.",
            }

        applications = self.discovery.discover()

        match = self.matcher.match(
            app_name,
            applications,
        )

        if match.status == "not_found":

            applications = self.discovery.discover(
                force_refresh=True
            )

            match = self.matcher.match(
                app_name,
                applications,
            )

        if match.status == "matched":

            return {
                "status": "found",
                "name": match.application.name,
                "source": match.application.source,
            }

        if match.status in (
            "ambiguous",
            "suggestion",
        ):

            return {
                "status": match.status,
                "alternatives": match.alternatives,
            }

        return {
            "status": "not_found",
            "requested_name": app_name,
            "message": (
                "Application was not found "
                "in the discovered catalogue."
            ),
        }

    def open_application(
        self,
        app_name: str,
    ) -> dict:

        if not app_name.strip():

            return {
                "status": "invalid_request",
                "message": "Application name is required.",
            }

        applications = self.discovery.discover()

        match = self.matcher.match(
            app_name,
            applications,
        )

        if match.status == "not_found":

            applications = self.discovery.discover(
                force_refresh=True
            )

            match = self.matcher.match(
                app_name,
                applications,
            )

        if match.status in (
            "ambiguous",
            "suggestion",
        ):

            return {
                "status": "clarification_required",
                "requested_name": app_name,
                "alternatives": match.alternatives,
                "message": (
                    "Ask the user which application "
                    "they want to open."
                ),
            }

        if (
            match.status != "matched"
            or match.application is None
        ):

            return {
                "status": "not_found",
                "requested_name": app_name,
                "message": (
                    "Application was not found "
                    "in the discovered catalogue."
                ),
            }

        application = match.application

        path = Path(
            application.launch_path
        )

        if not path.is_file():

            return {
                "status": "failed",
                "name": application.name,
                "message": (
                    "Application launch file "
                    "is unavailable."
                ),
            }

        if path.suffix.lower() not in (
            ".exe",
            ".lnk",
        ):

            return {
                "status": "failed",
                "name": application.name,
                "message": (
                    "Unsupported application launch type."
                ),
            }

        try:

            os.startfile(str(path))

        except OSError as error:

            return {
                "status": "failed",
                "name": application.name,
                "message": str(error),
            }

        return {
            "status": "launch_requested",
            "name": application.name,
            "message": (
                "Windows accepted the application "
                "launch request."
            ),
        }