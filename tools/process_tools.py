from desktop.process_manager import ProcessManager
from desktop.window_manager import WindowManager

from tools.registry import (
    Tool,
    ToolRegistry,
    PermissionLevel,
)


def register_process_tools(
    registry: ToolRegistry,
    process_manager: ProcessManager,
    window_manager: WindowManager,
) -> None:

    application_parameters = {
        "type": "object",
        "properties": {
            "app_name": {
                "type": "string",
                "description": (
                    "Application name, such as Chrome, "
                    "Notepad, Spotify or VS Code."
                ),
            },
        },
        "required": ["app_name"],
        "additionalProperties": False,
    }

    empty_parameters = {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    }

    def get_active_window() -> dict:

        window = window_manager.get_active_window()

        if window is None:
            return {
                "status": "not_detected",
                "message": "No foreground window detected.",
            }

        process_name = window.process_name.casefold()

        application = window_manager.DISPLAY_NAMES.get(process_name)
        if not application and hasattr(window_manager, "resolve_display_name"):
            resolved = window_manager.resolve_display_name(window.process_name)
            if isinstance(resolved, str) and resolved:
                application = resolved
        if not application:
            application = process_name.removesuffix(".exe")

        return {
            "status": "detected",
            "application": application,
            "process_name": window.process_name,
            "minimized": window.is_minimized,
            "maximized": window.is_maximized,
        }

    def list_open_applications() -> dict:

        applications = (
            window_manager.list_open_applications()
        )

        return {
            "application_count": len(applications),
            "applications": [
                {
                    "application": app["application"],
                    "window_count": app["window_count"],
                }
                for app in applications
            ],
        }

    def get_application_window_status(
        app_name: str,
    ) -> dict:

        result = (
            window_manager.get_application_window_status(
                app_name
            )
        )

        if "windows" in result:

            result["windows"] = [
                {
                    "minimized": window["minimized"],
                    "maximized": window["maximized"],
                }
                for window in result["windows"]
            ]

        return result

    registry.register(
        Tool(
            name="get_application_status",
            description=(
                "Check whether an application's processes "
                "are currently running. This includes "
                "applications running in the background."
            ),
            parameters=application_parameters,
            handler=process_manager.get_application_status,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="get_application_memory",
            description=(
                "Get the combined working-set memory usage "
                "of a running application's matching processes. "
                "Returns memory in MiB and GiB. "
                "Shared memory may be counted more than once."
            ),
            parameters=application_parameters,
            handler=process_manager.get_application_memory,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="get_top_memory_processes",
            description=(
                "Identify individual running processes "
                "with the highest working-set memory usage. "
                "This ranks processes, not grouped applications."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": (
                            "Number of processes to return, "
                            "between 1 and 20. Default is 5."
                        ),
                        "minimum": 1,
                        "maximum": 20,
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=process_manager.get_top_memory_processes,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="list_open_applications",
            description=(
                "List applications with detected desktop "
                "windows, including minimized windows. "
                "Does not list background-only processes."
            ),
            parameters=empty_parameters,
            handler=list_open_applications,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="get_active_window",
            description=(
                "Identify the application that currently "
                "owns the foreground window. Use when the "
                "user asks which application they are using."
            ),
            parameters=empty_parameters,
            handler=get_active_window,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="get_application_window_status",
            description=(
                "Check whether an application has detected "
                "desktop windows, whether those windows are "
                "minimized or maximized, or whether the "
                "application is running without a detected window."
            ),
            parameters=application_parameters,
            handler=get_application_window_status,
            permission=PermissionLevel.READ_ONLY,
        )
    )