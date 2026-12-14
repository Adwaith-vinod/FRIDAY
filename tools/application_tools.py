from desktop.app_manager import ApplicationManager

from tools.registry import (
    Tool,
    ToolRegistry,
    PermissionLevel,
)


def register_application_tools(
    registry: ToolRegistry,
    manager: ApplicationManager,
):

    app_name_parameters = {
        "type": "object",
        "properties": {
            "app_name": {
                "type": "string",
                "description": (
                    "The name of the Windows "
                    "application requested by the user."
                ),
            }
        },
        "required": ["app_name"],
        "additionalProperties": False,
    }

    registry.register(
        Tool(
            name="find_application",
            description=(
                "Search for a Windows application "
                "in the discovered application catalogue. "
                "Use when the user asks whether "
                "an application is available."
            ),
            parameters=app_name_parameters,
            handler=manager.find_application,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    open_app_parameters = {
        "type": "object",
        "properties": {
            "app_name": {
                "type": "string",
                "description": (
                    "The name of the Windows "
                    "application requested by the user."
                ),
            },
            "new_window": {
                "type": "boolean",
                "description": (
                    "Whether the user explicitly asked "
                    "to open a new window."
                ),
            },
        },
        "required": ["app_name"],
        "additionalProperties": False,
    }

    registry.register(
        Tool(
            name="open_application",
            description=(
                "Request Windows to launch an application "
                "explicitly requested by the user. "
                "Use only when the user wants to open "
                "or launch an application. "
                "If clarification is required, ask the user "
                "instead of choosing automatically. "
                "Do not automatically retry a failed launch. "
                "A launch_requested status does not confirm "
                "that the application window appeared."
            ),
            parameters=open_app_parameters,
            handler=manager.open_application,
            permission=PermissionLevel.SAFE_ACTION,
        )
    )