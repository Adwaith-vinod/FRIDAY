from desktop.window_manager import WindowManager

from tools.registry import (
    PermissionLevel,
    Tool,
    ToolRegistry,
)


def register_window_tools(
    registry: ToolRegistry,
    manager: WindowManager,
) -> None:

    window_target_schema = {
        "type": "object",
        "properties": {
            "app_name": {
                "type": "string",
                "description": (
                    "The application whose window "
                    "should be controlled."
                ),
            },
            "hwnd": {
                "type": "integer",
                "description": (
                    "Optional specific window handle "
                    "selected during clarification."
                ),
            },
        },
        "required": ["app_name"],
        "additionalProperties": False,
    }

    restore_schema = {
        "type": "object",
        "properties": {
            "app_name": {
                "type": "string",
                "description": (
                    "The application whose window "
                    "should be restored."
                ),
            },
            "hwnd": {
                "type": "integer",
                "description": (
                    "Optional specific window handle."
                ),
            },
            "normal_size": {
                "type": "boolean",
                "description": (
                    "Whether to restore directly to normal "
                    "non-maximized size."
                ),
            },
        },
        "required": ["app_name"],
        "additionalProperties": False,
    }

    close_schema = {
        "type": "object",
        "properties": {
            "app_name": {"type": "string"},
            "hwnd": {"type": "integer"},
            "expected_pid": {"type": "integer"},
            "expected_create_time": {"type": "number"},
            "expected_thread_id": {"type": "integer"},
            "expected_process_name": {"type": "string"},
            "expected_executable_path": {"type": "string"},
        },
        "required": ["app_name", "hwnd", "expected_pid"],
        "additionalProperties": False,
    }

    empty_schema = {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    }

    registry.register(
        Tool(
            name="minimize_window",
            description=(
                "Minimize an existing application window "
                "when explicitly requested by the user."
            ),
            parameters=window_target_schema,
            handler=manager.minimize_window,
            permission=PermissionLevel.SAFE_ACTION,
        )
    )

    registry.register(
        Tool(
            name="maximize_window",
            description=(
                "Maximize an existing application window "
                "when explicitly requested by the user."
            ),
            parameters=window_target_schema,
            handler=manager.maximize_window,
            permission=PermissionLevel.SAFE_ACTION,
        )
    )

    registry.register(
        Tool(
            name="restore_window",
            description=(
                "Restore an existing application window "
                "when explicitly requested by the user."
            ),
            parameters=restore_schema,
            handler=manager.restore_window,
            permission=PermissionLevel.SAFE_ACTION,
        )
    )

    registry.register(
        Tool(
            name="focus_window",
            description=(
                "Bring an existing application window "
                "to the foreground when explicitly "
                "requested by the user."
            ),
            parameters=window_target_schema,
            handler=manager.focus_window,
            permission=PermissionLevel.SAFE_ACTION,
        )
    )

    registry.register(
        Tool(
            name="prepare_close_window",
            description=(
                "Inspect open windows for an application "
                "before requesting user close confirmation."
            ),
            parameters=window_target_schema,
            handler=manager.prepare_close_window,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="close_window",
            description=(
                "Send a normal Windows close request to a "
                "confirmed window handle."
            ),
            parameters=close_schema,
            handler=manager.close_window,
            permission=PermissionLevel.CONFIRMATION_REQUIRED,
        )
    )

    registry.register(
        Tool(
            name="show_desktop",
            description=(
                "Minimize open windows to show the Windows desktop."
            ),
            parameters=empty_schema,
            handler=manager.show_desktop,
            permission=PermissionLevel.SAFE_ACTION,
        )
    )

    registry.register(
        Tool(
            name="switch_previous_window",
            description=(
                "Switch back to the previously active application window."
            ),
            parameters=empty_schema,
            handler=manager.switch_previous_window,
            permission=PermissionLevel.SAFE_ACTION,
        )
    )
