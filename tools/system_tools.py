from datetime import datetime
from pathlib import Path

import psutil

from tools.registry import (
    Tool,
    ToolRegistry,
    PermissionLevel,
)


def get_current_time() -> dict:

    now = datetime.now().astimezone()

    return {
        "time": now.strftime("%I:%M:%S %p"),
        "timezone": now.tzname(),
    }


def get_current_date() -> dict:

    now = datetime.now()

    return {
        "date": now.strftime("%d %B %Y"),
        "day": now.strftime("%A"),
    }


def get_battery_status() -> dict:

    battery = psutil.sensors_battery()

    if battery is None:

        return {
            "available": False,
            "message": "Battery information is unavailable.",
        }

    return {
        "available": True,
        "percentage": round(battery.percent, 1),
        "plugged_in": battery.power_plugged,
    }


def get_cpu_usage() -> dict:

    return {
        "usage_percent": psutil.cpu_percent(
            interval=0.5
        ),
        "physical_cores": psutil.cpu_count(
            logical=False
        ),
        "logical_processors": psutil.cpu_count(
            logical=True
        ),
    }


def get_ram_usage() -> dict:

    memory = psutil.virtual_memory()

    gb = 1024 ** 3

    return {
        "total_gib": round(memory.total / gb, 2),
        "available_gib": round(memory.available / gb, 2),
        "used_gib": round(memory.used / gb, 2),
        "usage_percent": memory.percent,
    }


def get_disk_usage(drive: str) -> dict:

    drive = drive.strip().upper()

    drive = drive.rstrip("\\/:")

    if (
        len(drive) != 1
        or drive not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    ):

        raise ValueError(
            "Provide a valid Windows drive letter."
        )

    path = Path(f"{drive}:\\")

    if not path.exists():

        raise FileNotFoundError(
            f"Drive {drive}: is unavailable."
        )

    usage = psutil.disk_usage(str(path))

    gb = 1024 ** 3

    return {
        "drive": f"{drive}:",
        "total_gib": round(usage.total / gb, 2),
        "used_gib": round(usage.used / gb, 2),
        "free_gib": round(usage.free / gb, 2),
        "usage_percent": usage.percent,
    }


def empty_parameters() -> dict:

    return {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    }


def register_system_tools(registry: ToolRegistry):

    registry.register(
        Tool(
            name="get_current_time",
            description=(
                "Get the current local time from the computer."
            ),
            parameters=empty_parameters(),
            handler=get_current_time,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="get_current_date",
            description=(
                "Get today's local date and day of the week."
            ),
            parameters=empty_parameters(),
            handler=get_current_date,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="get_battery_status",
            description=(
                "Get the laptop battery percentage "
                "and charging connection status."
            ),
            parameters=empty_parameters(),
            handler=get_battery_status,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="get_cpu_usage",
            description=(
                "Get current CPU utilization and "
                "processor core information."
            ),
            parameters=empty_parameters(),
            handler=get_cpu_usage,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="get_ram_usage",
            description=(
                "Get total, used and available RAM "
                "and memory utilization."
            ),
            parameters=empty_parameters(),
            handler=get_ram_usage,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="get_disk_usage",
            description=(
                "Get total, used and free storage "
                "on a specified Windows drive."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "drive": {
                        "type": "string",
                        "description": (
                            "Windows drive letter, "
                            "for example C or D."
                        ),
                    },
                },
                "required": ["drive"],
                "additionalProperties": False,
            },
            handler=get_disk_usage,
            permission=PermissionLevel.READ_ONLY,
        )
    )