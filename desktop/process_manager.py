from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import psutil


@dataclass(frozen=True)
class ProcessInfo:

    pid: int
    name: str
    memory_bytes: int

    @property
    def memory_mb(self) -> float:
        return round(
            self.memory_bytes / (1024 ** 2),
            2,
        )


class ProcessManager:

    APPLICATION_ALIASES = {
        "chrome": "chrome.exe",
        "google chrome": "chrome.exe",
        "brave": "brave.exe",
        "brave browser": "brave.exe",
        "edge": "msedge.exe",
        "microsoft edge": "msedge.exe",
        "notepad": "notepad.exe",
        "calculator": "calculatorapp.exe",
        "vs code": "code.exe",
        "vscode": "code.exe",
        "visual studio code": "code.exe",
        "spotify": "spotify.exe",
        "discord": "discord.exe",
        "file explorer": "explorer.exe",
        "task manager": "taskmgr.exe",
        "antigravity": "antigravity.exe",
    }

    def __init__(self, discovery=None):
        self.discovery = discovery

    def normalize_name(
        self,
        app_name: str,
    ) -> str:
        name = app_name.strip().casefold()

        if not name:
            return ""

        if name in self.APPLICATION_ALIASES:
            return self.APPLICATION_ALIASES[name]

        if not name.endswith(".exe"):
            name += ".exe"

        return name

    def resolve_target_names(
        self,
        app_name: str,
    ) -> set[str]:
        """Resolve static aliases plus executable names from validated discovery data."""
        cleaned = app_name.strip().casefold()
        if not cleaned:
            return set()

        targets: set[str] = set()
        normalized = self.normalize_name(app_name)
        if normalized:
            targets.add(normalized)

        if self.discovery is not None:
            try:
                apps = self.discovery.discover()
            except Exception:
                apps = []

            query_stem = cleaned.removesuffix(".exe").strip()
            for app in apps:
                if not getattr(app, "is_valid", True):
                    continue
                exe_name = getattr(app, "executable_name", "") or ""
                if not exe_name and getattr(app, "launch_path", "").lower().endswith(".exe"):
                    exe_name = Path(app.launch_path).name
                if not exe_name:
                    continue

                app_norm = app.name.strip().casefold()
                display_norm = (getattr(app, "display_name", "") or "").strip().casefold()
                exe_stem = Path(exe_name).stem.casefold()

                if (
                    query_stem == app_norm
                    or query_stem == display_norm
                    or query_stem == exe_stem
                    or app_norm.startswith(query_stem + " ")
                    or display_norm.startswith(query_stem + " ")
                ):
                    targets.add(exe_name.casefold())

        return targets

    def list_processes(
        self,
        include_memory: bool = True,
    ) -> list[ProcessInfo]:
        processes = []
        attrs = ["pid", "name", "memory_info"] if include_memory else ["pid", "name"]

        for process in psutil.process_iter(attrs=attrs):
            try:
                info = process.info
                name = info.get("name")
                if not name:
                    continue

                if include_memory:
                    memory = info.get("memory_info")
                    if memory is None:
                        continue
                    memory_bytes = memory.rss
                else:
                    memory_bytes = 0

                processes.append(
                    ProcessInfo(
                        pid=info["pid"],
                        name=name,
                        memory_bytes=memory_bytes,
                    )
                )
            except (
                psutil.NoSuchProcess,
                psutil.AccessDenied,
                psutil.ZombieProcess,
            ):
                continue

        return processes

    def find_processes(
        self,
        app_name: str,
        include_memory: bool = False,
    ) -> list[ProcessInfo]:
        target_names = self.resolve_target_names(app_name)
        if not target_names:
            return []

        return [
            process
            for process in self.list_processes(include_memory=include_memory)
            if process.name.casefold() in target_names
        ]

    def get_application_status(
        self,
        app_name: str,
    ) -> dict:
        if not app_name.strip():
            return {
                "status": "invalid_request",
                "message": "Application name is required.",
            }

        processes = self.find_processes(app_name)

        return {
            "status": "running" if processes else "not_detected",
            "application": app_name,
            "process_count": len(processes),
            "process_ids": [process.pid for process in processes],
            "process_names": sorted({process.name for process in processes}),
        }

    def get_application_memory(
        self,
        app_name: str,
    ) -> dict:
        if not app_name.strip():
            return {
                "status": "invalid_request",
                "message": "Application name is required.",
            }

        processes = self.find_processes(app_name, include_memory=True)

        if not processes:
            return {
                "status": "not_detected",
                "application": app_name,
            }

        total_memory = sum(
            process.memory_bytes
            for process in processes
        )

        return {
            "status": "running",
            "application": app_name,
            "process_count": len(processes),
            "memory_mib": round(total_memory / (1024 ** 2), 2),
            "memory_gib": round(total_memory / (1024 ** 3), 3),
            "measurement": "summed_working_set",
        }

    def get_top_memory_processes(
        self,
        limit: int = 5,
    ) -> list[dict]:
        if not 1 <= limit <= 20:
            raise ValueError("Limit must be between 1 and 20.")

        processes = self.list_processes()
        processes.sort(
            key=lambda process: process.memory_bytes,
            reverse=True,
        )

        return [
            {
                "pid": process.pid,
                "name": process.name,
                "memory_mib": process.memory_mb,
            }
            for process in processes[:limit]
        ]
