from dataclasses import dataclass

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

    def list_processes(
        self,
    ) -> list[ProcessInfo]:

        processes = []

        for process in psutil.process_iter(
            attrs=[
                "pid",
                "name",
                "memory_info",
            ],
        ):

            try:

                info = process.info

                name = info.get("name")

                memory = info.get("memory_info")

                if not name or memory is None:

                    continue

                processes.append(
                    ProcessInfo(
                        pid=info["pid"],
                        name=name,
                        memory_bytes=memory.rss,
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
    ) -> list[ProcessInfo]:

        target_name = self.normalize_name(
            app_name
        )

        if not target_name:

            return []

        return [
            process
            for process in self.list_processes()
            if process.name.casefold()
            == target_name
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

        processes = self.find_processes(
            app_name
        )

        return {
            "status": (
                "running"
                if processes
                else "not_detected"
            ),
            "application": app_name,
            "process_count": len(processes),
            "process_ids": [
                process.pid
                for process in processes
            ],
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

        processes = self.find_processes(
            app_name
        )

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
            "memory_mib": round(
                total_memory / (1024 ** 2),
                2,
            ),
            "memory_gib": round(
                total_memory / (1024 ** 3),
                3,
            ),
            "measurement": "summed_working_set",
        }

    def get_top_memory_processes(
        self,
        limit: int = 5,
    ) -> list[dict]:

        if not 1 <= limit <= 20:

            raise ValueError(
                "Limit must be between 1 and 20."
            )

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