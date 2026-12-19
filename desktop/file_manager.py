import ctypes
import os
import shutil
import subprocess
import time
from pathlib import Path
from threading import Event, local
from typing import Optional

from desktop.file_discovery import FileIdentity, FileLocationDiscovery
from desktop.file_search import FileEntry, FileSearchEngine


class FileManager:
    """Safe, validated Windows file & folder operations with zero permanent deletion."""

    # Active/script/macro/installer extensions blocked from automatic default opening.
    BLOCKED_ACTIVE_EXTENSIONS = frozenset({
        ".exe", ".msi", ".msp", ".msix", ".appx",
        ".bat", ".cmd", ".ps1", ".psm1", ".vbs", ".vbe",
        ".js", ".jse", ".wsf", ".wsh", ".hta",
        ".scr", ".com", ".pif", ".reg", ".lnk", ".url",
        ".docm", ".xlsm", ".pptm", ".dotm", ".xltm",
        ".cpl", ".msc", ".dll", ".sys",
    })

    # Copy operations above these thresholds require user confirmation.
    LARGE_COPY_BYTES = 100 * 1024 * 1024  # 100 MiB
    LARGE_COPY_ITEMS = 500
    MAX_DIR_STAT_ENTRIES = 10000
    MAX_DIR_STAT_SECONDS = 2.0

    def __init__(
        self,
        discovery: Optional[FileLocationDiscovery] = None,
        search_engine: Optional[FileSearchEngine] = None,
        app_discovery=None,
        app_matcher=None,
    ):
        self.discovery = discovery or FileLocationDiscovery()
        self.search_engine = search_engine or FileSearchEngine(discovery=self.discovery)
        self.app_discovery = app_discovery
        self.app_matcher = app_matcher
        self._cancel_local = local()

    def set_search_cancel_event(self, cancel_event: Optional[Event]) -> None:
        self._cancel_local.event = cancel_event

    def _effective_cancel(self, explicit: Optional[Event]) -> Optional[Event]:
        return explicit if explicit is not None else getattr(self._cancel_local, "event", None)

    @staticmethod
    def _disk_size_windows(path: Path) -> Optional[int]:
        """Query allocated/compressed physical file size when supported on Windows."""
        try:
            high = ctypes.c_ulong(0)
            low = ctypes.windll.kernel32.GetCompressedFileSizeW(str(path), ctypes.byref(high))
            if low == 0xFFFFFFFF:
                err = ctypes.windll.kernel32.GetLastError()
                if err != 0:
                    return None
            return (int(high.value) << 32) | int(low)
        except Exception:
            return None

    @staticmethod
    def _identities_match(actual: FileIdentity, expected: Optional[dict]) -> bool:
        if not expected:
            return True
        if expected.get("st_dev") is not None and actual.st_dev != int(expected["st_dev"]):
            return False
        if expected.get("st_ino") is not None and actual.st_ino != int(expected["st_ino"]):
            return False
        if expected.get("st_mtime_ns") is not None and actual.st_mtime_ns != int(expected["st_mtime_ns"]):
            return False
        if expected.get("canonical_path"):
            if os.path.normcase(actual.canonical_path) != os.path.normcase(str(expected["canonical_path"])):
                return False
        return True

    def _resolve_parent_dir(
        self,
        parent_path: Optional[str] = None,
        location: Optional[str] = None,
    ) -> tuple[Optional[Path], Optional[dict]]:
        if parent_path:
            unsafe, reason = self.discovery.has_unsafe_path_syntax(parent_path)
            if unsafe:
                return None, {"status": "invalid_path", "message": reason}
            p = Path(parent_path)
            if not p.exists() or not p.is_dir():
                return None, {"status": "folder_not_found", "location": parent_path}
            if self.discovery.is_reparse_or_symlink(p):
                return None, {"status": "unsafe_target", "message": "Symlinks and junctions are not permitted."}
            return p, None

        if location:
            drive_ref = self.discovery.parse_drive_reference(location)
            named = self.discovery.resolve_named_location(location)
            if named is not None and named.exists() and named.is_dir():
                return named, None
            if drive_ref is not None:
                letter, _ = drive_ref
                avail = [str(d) for d in self.discovery.get_local_fixed_drives()]
                return None, {
                    "status": "drive_not_found",
                    "drive": f"{letter}:",
                    "available_drives": avail,
                    "message": f"Drive {letter}: is not available.",
                }
            unsafe, reason = self.discovery.has_unsafe_path_syntax(location)
            if not unsafe:
                direct = Path(location)
                if direct.exists() and direct.is_dir():
                    return direct, None
            return None, {"status": "folder_not_found", "location": location}

        return None, {"status": "clarification_required", "message": "Please specify the target folder."}

    def resolve_known_folder(self, location: str) -> dict:
        if not location or not location.strip():
            return {"status": "invalid_request", "message": "Folder name is required."}
        resolved = self.discovery.resolve_named_location(location)
        if resolved is None:
            return {"status": "folder_not_found", "location": location}
        return {
            "status": "found",
            "location": location,
            "name": resolved.name,
            "path": str(resolved),
            "exists": resolved.exists(),
        }

    def search_files(
        self,
        query: str = "",
        location: Optional[str] = None,
        explicit_path: Optional[str] = None,
        extensions: Optional[list[str]] = None,
        file_category: Optional[str] = None,
        item_type: str = "any",
        modified_after_ts: Optional[float] = None,
        sort_by: str = "relevance",
        cancel_event: Optional[Event] = None,
    ) -> dict:
        res = self.search_engine.search(
            query=query,
            location=location,
            explicit_path=explicit_path,
            extensions=extensions,
            file_category=file_category,
            item_type=item_type,
            modified_after_ts=modified_after_ts,
            sort_by=sort_by,
            cancel_event=self._effective_cancel(cancel_event),
        )
        return {
            "status": res.status,
            "query": res.query,
            "location": location or "",
            "sort_by": sort_by,
            "item_type": item_type,
            "count": len(res.entries),
            "partial": res.partial,
            "partial_reasons": res.partial_reasons,
            "from_cache": res.from_cache,
            "exact_match": res.exact_match,
            "elapsed_ms": res.elapsed_ms,
            "searched_locations": res.searched_locations,
            "entries": [entry.to_snapshot() for entry in res.entries],
        }

    def list_directory(
        self,
        path: Optional[str] = None,
        location: Optional[str] = None,
        item_type: str = "any",
        extensions: Optional[list[str]] = None,
        file_category: Optional[str] = None,
        sort_by: str = "name",
        max_entries: int = 25,
    ) -> dict:
        target, err = self._resolve_parent_dir(parent_path=path, location=location)
        if err is not None:
            return err
        assert target is not None

        if item_type not in ("any", "file", "folder"):
            item_type = "any"
        ext_set = self.search_engine._normalize_extensions(extensions, file_category)

        entries: list[dict] = []
        partial = False
        try:
            with os.scandir(target) as scanner:
                for entry in scanner:
                    try:
                        is_dir = entry.is_dir(follow_symlinks=False)
                        if item_type == "folder" and not is_dir:
                            continue
                        if item_type == "file" and is_dir:
                            continue
                        ext = "" if is_dir else Path(entry.name).suffix.lower()
                        if ext_set and (is_dir or ext not in ext_set):
                            continue
                        st = entry.stat(follow_symlinks=False)
                        entries.append({
                            "name": entry.name,
                            "path": entry.path,
                            "is_dir": is_dir,
                            "size_bytes": 0 if is_dir else int(st.st_size),
                            "modified_ts": float(st.st_mtime),
                            "extension": ext,
                        })
                    except OSError:
                        partial = True
        except PermissionError:
            return {"status": "permission_denied", "path": str(target)}
        except OSError as error:
            return {"status": "failed", "path": str(target), "message": str(error)}

        if sort_by == "latest":
            entries.sort(key=lambda e: (-e["modified_ts"], e["name"].casefold()))
        else:
            entries.sort(key=lambda e: (not e["is_dir"], e["name"].casefold()))

        total_count = len(entries)
        if total_count > max_entries:
            entries = entries[:max_entries]
            partial = True

        return {
            "status": "listed",
            "name": target.name or str(target),
            "location": location or str(target),
            "path": str(target),
            "item_type": item_type,
            "file_category": file_category or "",
            "total_count": total_count,
            "returned_count": len(entries),
            "partial": partial,
            "entries": entries,
        }

    def get_file_info(
        self,
        target_path: Optional[str] = None,
        location: Optional[str] = None,
        cancel_event: Optional[Event] = None,
    ) -> dict:
        resolved: Optional[Path] = None
        if target_path:
            unsafe, reason = self.discovery.has_unsafe_path_syntax(target_path)
            if unsafe:
                return {"status": "invalid_path", "message": reason}
            resolved = Path(target_path)
        elif location:
            resolved = self.discovery.resolve_named_location(location)

        if resolved is None or not resolved.exists():
            return {"status": "not_found", "path": target_path or location or ""}

        if self.discovery.is_reparse_or_symlink(resolved):
            return {"status": "unsafe_target", "name": resolved.name, "message": "Symbolic links and junctions are skipped."}

        if not resolved.is_dir():
            try:
                st = os.lstat(resolved)
            except OSError as error:
                return {"status": "failed", "name": resolved.name, "message": str(error)}
            disk_bytes = self._disk_size_windows(resolved)
            return {
                "status": "info",
                "name": resolved.name,
                "path": str(resolved),
                "is_dir": False,
                "extension": resolved.suffix.lower() or "file",
                "parent_name": resolved.parent.name,
                "size_bytes": int(st.st_size),
                "disk_size_bytes": disk_bytes,
                "modified_ts": float(st.st_mtime),
                "partial": False,
            }

        # Bounded, non-symlink-following folder size & count calculation.
        logical_bytes = 0
        file_count = 0
        dir_count = 0
        visited = 0
        partial = False
        deadline = time.monotonic() + self.MAX_DIR_STAT_SECONDS
        stack: list[Path] = [resolved]

        cancel_ev = self._effective_cancel(cancel_event)
        while stack:
            if cancel_ev is not None and cancel_ev.is_set():
                return {"status": "canceled", "name": resolved.name, "path": str(resolved)}
            if time.monotonic() >= deadline:
                partial = True
                break
            cur = stack.pop()
            try:
                with os.scandir(cur) as scanner:
                    for entry in scanner:
                        if cancel_ev is not None and cancel_ev.is_set():
                            return {"status": "canceled", "name": resolved.name, "path": str(resolved)}
                        visited += 1
                        if visited > self.MAX_DIR_STAT_ENTRIES or time.monotonic() >= deadline:
                            partial = True
                            break
                        try:
                            if entry.is_symlink() or self.discovery.is_reparse_or_symlink(Path(entry.path)):
                                partial = True
                                continue
                            if entry.is_dir(follow_symlinks=False):
                                dir_count += 1
                                stack.append(Path(entry.path))
                            else:
                                st = entry.stat(follow_symlinks=False)
                                file_count += 1
                                logical_bytes += int(st.st_size)
                        except OSError:
                            partial = True
                if partial:
                    break
            except (PermissionError, OSError):
                partial = True

        try:
            dir_mtime = float(os.lstat(resolved).st_mtime)
        except OSError:
            dir_mtime = 0.0

        return {
            "status": "info",
            "name": resolved.name,
            "path": str(resolved),
            "is_dir": True,
            "extension": "folder",
            "parent_name": resolved.parent.name,
            "size_bytes": logical_bytes,
            "disk_size_bytes": None,
            "file_count": file_count,
            "folder_count": dir_count,
            "modified_ts": dir_mtime,
            "partial": partial,
        }

    def open_item(
        self,
        target_path: Optional[str] = None,
        location: Optional[str] = None,
        query: Optional[str] = None,
        extensions: Optional[list[str]] = None,
        file_category: Optional[str] = None,
        item_type: str = "any",
        sort_by: str = "relevance",
        containing_folder: bool = False,
    ) -> dict:
        resolved: Optional[Path] = None
        if target_path:
            unsafe, reason = self.discovery.has_unsafe_path_syntax(target_path)
            if unsafe:
                return {"status": "invalid_path", "message": reason}
            resolved = Path(target_path)
        elif location and query and item_type == "folder":
            resolved, err = self.discovery.resolve_subfolder(query, location)
            if err is not None:
                return err
        elif location and not query and not file_category and not extensions:
            drive_ref = self.discovery.parse_drive_reference(location)
            resolved = self.discovery.resolve_named_location(location)
            if resolved is None:
                if drive_ref is not None:
                    letter, _ = drive_ref
                    return {
                        "status": "drive_not_found",
                        "drive": f"{letter}:",
                        "available_drives": [str(d) for d in self.discovery.get_local_fixed_drives()],
                    }
                return {"status": "folder_not_found", "location": location}
        elif query is not None or file_category or extensions:
            search_res = self.search_engine.search(
                query=query or "",
                location=location,
                extensions=extensions,
                file_category=file_category,
                item_type=item_type,
                sort_by=sort_by,
                cancel_event=self._effective_cancel(None),
            )
            if search_res.status in ("not_found", "partial_not_found", "canceled"):
                return {
                    "status": search_res.status,
                    "query": query or file_category or location or "",
                    "partial": search_res.partial,
                    "searched_locations": search_res.searched_locations,
                }
            if len(search_res.entries) > 1 and sort_by != "latest" and not search_res.exact_match:
                return {
                    "status": "clarification_required",
                    "query": query or file_category or "",
                    "entries": [e.to_snapshot() for e in search_res.entries],
                }
            top = search_res.entries[0]
            if not top.is_dir and top.score < 0.78 and sort_by != "latest" and (query or "").strip():
                # Conservative rule: do not auto-open fuzzy-only matches.
                return {
                    "status": "clarification_required",
                    "query": query or "",
                    "entries": [top.to_snapshot()],
                }
            resolved = Path(top.path)

        if resolved is None or not resolved.exists():
            return {"status": "not_found", "path": target_path or query or location or ""}

        if self.discovery.is_reparse_or_symlink(resolved):
            return {"status": "unsafe_target", "name": resolved.name, "message": "Symlinks and junctions are blocked."}

        if containing_folder:
            parent = resolved.parent if not resolved.is_dir() else resolved
            try:
                os.startfile(str(parent))
                return {"status": "opened_folder", "name": parent.name, "path": str(parent)}
            except OSError as error:
                return {"status": "open_failed", "name": parent.name, "message": str(error)}

        if not resolved.is_dir() and resolved.suffix.lower() in self.BLOCKED_ACTIVE_EXTENSIONS:
            return {
                "status": "unsafe_file_type",
                "name": resolved.name,
                "extension": resolved.suffix.lower(),
                "message": "Executable, script, installer, or macro files cannot be opened through ordinary file opening.",
            }

        try:
            os.startfile(str(resolved))
        except OSError as error:
            winerror = getattr(error, "winerror", None)
            if winerror == 1223:
                return {"status": "launch_cancelled", "name": resolved.name}
            if winerror == 5:
                return {"status": "permission_denied", "name": resolved.name}
            return {"status": "open_failed", "name": resolved.name, "message": str(error)}

        return {
            "status": "opened_folder" if resolved.is_dir() else "opened_file",
            "name": resolved.name or str(resolved),
            "path": str(resolved),
            "is_dir": resolved.is_dir(),
        }

    def reveal_in_explorer(self, target_path: str) -> dict:
        unsafe, reason = self.discovery.has_unsafe_path_syntax(target_path)
        if unsafe:
            return {"status": "invalid_path", "message": reason}
        resolved = Path(target_path)
        if not resolved.exists():
            return {"status": "not_found", "path": target_path}
        try:
            subprocess.Popen(["explorer.exe", f"/select,{resolved}"])
            return {"status": "revealed", "name": resolved.name, "path": str(resolved)}
        except OSError as error:
            return {"status": "open_failed", "name": resolved.name, "message": str(error)}

    def open_in_editor(
        self,
        editor_name: str,
        target_path: Optional[str] = None,
        location: Optional[str] = None,
    ) -> dict:
        if not editor_name.strip():
            return {"status": "invalid_request", "message": "Editor name is required."}

        resolved: Optional[Path] = None
        if target_path:
            unsafe, reason = self.discovery.has_unsafe_path_syntax(target_path)
            if unsafe:
                return {"status": "invalid_path", "message": reason}
            resolved = Path(target_path)
        elif location:
            resolved = self.discovery.resolve_named_location(location)
            if resolved is None:
                search_res = self.search_engine.search(
                    query=location,
                    item_type="folder",
                    cancel_event=self._effective_cancel(None),
                )
                if search_res.entries:
                    if len(search_res.entries) == 1 or search_res.exact_match:
                        resolved = Path(search_res.entries[0].path)
                    else:
                        return {
                            "status": "clarification_required",
                            "query": location,
                            "entries": [e.to_snapshot() for e in search_res.entries],
                        }

        if resolved is None or not resolved.exists():
            return {"status": "folder_not_found", "location": target_path or location or ""}

        if self.discovery.is_reparse_or_symlink(resolved):
            return {"status": "unsafe_target", "name": resolved.name, "message": "Symlinks and junctions are blocked."}

        if self.app_discovery is None or self.app_matcher is None:
            return {"status": "editor_unavailable", "editor": editor_name}

        apps = self.app_discovery.discover()
        invalid_apps = (
            self.app_discovery.get_invalid_applications()
            if hasattr(self.app_discovery, "get_invalid_applications")
            else []
        )
        match = self.app_matcher.match(editor_name, apps, invalid_applications=invalid_apps)
        app = match.application if match.status == "matched" else None
        if app is None and match.status == "suggestion" and len(match.alternatives) == 1:
            alt_name = match.alternatives[0].casefold()
            app = next((a for a in apps if a.name.casefold() == alt_name), None)
        if app is None:
            return {"status": "editor_not_found", "editor": editor_name}
        exe_or_launch = app.executable_path or app.launch_path
        if not exe_or_launch or not Path(exe_or_launch).exists():
            return {"status": "editor_not_found", "editor": app.name}

        # Never use shell=True; pass executable and validated target path as separate list items.
        try:
            ext_lower = Path(exe_or_launch).suffix.lower()
            if ext_lower == ".exe":
                subprocess.Popen([exe_or_launch, str(resolved)], shell=False)
            elif ext_lower == ".lnk" and app.executable_path and Path(app.executable_path).exists():
                subprocess.Popen([app.executable_path, str(resolved)], shell=False)
            else:
                return {"status": "editor_unavailable", "editor": app.name}
        except OSError as error:
            return {"status": "open_failed", "editor": app.name, "name": resolved.name, "message": str(error)}

        return {
            "status": "opened_in_editor",
            "editor": app.name,
            "name": resolved.name,
            "path": str(resolved),
        }

    def create_folder(
        self,
        folder_name: str = "",
        parent_path: Optional[str] = None,
        location: Optional[str] = None,
        use_default_name: bool = False,
    ) -> dict:
        if not use_default_name:
            valid, reason = self.discovery.validate_safe_filename(folder_name)
            if not valid:
                return {"status": "invalid_name", "name": folder_name, "message": reason}

        parent, err = self._resolve_parent_dir(parent_path=parent_path, location=location)
        if err is not None:
            return err
        assert parent is not None

        protected_parent, prot_reason = self.discovery.is_protected_path(parent)
        # Allow Desktop/Documents/Downloads/project roots AND explicit non-system local data drive roots (e.g. D:\);
        # preserve protection for Windows SystemDrive root (C:\), Windows/Program Files, and FRIDAY app dir.
        known = self.discovery.get_known_folders()
        allowed_roots = {
            os.path.normcase(str(known[k]))
            for k in ("desktop", "documents", "downloads", "pictures", "videos", "music")
            if k in known and known[k] is not None
        }
        sys_drive = os.environ.get("SystemDrive", "C:").rstrip("\\/").upper() + "\\"
        is_nonsys_drive_root = (
            parent in self.discovery.get_local_fixed_drives()
            and os.path.normcase(str(parent)) != os.path.normcase(sys_drive)
        )
        parent_norm = os.path.normcase(str(parent))
        if protected_parent and parent_norm not in allowed_roots and not is_nonsys_drive_root:
            return {"status": "protected_path", "message": prot_reason}

        if use_default_name:
            target = None
            for idx in range(1, 101):
                candidate_name = "New Folder" if idx == 1 else f"New Folder ({idx})"
                candidate = parent / candidate_name
                if candidate.exists():
                    continue
                try:
                    candidate.mkdir(parents=False, exist_ok=False)
                    target = candidate
                    break
                except FileExistsError:
                    continue
                except PermissionError:
                    return {"status": "permission_denied", "name": candidate_name}
                except OSError as error:
                    return {"status": "failed", "name": candidate_name, "message": str(error)}
            if target is None:
                return {"status": "failed", "name": "New Folder", "message": "Could not allocate a unique default folder name."}
        else:
            target = parent / folder_name.strip()
            if target.exists():
                return {"status": "already_exists", "name": target.name, "path": str(target), "is_dir": True}
            try:
                target.mkdir(parents=False, exist_ok=False)
            except FileExistsError:
                return {"status": "already_exists", "name": target.name, "path": str(target), "is_dir": True}
            except PermissionError:
                return {"status": "permission_denied", "name": target.name}
            except OSError as error:
                return {"status": "failed", "name": target.name, "message": str(error)}

        self.search_engine.invalidate_cache()
        return {
            "status": "created_folder",
            "name": target.name,
            "path": str(target),
            "parent_name": parent.name,
        }

    def create_empty_file(
        self,
        file_name: str,
        parent_path: Optional[str] = None,
        location: Optional[str] = None,
    ) -> dict:
        valid, reason = self.discovery.validate_safe_filename(file_name)
        if not valid:
            return {"status": "invalid_name", "name": file_name, "message": reason}

        parent, err = self._resolve_parent_dir(parent_path=parent_path, location=location)
        if err is not None:
            return err
        assert parent is not None

        protected_parent, prot_reason = self.discovery.is_protected_path(parent)
        known = self.discovery.get_known_folders()
        allowed_roots = {
            os.path.normcase(str(known[k]))
            for k in ("desktop", "documents", "downloads", "pictures", "videos", "music")
            if k in known and known[k] is not None
        }
        sys_drive = os.environ.get("SystemDrive", "C:").rstrip("\\/").upper() + "\\"
        is_nonsys_drive_root = (
            parent in self.discovery.get_local_fixed_drives()
            and os.path.normcase(str(parent)) != os.path.normcase(sys_drive)
        )
        if protected_parent and os.path.normcase(str(parent)) not in allowed_roots and not is_nonsys_drive_root:
            return {"status": "protected_path", "message": prot_reason}

        target = parent / file_name.strip()
        if target.exists():
            return {"status": "already_exists", "name": target.name, "path": str(target), "is_dir": False}

        try:
            target.touch(exist_ok=False)
        except FileExistsError:
            return {"status": "already_exists", "name": target.name, "path": str(target), "is_dir": False}
        except PermissionError:
            return {"status": "permission_denied", "name": target.name}
        except OSError as error:
            return {"status": "failed", "name": target.name, "message": str(error)}

        self.search_engine.invalidate_cache()
        return {
            "status": "created_file",
            "name": target.name,
            "path": str(target),
            "parent_name": parent.name,
        }

    def copy_item(
        self,
        source_path: str,
        destination_dir: Optional[str] = None,
        destination_location: Optional[str] = None,
        new_name: Optional[str] = None,
    ) -> dict:
        unsafe, reason = self.discovery.has_unsafe_path_syntax(source_path)
        if unsafe:
            return {"status": "invalid_path", "message": reason}
        src = Path(source_path)
        if not src.exists():
            return {"status": "not_found", "path": source_path}
        if self.discovery.is_reparse_or_symlink(src):
            return {"status": "unsafe_target", "name": src.name, "message": "Symlinks and junctions cannot be copied automatically."}

        dest_dir, err = self._resolve_parent_dir(
            parent_path=destination_dir,
            location=destination_location,
        )
        if err is not None:
            return err
        assert dest_dir is not None

        protected_dest, prot_reason = self.discovery.is_protected_path(dest_dir)
        known = self.discovery.get_known_folders()
        allowed_roots = {
            os.path.normcase(str(known[k]))
            for k in ("desktop", "documents", "downloads", "pictures", "videos", "music")
            if k in known and known[k] is not None
        }
        if protected_dest and os.path.normcase(str(dest_dir)) not in allowed_roots:
            return {"status": "protected_path", "message": prot_reason}

        target_name = (new_name or src.name).strip()
        valid, name_reason = self.discovery.validate_safe_filename(target_name)
        if not valid:
            return {"status": "invalid_name", "name": target_name, "message": name_reason}

        dest = dest_dir / target_name
        if src.is_dir():
            try:
                src_resolved = src.resolve()
                dest_resolved = dest.resolve()
                if dest_resolved == src_resolved or src_resolved in dest_resolved.parents:
                    return {"status": "invalid_operation", "message": "Cannot copy a folder into itself."}
            except OSError:
                return {"status": "invalid_path"}

        if dest.exists():
            return {
                "status": "destination_conflict",
                "name": target_name,
                "destination_path": str(dest),
                "message": "Destination already exists; overwriting is disabled.",
            }

        # Check size guard so huge directory/file copies require confirmation instead of blocking blindly.
        info = self.get_file_info(target_path=str(src))
        if info.get("status") == "info":
            size_b = int(info.get("size_bytes") or 0)
            items = int(info.get("file_count") or 1) + int(info.get("folder_count") or 0)
            if size_b > self.LARGE_COPY_BYTES or items > self.LARGE_COPY_ITEMS:
                return {
                    "status": "confirmation_required",
                    "reason": "large_copy",
                    "name": src.name,
                    "size_bytes": size_b,
                    "destination_name": dest_dir.name,
                }

        try:
            if src.is_dir():
                def _ignore_reparse(dir_str: str, names: list[str]) -> list[str]:
                    ignored = []
                    for n in names:
                        if self.discovery.is_reparse_or_symlink(Path(dir_str) / n):
                            ignored.append(n)
                    return ignored

                shutil.copytree(src, dest, symlinks=False, ignore=_ignore_reparse)
            else:
                shutil.copy2(src, dest)
        except PermissionError:
            return {"status": "permission_denied", "name": src.name}
        except OSError as error:
            return {"status": "failed", "name": src.name, "message": str(error)}

        if not dest.exists():
            return {"status": "failed", "name": src.name, "message": "Copy verification failed."}

        self.search_engine.invalidate_cache()
        return {
            "status": "copied",
            "name": src.name,
            "source_path": str(src),
            "destination_path": str(dest),
            "destination_name": dest_dir.name,
            "is_dir": src.is_dir(),
        }

    def prepare_move_item(
        self,
        source_path: str,
        destination_dir: Optional[str] = None,
        destination_location: Optional[str] = None,
    ) -> dict:
        unsafe, reason = self.discovery.has_unsafe_path_syntax(source_path)
        if unsafe:
            return {"status": "invalid_path", "message": reason}
        src = Path(source_path)
        if not src.exists():
            return {"status": "not_found", "path": source_path}
        if self.discovery.is_reparse_or_symlink(src):
            return {"status": "unsafe_target", "name": src.name, "message": "Symlinks and junctions cannot be moved."}

        prot_src, prot_src_reason = self.discovery.is_protected_path(src)
        if prot_src:
            return {"status": "protected_path", "name": src.name, "message": prot_src_reason}

        dest_dir, err = self._resolve_parent_dir(
            parent_path=destination_dir,
            location=destination_location,
        )
        if err is not None:
            return err
        assert dest_dir is not None

        prot_dest, prot_dest_reason = self.discovery.is_protected_path(dest_dir)
        known = self.discovery.get_known_folders()
        allowed_roots = {
            os.path.normcase(str(known[k]))
            for k in ("desktop", "documents", "downloads", "pictures", "videos", "music")
            if k in known and known[k] is not None
        }
        if prot_dest and os.path.normcase(str(dest_dir)) not in allowed_roots:
            return {"status": "protected_path", "name": dest_dir.name, "message": prot_dest_reason}

        dest = dest_dir / src.name
        if src.is_dir():
            try:
                if dest.resolve() == src.resolve() or src.resolve() in dest.resolve().parents:
                    return {"status": "invalid_operation", "message": "Cannot move a folder into itself."}
            except OSError:
                return {"status": "invalid_path"}

        if dest.exists():
            return {
                "status": "destination_conflict",
                "name": src.name,
                "destination_path": str(dest),
                "message": "A file or folder with that name already exists at the destination.",
            }

        ident = self.discovery.get_file_identity(src)
        if ident is None:
            return {"status": "not_found", "path": source_path}

        return {
            "status": "confirmation_required",
            "operation": "move",
            "name": src.name,
            "source_path": str(src),
            "destination_path": str(dest),
            "source_parent_name": src.parent.name,
            "destination_name": dest_dir.name,
            "is_dir": src.is_dir(),
            "identity": {
                "canonical_path": ident.canonical_path,
                "st_dev": ident.st_dev,
                "st_ino": ident.st_ino,
                "st_size": ident.st_size,
                "st_mtime_ns": ident.st_mtime_ns,
            },
        }

    def move_item(
        self,
        source_path: str,
        destination_path: str,
        expected_identity: Optional[dict] = None,
    ) -> dict:
        src = Path(source_path)
        dest = Path(destination_path)

        if not src.exists():
            return {"status": "not_found", "path": source_path}
        if self.discovery.is_reparse_or_symlink(src):
            return {"status": "unsafe_target", "name": src.name}
        prot_src, prot_reason = self.discovery.is_protected_path(src)
        if prot_src:
            return {"status": "protected_path", "name": src.name, "message": prot_reason}

        ident = self.discovery.get_file_identity(src)
        if ident is None or not self._identities_match(ident, expected_identity):
            return {"status": "identity_changed", "name": src.name}

        if dest.exists():
            return {"status": "destination_conflict", "name": src.name, "destination_path": str(dest)}

        try:
            shutil.move(str(src), str(dest))
        except PermissionError:
            return {"status": "permission_denied", "name": src.name}
        except OSError as error:
            return {"status": "failed", "name": src.name, "message": str(error)}

        if not dest.exists() or src.exists():
            return {"status": "failed", "name": src.name, "message": "Move verification failed."}

        self.search_engine.invalidate_cache()
        return {
            "status": "moved",
            "name": src.name,
            "source_path": str(src),
            "destination_path": str(dest),
            "destination_name": dest.parent.name,
            "is_dir": dest.is_dir(),
        }

    def prepare_rename_item(self, source_path: str, new_name: str) -> dict:
        unsafe, reason = self.discovery.has_unsafe_path_syntax(source_path)
        if unsafe:
            return {"status": "invalid_path", "message": reason}
        valid, name_reason = self.discovery.validate_safe_filename(new_name)
        if not valid:
            return {"status": "invalid_name", "name": new_name, "message": name_reason}

        src = Path(source_path)
        if not src.exists():
            return {"status": "not_found", "path": source_path}
        if self.discovery.is_reparse_or_symlink(src):
            return {"status": "unsafe_target", "name": src.name}

        prot_src, prot_reason = self.discovery.is_protected_path(src)
        if prot_src:
            return {"status": "protected_path", "name": src.name, "message": prot_reason}

        dest = src.parent / new_name.strip()
        if dest.exists():
            return {
                "status": "destination_conflict",
                "name": dest.name,
                "destination_path": str(dest),
            }

        ident = self.discovery.get_file_identity(src)
        if ident is None:
            return {"status": "not_found", "path": source_path}

        return {
            "status": "confirmation_required",
            "operation": "rename",
            "name": src.name,
            "new_name": dest.name,
            "source_path": str(src),
            "destination_path": str(dest),
            "is_dir": src.is_dir(),
            "identity": {
                "canonical_path": ident.canonical_path,
                "st_dev": ident.st_dev,
                "st_ino": ident.st_ino,
                "st_size": ident.st_size,
                "st_mtime_ns": ident.st_mtime_ns,
            },
        }

    def rename_item(
        self,
        source_path: str,
        destination_path: str,
        expected_identity: Optional[dict] = None,
    ) -> dict:
        src = Path(source_path)
        dest = Path(destination_path)

        if not src.exists():
            return {"status": "not_found", "path": source_path}
        if self.discovery.is_reparse_or_symlink(src):
            return {"status": "unsafe_target", "name": src.name}
        prot_src, prot_reason = self.discovery.is_protected_path(src)
        if prot_src:
            return {"status": "protected_path", "name": src.name, "message": prot_reason}

        ident = self.discovery.get_file_identity(src)
        if ident is None or not self._identities_match(ident, expected_identity):
            return {"status": "identity_changed", "name": src.name}

        if dest.exists():
            return {"status": "destination_conflict", "name": dest.name, "destination_path": str(dest)}

        try:
            src.rename(dest)
        except PermissionError:
            return {"status": "permission_denied", "name": src.name}
        except OSError as error:
            return {"status": "failed", "name": src.name, "message": str(error)}

        if not dest.exists() or src.exists():
            return {"status": "failed", "name": src.name, "message": "Rename verification failed."}

        self.search_engine.invalidate_cache()
        return {
            "status": "renamed",
            "name": src.name,
            "new_name": dest.name,
            "source_path": str(src),
            "destination_path": str(dest),
            "is_dir": dest.is_dir(),
        }

    def prepare_recycle_item(self, source_path: str) -> dict:
        unsafe, reason = self.discovery.has_unsafe_path_syntax(source_path)
        if unsafe:
            return {"status": "invalid_path", "message": reason}

        src = Path(source_path)
        if not src.exists():
            return {"status": "not_found", "path": source_path}
        if self.discovery.is_reparse_or_symlink(src):
            return {
                "status": "unsafe_target",
                "name": src.name,
                "message": "Symbolic links and junctions cannot be recycled through this command.",
            }

        prot, prot_reason = self.discovery.is_protected_path(src)
        if prot:
            return {"status": "protected_path", "name": src.name, "message": prot_reason}

        ident = self.discovery.get_file_identity(src)
        if ident is None:
            return {"status": "not_found", "path": source_path}

        return {
            "status": "confirmation_required",
            "operation": "recycle",
            "name": src.name,
            "source_path": str(src),
            "parent_name": src.parent.name,
            "is_dir": src.is_dir(),
            "identity": {
                "canonical_path": ident.canonical_path,
                "st_dev": ident.st_dev,
                "st_ino": ident.st_ino,
                "st_size": ident.st_size,
                "st_mtime_ns": ident.st_mtime_ns,
            },
        }

    def recycle_item(
        self,
        source_path: str,
        expected_identity: Optional[dict] = None,
    ) -> dict:
        """Move a validated file or folder to the Windows Recycle Bin (never permanent delete)."""
        unsafe, reason = self.discovery.has_unsafe_path_syntax(source_path)
        if unsafe:
            return {"status": "invalid_path", "message": reason}

        src = Path(source_path)
        if not src.exists():
            return {"status": "not_found", "path": source_path}
        if self.discovery.is_reparse_or_symlink(src):
            return {"status": "unsafe_target", "name": src.name}

        prot, prot_reason = self.discovery.is_protected_path(src)
        if prot:
            return {"status": "protected_path", "name": src.name, "message": prot_reason}

        ident = self.discovery.get_file_identity(src)
        if ident is None or not self._identities_match(ident, expected_identity):
            return {"status": "identity_changed", "name": src.name}

        try:
            from win32com.shell import shell, shellcon

            flags = (
                shellcon.FOF_ALLOWUNDO
                | shellcon.FOF_NOCONFIRMATION
                | shellcon.FOF_NOERRORUI
                | shellcon.FOF_SILENT
            )
            result_code, aborted = shell.SHFileOperation(
                (0, shellcon.FO_DELETE, str(src), None, flags, None, None)
            )
        except Exception as error:
            return {
                "status": "recycle_failed",
                "name": src.name,
                "message": f"Recycle Bin operation unavailable: {error}",
            }

        if aborted:
            return {"status": "recycle_cancelled", "name": src.name}

        if result_code != 0:
            return {"status": "recycle_failed", "name": src.name, "error_code": result_code}

        if src.exists():
            return {
                "status": "recycle_unconfirmed",
                "name": src.name,
                "message": "Recycle Bin reported completion, though the item still appears on disk.",
            }

        self.search_engine.invalidate_cache()
        return {
            "status": "recycled",
            "name": src.name,
            "source_path": str(src),
            "parent_name": src.parent.name,
            "is_dir": ident.is_dir,
        }
