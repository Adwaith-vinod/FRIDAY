import ctypes
import os
import re
import string
import winreg
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from config.settings import BASE_DIR, DEFAULT_PROJECT_ROOTS


@dataclass(frozen=True)
class FileIdentity:
    """Canonical path plus OS filesystem identity metrics for safety revalidation."""

    canonical_path: str
    st_dev: int
    st_ino: int
    st_size: int
    st_mtime_ns: int
    is_dir: bool
    is_symlink_or_junction: bool = False


class FileLocationDiscovery:
    """Resolve Windows Known Folders, local fixed drives, project roots, and path safety."""

    _RESERVED_DEVICE_NAMES = frozenset({
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    })

    _INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

    # Folders to never traverse during ordinary searches or allow mutation/deletion on.
    _SYSTEM_DIR_NAMES = frozenset({
        "windows",
        "program files",
        "program files (x86)",
        "programdata",
        "$recycle.bin",
        "system volume information",
        "recovery",
        "perflogs",
    })

    _EXCLUDED_TRAVERSAL_DIRS = frozenset({
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        "site-packages",
        "$recycle.bin",
        "system volume information",
    })

    _KNOWN_FOLDER_SPECS: dict[str, tuple[str, tuple[str, ...]]] = {
        "desktop": ("FOLDERID_Desktop", ("Desktop",)),
        "documents": ("FOLDERID_Documents", ("Documents", "Personal")),
        "downloads": ("FOLDERID_Downloads", ("{374DE290-123F-4565-9164-39C4925E467B}", "Downloads")),
        "pictures": ("FOLDERID_Pictures", ("Pictures", "My Pictures")),
        "videos": ("FOLDERID_Videos", ("Videos", "My Video")),
        "music": ("FOLDERID_Music", ("Music", "My Music")),
    }

    _FOLDER_SYNONYMS: dict[str, str] = {
        "desktop": "desktop",
        "my desktop": "desktop",
        "desktop folder": "desktop",
        "my desktop folder": "desktop",
        "documents": "documents",
        "my documents": "documents",
        "documents folder": "documents",
        "docs": "documents",
        "downloads": "downloads",
        "my downloads": "downloads",
        "downloads folder": "downloads",
        "download": "downloads",
        "pictures": "pictures",
        "my pictures": "pictures",
        "photos": "pictures",
        "videos": "videos",
        "my videos": "videos",
        "music": "music",
        "my music": "music",
        "home": "home",
        "user home": "home",
        "home folder": "home",
        "profile": "home",
        "friday": "friday_project",
        "friday project": "friday_project",
        "my friday project": "friday_project",
        "friday folder": "friday_project",
        "projects": "projects_root",
        "project": "projects_root",
        "my projects": "projects_root",
        "projects folder": "projects_root",
        "project folder": "projects_root",
        "my project folder": "projects_root",
    }

    _FILE_ATTRIBUTE_REPARSE_POINT = 0x0400

    def __init__(
        self,
        project_roots: Optional[Iterable[Path | str]] = None,
        extra_search_roots: Optional[Iterable[Path | str]] = None,
        app_base_dir: Optional[Path] = None,
    ):
        self.app_base_dir = Path(app_base_dir or BASE_DIR).resolve()
        roots = project_roots if project_roots is not None else DEFAULT_PROJECT_ROOTS
        self._configured_project_roots: list[Path] = []
        for root in roots:
            try:
                p = Path(root)
                self._configured_project_roots.append(p)
            except (TypeError, ValueError, OSError):
                continue

        self._extra_search_roots: list[Path] = []
        for root in (extra_search_roots or ()):
            try:
                self._extra_search_roots.append(Path(root))
            except (TypeError, ValueError, OSError):
                continue

    def _query_known_folder_shell(self, key: str) -> Optional[Path]:
        """Resolve a Windows Known Folder via SHGetKnownFolderPath (handles OneDrive redirection)."""
        spec = self._KNOWN_FOLDER_SPECS.get(key)
        if not spec:
            return None
        folder_id_attr, _ = spec
        try:
            from win32com.shell import shell, shellcon

            folder_id = getattr(shellcon, folder_id_attr, None)
            if folder_id is None:
                return None
            resolved = shell.SHGetKnownFolderPath(folder_id, 0)
            if resolved:
                return Path(resolved)
        except Exception:
            return None
        return None

    def _query_known_folder_registry(self, key: str) -> Optional[Path]:
        """Fallback lookup via HKCU User Shell Folders when Shell COM is unavailable."""
        spec = self._KNOWN_FOLDER_SPECS.get(key)
        if not spec:
            return None
        _, reg_names = spec
        subkey = r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders"
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, subkey) as reg_key:
                for val_name in reg_names:
                    try:
                        raw, _ = winreg.QueryValueEx(reg_key, val_name)
                        if isinstance(raw, str) and raw.strip():
                            expanded = os.path.expandvars(raw.strip())
                            return Path(expanded)
                    except OSError:
                        continue
        except OSError:
            return None
        return None

    def get_known_folders(self) -> dict[str, Path]:
        """Return canonical mapping of logical Windows folder keys to Paths."""
        folders: dict[str, Path] = {}
        home = Path.home()
        folders["home"] = home

        for key in self._KNOWN_FOLDER_SPECS:
            resolved = self._query_known_folder_shell(key)
            if resolved is None:
                resolved = self._query_known_folder_registry(key)
            if resolved is None:
                candidate = home / key.capitalize()
                if candidate.exists():
                    resolved = candidate
                else:
                    # Also check common OneDrive redirection path safely if directly present.
                    onedrive = home / "OneDrive" / key.capitalize()
                    resolved = onedrive if onedrive.exists() else candidate
            folders[key] = resolved

        folders["friday_project"] = self.app_base_dir
        projects_parent = self.app_base_dir.parent
        if projects_parent.exists() and projects_parent != projects_parent.anchor:
            folders["projects_root"] = projects_parent
        elif self._configured_project_roots:
            folders["projects_root"] = self._configured_project_roots[-1]

        return folders

    def parse_drive_reference(self, label: str) -> Optional[tuple[str, Path]]:
        """Parse 'D drive', 'Drive D', 'D colon', or 'D:\\' safely into ('D', Path('D:\\'))."""
        if not label or not isinstance(label, str):
            return None
        cleaned = re.sub(r"\s+", " ", label.strip().strip("\"'.,?!:")).casefold()
        m = re.fullmatch(
            r"(?:the\s+)?(?:drive\s+(?P<l1>[a-z])|(?P<l2>[a-z])\s+(?:drive|colon)|(?P<l3>[a-z]):\\?)",
            cleaned,
            re.IGNORECASE,
        )
        if not m:
            return None
        letter = (m.group("l1") or m.group("l2") or m.group("l3")).upper()
        return letter, Path(f"{letter}:\\")

    def resolve_named_location(self, label: str) -> Optional[Path]:
        """Resolve a user-spoken folder or drive reference like 'Downloads', 'D drive', or 'Projects'."""
        if not label or not label.strip():
            return None

        drive_ref = self.parse_drive_reference(label)
        if drive_ref is not None:
            _, drive_path = drive_ref
            return drive_path if drive_path.exists() else None

        cleaned = re.sub(r"\s+", " ", label.strip().strip("\"'.,?!:")).casefold()
        canonical = self._FOLDER_SYNONYMS.get(cleaned, cleaned)
        known = self.get_known_folders()
        if canonical in known:
            return known[canonical]

        # Match configured project directories (exact or unique singular/plural, e.g. Project -> Projects).
        plural_variants = {cleaned}
        if not cleaned.endswith("s"):
            plural_variants.add(cleaned + "s")
        elif len(cleaned) > 1:
            plural_variants.add(cleaned[:-1])

        exact_hits: list[Path] = []
        variant_hits: list[Path] = []
        for root in self.get_project_directories():
            rcf = root.name.casefold()
            if rcf == cleaned:
                exact_hits.append(root)
            elif rcf in plural_variants:
                variant_hits.append(root)
            if root.exists():
                try:
                    for entry in os.scandir(root):
                        if entry.is_dir(follow_symlinks=False):
                            ecf = entry.name.casefold()
                            if ecf == cleaned:
                                exact_hits.append(Path(entry.path))
                            elif ecf in plural_variants:
                                variant_hits.append(Path(entry.path))
                except OSError:
                    continue

        if exact_hits:
            return exact_hits[0]
        if len(variant_hits) == 1:
            return variant_hits[0]

        # Also check immediate child folders of standard user folders (Desktop/Documents/Downloads).
        for kf_name in ("desktop", "documents", "downloads"):
            kf_path = known.get(kf_name)
            if kf_path is not None and kf_path.exists():
                try:
                    for entry in os.scandir(kf_path):
                        if entry.is_dir(follow_symlinks=False):
                            ecf = entry.name.casefold()
                            if ecf == cleaned:
                                exact_hits.append(Path(entry.path))
                            elif ecf in plural_variants:
                                variant_hits.append(Path(entry.path))
                except OSError:
                    continue

        if len(exact_hits) == 1:
            return exact_hits[0]
        if not exact_hits and len(variant_hits) == 1:
            return variant_hits[0]

        # Also check child folders of local fixed drive roots (e.g. D:\Projects when asking 'Project').
        for drv in self.get_local_fixed_drives():
            try:
                for entry in os.scandir(drv):
                    if entry.is_dir(follow_symlinks=False):
                        ecf = entry.name.casefold()
                        if ecf == cleaned:
                            exact_hits.append(Path(entry.path))
                        elif ecf in plural_variants:
                            variant_hits.append(Path(entry.path))
            except OSError:
                continue

        if len(exact_hits) == 1:
            return exact_hits[0]
        if not exact_hits and len(variant_hits) == 1:
            return variant_hits[0]

        return None

    def resolve_subfolder(
        self,
        folder_query: str,
        parent_location: str,
    ) -> tuple[Optional[Path], Optional[dict]]:
        """Resolve a subfolder inside a named drive or folder with singular/plural awareness."""
        parent = self.resolve_named_location(parent_location)
        if parent is None:
            drive_ref = self.parse_drive_reference(parent_location)
            if drive_ref is not None:
                letter, _ = drive_ref
                avail = [str(d) for d in self.get_local_fixed_drives()]
                return None, {
                    "status": "drive_not_found",
                    "drive": f"{letter}:",
                    "available_drives": avail,
                    "message": f"Drive {letter}: was not found.",
                }
            return None, {"status": "folder_not_found", "location": parent_location}

        q = re.sub(r"\s+", " ", folder_query.strip().strip("\"'.,?!:")).casefold()
        q = re.sub(r"\s+(?:folder|directory)$", "", q).strip()
        variants = {q}
        if not q.endswith("s"):
            variants.add(q + "s")
        elif len(q) > 1:
            variants.add(q[:-1])

        exact: list[Path] = []
        plural_or_partial: list[Path] = []
        try:
            with os.scandir(parent) as scanner:
                for entry in scanner:
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    ecf = entry.name.casefold()
                    if ecf == q:
                        exact.append(Path(entry.path))
                    elif ecf in variants or q in ecf:
                        plural_or_partial.append(Path(entry.path))
        except PermissionError:
            return None, {"status": "permission_denied", "path": str(parent)}
        except OSError as err:
            return None, {"status": "folder_not_found", "location": parent_location, "message": str(err)}

        if len(exact) == 1:
            return exact[0], None
        if len(exact) > 1:
            return None, {"status": "clarification_required", "candidates": [str(p) for p in exact]}
        if len(plural_or_partial) == 1:
            return plural_or_partial[0], None
        if len(plural_or_partial) > 1:
            return None, {
                "status": "clarification_required",
                "entries": [{"name": p.name, "path": str(p), "is_dir": True} for p in plural_or_partial[:5]],
            }
        return None, {"status": "folder_not_found", "location": f"{folder_query} in {parent}"}

    def get_local_fixed_drives(self) -> list[Path]:
        """Dynamically discover accessible local fixed drives (never network/removable)."""
        drives: list[Path] = []
        try:
            kernel32 = ctypes.windll.kernel32
            buf_len = 256
            buf = ctypes.create_unicode_buffer(buf_len)
            result = kernel32.GetLogicalDriveStringsW(buf_len, buf)
            if result > 0:
                raw_drives = [d for d in buf[:result].split("\x00") if d]
                for drv in raw_drives:
                    # DRIVE_FIXED == 3
                    if kernel32.GetDriveTypeW(drv) == 3:
                        p = Path(drv)
                        if p.exists():
                            drives.append(p)
                if drives:
                    return drives
        except Exception:
            pass

        # Safe fallback only over fixed letter roots if Win32 API failed.
        for letter in string.ascii_uppercase:
            candidate = Path(f"{letter}:\\")
            try:
                if candidate.exists():
                    drives.append(candidate)
            except OSError:
                continue
        return drives

    def get_project_directories(self) -> list[Path]:
        """Return deduplicated existing project search directories."""
        seen: set[str] = set()
        result: list[Path] = []
        for root in self._configured_project_roots:
            try:
                resolved = str(root.resolve())
            except OSError:
                resolved = str(root)
            norm = os.path.normcase(resolved)
            if norm not in seen and root.exists():
                seen.add(norm)
                result.append(root)
        return result

    def get_default_search_roots(self) -> list[Path]:
        """Return prioritized personal folders and configured project directories."""
        known = self.get_known_folders()
        candidates = [
            known.get("downloads"),
            known.get("documents"),
            known.get("desktop"),
            known.get("pictures"),
            known.get("videos"),
            known.get("music"),
            *self.get_project_directories(),
            *self._extra_search_roots,
        ]
        seen: set[str] = set()
        roots: list[Path] = []
        for candidate in candidates:
            if candidate is None:
                continue
            try:
                if not candidate.exists() or not candidate.is_dir():
                    continue
                norm = os.path.normcase(str(candidate.resolve()))
            except OSError:
                continue
            if norm not in seen:
                seen.add(norm)
                roots.append(candidate)
        return roots

    @classmethod
    def is_reparse_or_symlink(cls, path: Path) -> bool:
        """Detect symbolic links and Windows junctions/reparse points safely."""
        try:
            if path.is_symlink():
                return True
        except OSError:
            return True

        try:
            attrs = ctypes.windll.kernel32.GetFileAttributesW(str(path))
            if attrs != -1 and (attrs & cls._FILE_ATTRIBUTE_REPARSE_POINT):
                return True
        except Exception:
            pass

        return False

    @classmethod
    def validate_safe_filename(cls, name: str) -> tuple[bool, str]:
        """Validate a single filename or folder name against Windows naming rules."""
        if not isinstance(name, str) or not name.strip():
            return False, "Filename cannot be empty."

        raw = name.strip()
        if raw in (".", ".."):
            return False, "Relative path segments are not allowed."

        if raw != name.strip(" \t"):
            return False, "Invalid whitespace in filename."

        if raw.endswith(".") or raw.endswith(" "):
            return False, "Windows filenames cannot end with a dot or space."

        if cls._INVALID_FILENAME_CHARS_RE.search(raw):
            return False, "Filename contains invalid Windows characters."

        if "/" in raw or "\\" in raw or ":" in raw:
            return False, "Filename cannot contain path separators or drive colons."

        stem = Path(raw).stem.upper()
        if stem in cls._RESERVED_DEVICE_NAMES or raw.upper() in cls._RESERVED_DEVICE_NAMES:
            return False, f"'{raw}' is a reserved Windows device name."

        return True, ""

    @classmethod
    def has_unsafe_path_syntax(cls, raw_path: str) -> tuple[bool, str]:
        """Reject device prefixes, UNC ambiguity, alternate data streams, or '..' traversal."""
        if not raw_path or not isinstance(raw_path, str):
            return True, "Empty path."

        text = raw_path.strip()
        if text.startswith(("\\\\?\\", "\\\\.\\", "//?/", "//./")):
            return True, "Windows device paths are not allowed."

        if text.startswith(("\\\\", "//")):
            return True, "Network UNC paths are not allowed."

        # Detect Alternate Data Streams such as 'file.txt:hidden' (ignore drive colon at index 1).
        without_drive = text[2:] if len(text) >= 2 and text[1] == ":" else text
        if ":" in without_drive:
            return True, "Alternate data stream syntax is not allowed."

        normalized = text.replace("/", "\\")
        parts = [part for part in normalized.split("\\") if part]
        if ".." in parts:
            return True, "Path traversal segments are not allowed."

        return False, ""

    def is_protected_path(self, candidate: Path) -> tuple[bool, str]:
        """Block system directories, drive roots, user profile root, credentials, and FRIDAY files."""
        try:
            raw_str = str(candidate)
        except Exception:
            return True, "Invalid path."

        unsafe, reason = self.has_unsafe_path_syntax(raw_str)
        if unsafe:
            return True, reason

        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = Path(os.path.abspath(raw_str))

        norm = os.path.normcase(str(resolved))
        anchor_norm = os.path.normcase(str(resolved.anchor or ""))

        if norm == anchor_norm or any(os.path.normcase(str(d)) == norm for d in self.get_local_fixed_drives()):
            return True, "Drive roots are protected."

        known = self.get_known_folders()
        home_norm = os.path.normcase(str(known["home"].resolve())) if known["home"].exists() else os.path.normcase(str(known["home"]))
        if norm == home_norm:
            return True, "User profile root directory is protected."

        # Protect known personal folder roots themselves from being deleted as a whole root.
        for folder_key in ("desktop", "documents", "downloads", "pictures", "videos", "music"):
            folder_path = known.get(folder_key)
            if folder_path is not None:
                try:
                    folder_norm = os.path.normcase(str(folder_path.resolve()))
                except OSError:
                    folder_norm = os.path.normcase(str(folder_path))
                if norm == folder_norm:
                    return True, f"Your Windows {folder_key.capitalize()} root folder is protected."

        # Protect Windows system paths & credential directories.
        parts_lower = [part.casefold() for part in resolved.parts]
        if len(parts_lower) >= 2 and parts_lower[1] in self._SYSTEM_DIR_NAMES:
            return True, "Windows system and program directories are protected."

        sensitive_names = {".ssh", ".gnupg", ".aws", "credentials", "secrets"}
        if any(part in sensitive_names for part in parts_lower):
            return True, "Credential and key directories are protected."

        lowered_name = resolved.name.casefold()
        if lowered_name in (".env", "id_rsa", "id_ed25519") or lowered_name.endswith((".pem", ".key", ".pfx", ".kdbx")):
            return True, "Sensitive credential files are protected."

        # Protect FRIDAY's own running codebase, virtual environment, config, and models.
        app_norm = os.path.normcase(str(self.app_base_dir))
        if norm == app_norm or norm.startswith(app_norm + os.sep):
            return True, "FRIDAY's own application files are protected."

        return False, ""

    @classmethod
    def should_skip_directory(cls, dir_path: Path) -> bool:
        """Return True if a directory should be skipped during recursive traversal."""
        name = dir_path.name.casefold()
        if name in cls._EXCLUDED_TRAVERSAL_DIRS or name in cls._SYSTEM_DIR_NAMES:
            return True
        if cls.is_reparse_or_symlink(dir_path):
            return True
        return False

    @classmethod
    def get_file_identity(cls, path: Path) -> Optional[FileIdentity]:
        """Read OS-level identity without following symlinks at the leaf."""
        try:
            lstat = os.lstat(path)
            is_rep = cls.is_reparse_or_symlink(path)
            if is_rep:
                return FileIdentity(
                    canonical_path=str(path),
                    st_dev=int(getattr(lstat, "st_dev", 0)),
                    st_ino=int(getattr(lstat, "st_ino", 0)),
                    st_size=int(lstat.st_size),
                    st_mtime_ns=int(lstat.st_mtime_ns),
                    is_dir=path.is_dir(),
                    is_symlink_or_junction=True,
                )
            canonical = str(path.resolve())
            return FileIdentity(
                canonical_path=canonical,
                st_dev=int(getattr(lstat, "st_dev", 0)),
                st_ino=int(getattr(lstat, "st_ino", 0)),
                st_size=int(lstat.st_size),
                st_mtime_ns=int(lstat.st_mtime_ns),
                is_dir=os.path.isdir(canonical),
                is_symlink_or_junction=False,
            )
        except OSError:
            return None
