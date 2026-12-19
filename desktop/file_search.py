import os
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from threading import Event, RLock
from typing import Optional

from desktop.file_discovery import FileIdentity, FileLocationDiscovery


@dataclass(frozen=True)
class FileEntry:
    """Validated metadata snapshot of a discovered file or folder."""

    name: str
    path: str
    is_dir: bool
    size_bytes: int
    modified_ts: float
    extension: str
    parent_name: str
    score: float = 0.0
    source: str = "filesystem"
    identity: Optional[FileIdentity] = None

    def to_snapshot(self) -> dict:
        return {
            "name": self.name,
            "path": self.path,
            "is_dir": self.is_dir,
            "size_bytes": self.size_bytes,
            "modified_ts": self.modified_ts,
            "extension": self.extension,
            "parent_name": self.parent_name,
            "source": self.source,
            "identity": (
                {
                    "canonical_path": self.identity.canonical_path,
                    "st_dev": self.identity.st_dev,
                    "st_ino": self.identity.st_ino,
                    "st_size": self.identity.st_size,
                    "st_mtime_ns": self.identity.st_mtime_ns,
                }
                if self.identity is not None
                else None
            ),
        }


@dataclass
class SearchResult:
    """Bounded layered file search outcome."""

    status: str  # "found" | "multiple_matches" | "not_found" | "partial_not_found" | "canceled" | "invalid_request"
    query: str
    entries: list[FileEntry] = field(default_factory=list)
    searched_locations: list[str] = field(default_factory=list)
    partial: bool = False
    partial_reasons: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.0
    from_cache: bool = False
    exact_match: bool = False


class FileSearchEngine:
    """High-performance layered file & folder search across Known Folders and project roots."""

    EXTENSION_GROUPS: dict[str, frozenset[str]] = {
        "pdf": frozenset({".pdf"}),
        "python": frozenset({".py", ".pyw"}),
        "excel": frozenset({".xlsx", ".xls", ".xlsm", ".csv"}),
        "powerpoint": frozenset({".pptx", ".ppt"}),
        "presentation": frozenset({".pptx", ".ppt"}),
        "presentations": frozenset({".pptx", ".ppt"}),
        "csv": frozenset({".csv"}),
        "word": frozenset({".docx", ".doc"}),
        "document": frozenset({".pdf", ".docx", ".doc", ".txt", ".md", ".rtf"}),
        "documents": frozenset({".pdf", ".docx", ".doc", ".txt", ".md", ".rtf"}),
        "markdown": frozenset({".md", ".markdown"}),
        "text": frozenset({".txt", ".log", ".md"}),
        "image": frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}),
        "images": frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}),
        "video": frozenset({".mp4", ".mkv", ".mov", ".avi", ".webm"}),
        "audio": frozenset({".mp3", ".wav", ".flac", ".m4a", ".aac"}),
        "zip": frozenset({".zip", ".7z", ".rar"}),
    }

    def __init__(
        self,
        discovery: Optional[FileLocationDiscovery] = None,
        cache_seconds: float = 30.0,
        default_deadline_seconds: float = 2.5,
        max_visited_entries: int = 4000,
        max_results: int = 25,
        enable_windows_search_index: bool = True,
    ):
        self.discovery = discovery or FileLocationDiscovery()
        self.cache_seconds = cache_seconds
        self.default_deadline_seconds = default_deadline_seconds
        self.max_visited_entries = max_visited_entries
        self.max_results = max_results
        self.enable_windows_search_index = enable_windows_search_index

        self._lock = RLock()
        self._cache: dict[tuple, tuple[float, SearchResult]] = {}

    def invalidate_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    @staticmethod
    def _normalize_extensions(
        extensions: Optional[list[str] | set[str] | tuple[str, ...]],
        file_category: Optional[str],
    ) -> frozenset[str]:
        exts: set[str] = set()
        for ext in (extensions or ()):
            cleaned = ext.strip().lower()
            if not cleaned:
                continue
            if not cleaned.startswith("."):
                cleaned = "." + cleaned
            exts.add(cleaned)
        if file_category:
            group = FileSearchEngine.EXTENSION_GROUPS.get(file_category.strip().lower())
            if group:
                exts.update(group)
        return frozenset(exts)

    @staticmethod
    def _score_name(
        entry_name: str,
        query: str,
        extensions: frozenset[str],
    ) -> tuple[float, bool]:
        """Compute deterministic match score and whether this is an exact/strong match."""
        q = query.strip().casefold()
        name_cf = entry_name.casefold()
        stem_cf = Path(entry_name).stem.casefold()

        if not q:
            return (1.0, False) if extensions or True else (0.0, False)

        # If query specifies an explicit file extension (e.g. Resume.pdf), enforce extension match.
        q_suffix = Path(q).suffix.lower() if re.search(r"\.[a-z0-9]{1,6}$", q) else ""
        if q_suffix and Path(entry_name).suffix.lower() != q_suffix:
            return (0.0, False)
        if q_suffix:
            q = Path(q).stem.casefold()

        if name_cf == q or stem_cf == q or (q_suffix and name_cf == query.strip().casefold()):
            return (1.0, True)

        # Normalize separators ('_', '-', spaces) so 'adwaith_resume' matches 'my resume' queries.
        q_tokens = [t for t in re.split(r"[\s_\-.]+", q) if t]
        name_norm = re.sub(r"[\s_\-.]+", " ", stem_cf).strip()
        q_norm = " ".join(q_tokens)

        if name_norm == q_norm:
            return (0.97, True)

        if q_norm and q_norm in name_norm:
            ratio = len(q_norm) / max(len(name_norm), 1)
            return (0.82 + 0.12 * ratio, False)

        if q_tokens and all(tok in name_norm for tok in q_tokens):
            return (0.80, False)

        # Conservative fuzzy match only when lengths and character similarity are strong.
        sim = SequenceMatcher(None, q_norm, name_norm).ratio()
        if sim >= 0.72:
            return (0.55 * sim, False)

        return (0.0, False)

    @staticmethod
    def _build_entry_from_path(
        path: Path,
        score: float,
        source: str,
        is_dir_hint: Optional[bool] = None,
    ) -> Optional[FileEntry]:
        if FileLocationDiscovery.is_reparse_or_symlink(path):
            return None
        try:
            stat = os.lstat(path)
        except OSError:
            return None
        is_dir = is_dir_hint if is_dir_hint is not None else path.is_dir()
        identity = FileIdentity(
            canonical_path=str(path),
            st_dev=int(getattr(stat, "st_dev", 0)),
            st_ino=int(getattr(stat, "st_ino", 0)),
            st_size=int(stat.st_size),
            st_mtime_ns=int(stat.st_mtime_ns),
            is_dir=is_dir,
            is_symlink_or_junction=False,
        )
        return FileEntry(
            name=path.name,
            path=str(path),
            is_dir=is_dir,
            size_bytes=0 if is_dir else int(stat.st_size),
            modified_ts=float(stat.st_mtime),
            extension="" if is_dir else path.suffix.lower(),
            parent_name=path.parent.name,
            score=score,
            source=source,
            identity=identity,
        )

    def _query_windows_search_index(
        self,
        query: str,
        roots: list[Path],
        extensions: frozenset[str],
        item_type: str,
        cancel_event: Optional[Event],
    ) -> list[FileEntry]:
        """Query Windows Search Index when available; returns [] gracefully if unavailable."""
        if not self.enable_windows_search_index or not query.strip():
            return []
        if cancel_event is not None and cancel_event.is_set():
            return []

        safe_q = re.sub(r"[^A-Za-z0-9 _.\-]", "", query).strip()
        if len(safe_q) < 2:
            return []

        import pythoncom
        import win32com.client

        owns_com = False
        conn = None
        rs = None
        found: list[FileEntry] = []
        try:
            hr = pythoncom.CoInitialize()
            owns_com = hr in (0, 1)
            conn = win32com.client.Dispatch("ADODB.Connection")
            conn.Open("Provider=Search.CollatorDSO;Extended Properties='Application=Windows';")

            scope_clauses = []
            for root in roots[:4]:
                root_escaped = str(root).replace("'", "''")
                scope_clauses.append(f"SCOPE='file:{root_escaped}'")
            if not scope_clauses:
                return []

            where_parts = [
                "(" + " OR ".join(scope_clauses) + ")",
                f"System.ItemName LIKE '%{safe_q}%'",
            ]
            if item_type == "folder":
                where_parts.append("System.ItemType = 'Directory'")
            sql = (
                "SELECT TOP 25 System.ItemPathDisplay "
                "FROM SystemIndex "
                f"WHERE {' AND '.join(where_parts)}"
            )
            rs, _ = conn.Execute(sql)
            while not rs.EOF:
                if cancel_event is not None and cancel_event.is_set():
                    break
                raw_path = rs.Fields.Item("System.ItemPathDisplay").Value
                rs.MoveNext()
                if not raw_path:
                    continue
                p = Path(str(raw_path))
                if not p.exists():
                    continue
                is_dir = p.is_dir()
                if item_type == "file" and is_dir:
                    continue
                if item_type == "folder" and not is_dir:
                    continue
                if extensions and (is_dir or p.suffix.lower() not in extensions):
                    continue
                score, _ = self._score_name(p.name, query, extensions)
                if score <= 0.0:
                    continue
                entry = self._build_entry_from_path(p, score, "windows_search_index", is_dir)
                if entry is not None:
                    found.append(entry)
        except Exception:
            return []
        finally:
            try:
                if rs is not None:
                    rs.Close()
            except Exception:
                pass
            try:
                if conn is not None:
                    conn.Close()
            except Exception:
                pass
            rs = None
            conn = None
            if owns_com:
                pythoncom.CoUninitialize()
        return found

    def _scan_root(
        self,
        root: Path,
        query: str,
        extensions: frozenset[str],
        item_type: str,
        modified_after_ts: Optional[float],
        deadline_monotonic: float,
        max_visited: int,
        cancel_event: Optional[Event],
    ) -> tuple[list[FileEntry], bool, list[str]]:
        """Bounded iterative BFS traversal over one safe directory root."""
        matches: list[FileEntry] = []
        partial = False
        reasons: list[str] = []
        visited = 0

        if not root.exists() or not root.is_dir():
            return matches, False, reasons

        if self.discovery.should_skip_directory(root):
            return matches, True, [f"Skipped excluded directory: {root.name}"]

        queue: deque[Path] = deque([root])
        seen_real: set[str] = set()

        while queue:
            if cancel_event is not None and cancel_event.is_set():
                return matches, True, reasons + ["canceled"]
            if time.monotonic() >= deadline_monotonic:
                return matches, True, reasons + ["deadline_reached"]

            current = queue.popleft()
            try:
                real_key = os.path.normcase(str(current.resolve()))
            except OSError:
                continue
            if real_key in seen_real:
                continue
            seen_real.add(real_key)

            try:
                with os.scandir(current) as scanner:
                    for dir_entry in scanner:
                        if cancel_event is not None and cancel_event.is_set():
                            return matches, True, reasons + ["canceled"]
                        if time.monotonic() >= deadline_monotonic:
                            return matches, True, reasons + ["deadline_reached"]

                        visited += 1
                        if visited > max_visited:
                            return matches, True, reasons + ["entry_limit_reached"]

                        try:
                            if dir_entry.is_symlink():
                                continue
                            entry_path = Path(dir_entry.path)
                            is_dir = dir_entry.is_dir(follow_symlinks=False)
                        except OSError:
                            partial = True
                            reasons.append("inaccessible_entry")
                            continue

                        if FileLocationDiscovery.is_reparse_or_symlink(entry_path):
                            continue

                        if is_dir:
                            if FileLocationDiscovery.should_skip_directory(entry_path):
                                continue
                            queue.append(entry_path)

                        # Filter item type & extension before constructing snapshot.
                        if item_type == "file" and is_dir:
                            continue
                        if item_type == "folder" and not is_dir:
                            continue
                        if extensions and (is_dir or entry_path.suffix.lower() not in extensions):
                            continue

                        try:
                            stat = dir_entry.stat(follow_symlinks=False)
                        except OSError:
                            partial = True
                            continue

                        if modified_after_ts is not None and stat.st_mtime < modified_after_ts:
                            continue

                        if query.strip():
                            score, _ = self._score_name(dir_entry.name, query, extensions)
                            if score <= 0.0:
                                continue
                        else:
                            score = 0.75

                        identity = FileIdentity(
                            canonical_path=str(entry_path),
                            st_dev=int(getattr(stat, "st_dev", 0)),
                            st_ino=int(getattr(stat, "st_ino", 0)),
                            st_size=int(stat.st_size),
                            st_mtime_ns=int(stat.st_mtime_ns),
                            is_dir=is_dir,
                            is_symlink_or_junction=False,
                        )
                        matches.append(
                            FileEntry(
                                name=dir_entry.name,
                                path=str(entry_path),
                                is_dir=is_dir,
                                size_bytes=0 if is_dir else int(stat.st_size),
                                modified_ts=float(stat.st_mtime),
                                extension="" if is_dir else entry_path.suffix.lower(),
                                parent_name=current.name,
                                score=score,
                                source="filesystem",
                                identity=identity,
                            )
                        )
            except PermissionError:
                partial = True
                reasons.append(f"permission_denied:{current.name}")
            except OSError:
                partial = True
                reasons.append(f"unreadable:{current.name}")

        return matches, partial, reasons

    def _resolve_roots(
        self,
        location: Optional[str],
        explicit_path: Optional[str] = None,
    ) -> list[Path]:
        if explicit_path:
            unsafe, _ = self.discovery.has_unsafe_path_syntax(explicit_path)
            if unsafe:
                return []
            p = Path(explicit_path)
            if p.exists() and p.is_dir():
                return [p]

        if location:
            named = self.discovery.resolve_named_location(location)
            if named is not None and named.exists() and named.is_dir():
                return [named]
            unsafe, _ = self.discovery.has_unsafe_path_syntax(location)
            if not unsafe:
                direct = Path(location)
                if direct.exists() and direct.is_dir():
                    return [direct]

        return self.discovery.get_default_search_roots()

    def search(
        self,
        query: str = "",
        location: Optional[str] = None,
        explicit_path: Optional[str] = None,
        extensions: Optional[list[str]] = None,
        file_category: Optional[str] = None,
        item_type: str = "any",
        modified_after_ts: Optional[float] = None,
        sort_by: str = "relevance",
        deadline_seconds: Optional[float] = None,
        max_visited: Optional[int] = None,
        max_results: Optional[int] = None,
        cancel_event: Optional[Event] = None,
        use_cache: bool = True,
    ) -> SearchResult:
        """Execute a layered, bounded, cancellable search and return deterministically ranked results."""
        t0 = time.perf_counter()
        if item_type not in ("any", "file", "folder"):
            item_type = "any"

        ext_set = self._normalize_extensions(extensions, file_category)
        roots = self._resolve_roots(location, explicit_path=explicit_path)
        if not roots:
            return SearchResult(
                status="not_found",
                query=query,
                searched_locations=[],
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        root_keys = tuple(sorted(os.path.normcase(str(r)) for r in roots))
        cache_key = (
            query.strip().casefold(),
            root_keys,
            tuple(sorted(ext_set)),
            item_type,
            round(modified_after_ts or 0.0, 1),
            sort_by,
        )

        if use_cache:
            with self._lock:
                cached = self._cache.get(cache_key)
                if cached is not None:
                    cached_at, cached_res = cached
                    if (time.monotonic() - cached_at) <= self.cache_seconds:
                        # Revalidate cached entries on disk before returning.
                        valid_entries = [
                            e for e in cached_res.entries if Path(e.path).exists()
                        ]
                        if len(valid_entries) == len(cached_res.entries):
                            return SearchResult(
                                status=cached_res.status,
                                query=cached_res.query,
                                entries=list(valid_entries),
                                searched_locations=list(cached_res.searched_locations),
                                partial=cached_res.partial,
                                partial_reasons=list(cached_res.partial_reasons),
                                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                                from_cache=True,
                                exact_match=cached_res.exact_match,
                            )

        deadline = time.monotonic() + (
            deadline_seconds if deadline_seconds is not None else self.default_deadline_seconds
        )
        per_root_visited = max(
            1,
            (max_visited if max_visited is not None else self.max_visited_entries)
            // max(len(roots), 1),
        )
        limit = max_results if max_results is not None else self.max_results

        combined: dict[str, FileEntry] = {}
        partial = False
        partial_reasons: list[str] = []

        # Layer 1 & 2: bounded filesystem traversal (parallel over up to 2 workers when multiple roots).
        if len(roots) == 1:
            root_entries, root_partial, root_reasons = self._scan_root(
                roots[0],
                query=query,
                extensions=ext_set,
                item_type=item_type,
                modified_after_ts=modified_after_ts,
                deadline_monotonic=deadline,
                max_visited=per_root_visited,
                cancel_event=cancel_event,
            )
            for entry in root_entries:
                combined[os.path.normcase(entry.path)] = entry
            partial = partial or root_partial
            partial_reasons.extend(root_reasons)
        else:
            with ThreadPoolExecutor(max_workers=min(2, len(roots))) as pool:
                futures = [
                    pool.submit(
                        self._scan_root,
                        root,
                        query,
                        ext_set,
                        item_type,
                        modified_after_ts,
                        deadline,
                        per_root_visited,
                        cancel_event,
                    )
                    for root in roots
                ]
                for fut in futures:
                    root_entries, root_partial, root_reasons = fut.result()
                    for entry in root_entries:
                        combined.setdefault(os.path.normcase(entry.path), entry)
                    partial = partial or root_partial
                    partial_reasons.extend(root_reasons)

        # Layer 3: supplement with Windows Search Index if filesystem scan found nothing and not canceled.
        canceled = (cancel_event is not None and cancel_event.is_set()) or ("canceled" in partial_reasons)
        if not canceled and not combined and query.strip():
            idx_entries = self._query_windows_search_index(
                query=query,
                roots=roots,
                extensions=ext_set,
                item_type=item_type,
                cancel_event=cancel_event,
            )
            for entry in idx_entries:
                if modified_after_ts is not None and entry.modified_ts < modified_after_ts:
                    continue
                combined.setdefault(os.path.normcase(entry.path), entry)

        entries = list(combined.values())
        if sort_by == "latest" or not query.strip():
            entries.sort(key=lambda e: (-e.modified_ts, -e.score, e.name.casefold()))
        elif sort_by == "oldest":
            entries.sort(key=lambda e: (e.modified_ts, -e.score, e.name.casefold()))
        else:
            entries.sort(key=lambda e: (-e.score, -e.modified_ts, e.name.casefold()))

        if len(entries) > limit:
            entries = entries[:limit]
            partial = True
            partial_reasons.append("result_limit_reached")

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        searched_locs = [str(r) for r in roots]

        if canceled:
            status = "canceled"
        elif not entries:
            status = "partial_not_found" if partial else "not_found"
        elif len(entries) == 1:
            status = "found"
        elif query.strip():
            top = entries[0]
            second = entries[1]
            q_cf = query.strip().casefold()
            top_exact = top.name.casefold() == q_cf
            second_exact = second.name.casefold() == q_cf
            if sort_by == "latest":
                status = "found"
            elif top_exact and not second_exact:
                status = "found"
            else:
                status = "multiple_matches"
        else:
            status = "multiple_matches"

        result = SearchResult(
            status=status,
            query=query,
            entries=entries,
            searched_locations=searched_locs,
            partial=partial,
            partial_reasons=sorted(set(partial_reasons)),
            elapsed_ms=elapsed_ms,
            from_cache=False,
            exact_match=bool(entries and entries[0].score >= 0.99),
        )

        if use_cache and status in ("found", "multiple_matches"):
            with self._lock:
                self._cache[cache_key] = (time.monotonic(), result)

        return result
