import re
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class ParsedFileCommand:
    """Structured deterministic parse output for a file, folder, directory, or drive command."""

    intent: str
    arguments: dict[str, Any] = field(default_factory=dict)
    target_ref: Optional[str] = None  # "selected_file" | "selected_folder" | "created_folder" | "created_file" | None
    entity_kind: Optional[str] = None  # "folder" | "file" | "any" | None
    search_query: Optional[str] = None
    search_location: Optional[str] = None
    destination_location: Optional[str] = None
    sort_by: str = "relevance"
    modified_window: Optional[str] = None  # "today" | "recent" | None
    missing_slots: tuple[str, ...] = ()
    is_rejected_bulk: bool = False
    ambiguity_reason: Optional[str] = None


class FileCommandParser:
    """Extensible deterministic parser for natural drive, folder, document, listing, and slot-filling file intents."""

    KNOWN_FOLDER_NAMES = frozenset({
        "desktop", "my desktop", "desktop folder", "my desktop folder",
        "documents", "my documents", "documents folder", "docs",
        "downloads", "my downloads", "downloads folder",
        "pictures", "my pictures", "photos",
        "videos", "my videos",
        "music", "my music",
        "home", "user home", "home folder",
        "projects", "my projects", "projects folder", "project folder", "my project folder",
        "friday project", "my friday project", "friday folder",
    })

    FILE_CONTEXT_REFS = frozenset({
        "this file", "the selected file", "selected file",
        "this document", "the selected document", "selected document",
        "this folder", "the selected folder", "selected folder",
        "this project", "the selected project", "selected project",
        "it",
    })

    SPOKEN_CREATE_EXTENSIONS: dict[str, str] = {
        "text": ".txt",
        "python": ".py",
        "markdown": ".md",
        "json": ".json",
        "html": ".html",
        "css": ".css",
        "javascript": ".js",
        "js": ".js",
        "typescript": ".ts",
        "ts": ".ts",
        "csv": ".csv",
        "yaml": ".yaml",
        "yml": ".yml",
        "log": ".log",
    }

    UNSUPPORTED_CREATE_TYPES = frozenset({
        "pdf", "word", "excel", "powerpoint", "presentation", "spreadsheet", "doc", "docx", "xlsx", "pptx",
    })

    FOLDER_ONLY_CONTEXT_REFS = frozenset({
        "this folder", "the selected folder", "selected folder",
        "that folder", "this project", "the selected project", "selected project",
        "the current project", "current project", "this project directory", "the project",
        "that directory", "this directory", "the directory",
        "the folder", "the folder i just created", "the folder you just created",
        "that folder you just created", "my new folder", "the new folder",
        "the newly created folder",
    })

    FILE_ONLY_CONTEXT_REFS = frozenset({
        "this file", "the selected file", "selected file", "that file",
        "this document", "the selected document", "selected document", "that document",
        "the file you just created", "my new file", "the new file",
    })

    SPOKEN_TYPE_TO_CATEGORY: tuple[tuple[re.Pattern[str], str], ...] = (
        (re.compile(r"\b(?:pdf\s+files?|pdfs?)\b", re.IGNORECASE), "pdf"),
        (re.compile(r"\b(?:word\s+(?:documents?|docs?|files?))\b", re.IGNORECASE), "word"),
        (re.compile(r"\b(?:excel\s+(?:spreadsheets?|files?|sheets?)|spreadsheets?)\b", re.IGNORECASE), "excel"),
        (re.compile(r"\b(?:powerpoint\s+(?:presentations?|files?|slides?)|presentations?)\b", re.IGNORECASE), "presentation"),
        (re.compile(r"\b(?:python\s+files?)\b", re.IGNORECASE), "python"),
        (re.compile(r"\b(?:markdown\s+files?)\b", re.IGNORECASE), "markdown"),
        (re.compile(r"\b(?:json\s+files?)\b", re.IGNORECASE), "json"),
        (re.compile(r"\b(?:html\s+files?)\b", re.IGNORECASE), "html"),
        (re.compile(r"\b(?:css\s+files?)\b", re.IGNORECASE), "css"),
        (re.compile(r"\b(?:(?:javascript|js)\s+files?)\b", re.IGNORECASE), "javascript"),
        (re.compile(r"\b(?:(?:typescript|ts)\s+files?)\b", re.IGNORECASE), "typescript"),
        (re.compile(r"\b(?:yaml\s+files?)\b", re.IGNORECASE), "yaml"),
        (re.compile(r"\b(?:log\s+files?)\b", re.IGNORECASE), "log"),
        (re.compile(r"\b(?:text\s+files?|notes\s+files?)\b", re.IGNORECASE), "text"),
        (re.compile(r"\b(?:csv\s+files?)\b", re.IGNORECASE), "csv"),
    )

    _KNOWN_EXTENSION_RE = re.compile(
        r"\.(?:pdf|txt|md|py|docx|doc|xlsx|xls|csv|pptx|ppt|json|yaml|yml|log|png|jpg|jpeg|zip|html|css|js|ts)$",
        re.IGNORECASE,
    )

    _DRIVE_PHRASE_RE = re.compile(
        r"^(?:the\s+)?(?:drive\s+(?P<l1>[a-z])|(?P<l2>[a-z])\s*(?:drive|colon)|(?P<l3>[a-z]):\\?)$",
        re.IGNORECASE,
    )

    _BULK_DELETE_RE = re.compile(
        r"^(?:delete|remove|trash|recycle)\s+(?:all|every)\b",
        re.IGNORECASE,
    )

    _UNSAFE_CONNECTOR_RE = re.compile(
        r"\b(?:and|then|after|before|if|unless|without|while|but|or|not|never|don't|dont|do\s+not)\b",
        re.IGNORECASE,
    )

    _LOCATION_TAIL_RE = re.compile(
        r"^(?P<head>.+?)\s+(?:in|on|inside|from)\s+(?P<loc>.+)$",
        re.IGNORECASE,
    )

    _CREATE_LOC_TAIL_RE = re.compile(
        r"^(?P<head>.+?)\s+(?:in|on|inside|into|to)\s+(?P<loc>.+)$",
        re.IGNORECASE,
    )

    @staticmethod
    def _clean_text(text: str) -> str:
        t = text.strip().replace("\u2019", "'")
        t = re.sub(r"\s+", " ", t)
        t = t.strip(" .,!?;:\"'")
        return t

    @classmethod
    def _strip_wrappers(cls, text: str) -> str:
        res = cls._clean_text(text)
        for _ in range(2):
            m = re.match(
                r"^(?:(?:can|could|would|will)\s+you[\s,;]*|please[\s,;]+)(?P<rest>.+)$",
                res,
                re.IGNORECASE,
            )
            if not m:
                break
            res = m.group("rest").strip(" ,;:")
        res = re.sub(r"[\s,;]+please$", "", res, flags=re.IGNORECASE).strip(" ,;:")
        return res

    @classmethod
    def _normalize_drive_token(cls, raw: str) -> Optional[str]:
        cleaned = re.sub(r"\s+", " ", raw.strip().strip(" .,?!\"'")).casefold()
        # Handle "vdrive" / "ddrive" joined speech transcription errors too!
        m_joined = re.fullmatch(r"(?:the\s+)?(?P<l>[a-z])drive", cleaned, re.IGNORECASE)
        if m_joined:
            return f"{m_joined.group('l').upper()} drive"
        m = cls._DRIVE_PHRASE_RE.fullmatch(cleaned)
        if m:
            letter = (m.group("l1") or m.group("l2") or m.group("l3")).upper()
            return f"{letter} drive"
        return None

    @classmethod
    def _clean_location(cls, loc: str) -> str:
        drv = cls._normalize_drive_token(loc)
        if drv is not None:
            return drv
        raw_cf = re.sub(r"\s+", " ", loc.strip(" .,?!")).casefold()
        if raw_cf in (
            "this folder", "that folder", "the folder", "selected folder", "the selected folder",
            "my selected folder", "my new folder", "the new folder", "my folder",
            "this project", "the project", "current project", "the current project",
            "selected project", "the selected project", "my selected project", "this project directory",
            "that directory", "this directory", "the directory",
            "it", "that", "this", "selected", "here", "there",
            "folder you just created", "the folder you just created",
            "the folder i just created",
        ):
            return "__selected_folder__"
        cleaned = re.sub(r"^(?:my|the)\s+", "", loc.strip(), flags=re.IGNORECASE).strip(" .,?!")
        cleaned_cf = cleaned.casefold()
        if cleaned_cf in ("project", "projects", "project folder"):
            return "projects_root"
        cleaned = re.sub(
            r"^(?:(?:folder|directory)\s+(?:called\s+|named\s+)?)",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        cleaned = re.sub(r"\s+(?:folder|directory)$", "", cleaned, flags=re.IGNORECASE).strip()
        if cleaned.casefold() in ("project", "projects"):
            return "projects_root"
        return cleaned

    @classmethod
    def _classify_context_ref(cls, raw_ref: str) -> tuple[Optional[str], Optional[str]]:
        """Return (target_ref, entity_kind) if raw_ref is a contextual pointer."""
        cf = re.sub(r"\s+", " ", raw_ref.strip(" .,?!\"'")).casefold()
        if cf in (
            "the folder you just created",
            "the folder i just created",
            "that folder you just created",
            "my new folder",
            "the new folder",
            "the newly created folder",
        ):
            return "created_folder", "folder"
        if cf in cls.FOLDER_ONLY_CONTEXT_REFS:
            return "selected_folder", "folder"
        if cf in ("the file you just created", "my new file", "the new file"):
            return "created_file", "file"
        if cf in cls.FILE_ONLY_CONTEXT_REFS:
            return "selected_file", "file"
        if cf in ("it", "that", "that one"):
            return "selected_file", "any"
        return None, None

    @classmethod
    def _clean_query_noun(cls, raw: str) -> str:
        q = re.sub(r"^(?:my|the|a|an)\s+", "", raw.strip(), flags=re.IGNORECASE).strip(" .,?!")
        q = re.sub(r"^(?:file|folder|directory|document)\s+(?:called|named)\s+", "", q, flags=re.IGNORECASE)
        return q.strip(" .,?!\"'")

    @classmethod
    def _detect_spoken_category(cls, text: str) -> tuple[Optional[str], str]:
        """Extract spoken document category (PDF/Word/Excel/...) and remaining filename query."""
        for pattern, category in cls.SPOKEN_TYPE_TO_CATEGORY:
            m = pattern.search(text)
            if m:
                # Special pattern: "<cat> called/named <name>" or "<cat> about <name>"
                m_named = re.search(
                    r"(?:called|named|about)\s+(?P<q>.+)$",
                    text,
                    re.IGNORECASE,
                )
                if m_named:
                    return category, cls._clean_query_noun(m_named.group("q"))
                stripped = (text[: m.start()] + " " + text[m.end() :]).strip()
                stripped = re.sub(r"\b(?:file|document|spreadsheet|presentation|slides?)\b", "", stripped, flags=re.IGNORECASE)
                stripped = re.sub(r"\s+", " ", stripped).strip(" .,?!")
                return category, cls._clean_query_noun(stripped)
        return None, ""

    @classmethod
    def parse_read_only_question(cls, original_text: str) -> Optional[ParsedFileCommand]:
        """Parse safe read-only directory listings and file-info questions without LLM."""
        cleaned = cls._strip_wrappers(original_text)
        if not cleaned:
            return None
        cf = cleaned.casefold()

        m_disk_free = re.fullmatch(
            r"(?:how\s+much\s+(?:free\s+)?(?:space|storage)\s+(?:is\s+)?(?:available|left|free)\s+(?:on|in)\s+|"
            r"check\s+(?:the\s+)?(?:disk|free)\s+space\s+(?:on|in)\s+)(?P<drv>.+)",
            cleaned,
            re.IGNORECASE,
        )
        if m_disk_free:
            drv = cls._normalize_drive_token(m_disk_free.group("drv"))
            if drv is not None:
                return ParsedFileCommand(
                    intent="get_disk_usage",
                    arguments={"drive": drv[0]},
                )

        m_whats_inside = re.fullmatch(
            r"(?:what(?:'s|\s+is)\s+inside(?:\s+(?:it|that|that\s+folder|this\s+folder|the\s+selected\s+folder|the\s+folder\s+you\s+just\s+created))?|"
            r"show\s+(?:me\s+)?what(?:'s|\s+is)\s+inside(?:\s+(?:it|that|that\s+folder|this\s+folder))?)",
            cleaned,
            re.IGNORECASE,
        )
        if m_whats_inside:
            return ParsedFileCommand(
                intent="list_directory",
                target_ref="selected_folder",
                entity_kind="folder",
            )

        # Directory listing questions: "What folders are inside Projects?"
        m_what_dirs = re.fullmatch(
            r"what\s+(?P<kind>folders|directories|files)\s+are\s+(?:inside|in|on)\s+(?P<loc>.+)",
            cleaned,
            re.IGNORECASE,
        )
        if m_what_dirs:
            kind = m_what_dirs.group("kind").casefold()
            loc_raw = m_what_dirs.group("loc").strip()
            if cls._UNSAFE_CONNECTOR_RE.search(loc_raw):
                return None
            return ParsedFileCommand(
                intent="list_directory",
                arguments={
                    "location": cls._clean_location(loc_raw),
                    "item_type": "folder" if kind in ("folders", "directories") else "file",
                },
            )

        m_how_large = re.fullmatch(
            r"(?:how\s+large\s+is|what\s+is\s+the\s+size\s+of)\s+(?P<target>.+)",
            cleaned,
            re.IGNORECASE,
        )
        if m_how_large:
            t = m_how_large.group("target").strip()
            if cls._UNSAFE_CONNECTOR_RE.search(t):
                return None
            if t.casefold() in cls.FILE_CONTEXT_REFS or t.casefold() in ("its size",):
                return ParsedFileCommand(intent="get_file_info", target_ref="selected_file")
            t_loc = cls._clean_location(t)
            if t.casefold() in cls.KNOWN_FOLDER_NAMES or t.casefold().endswith(" folder") or cls._normalize_drive_token(t):
                return ParsedFileCommand(intent="get_file_info", arguments={"location": t_loc}, search_location=t_loc)
            return ParsedFileCommand(intent="get_file_info", search_query=cls._clean_query_noun(t))

        if re.fullmatch(r"what\s+type\s+of\s+file\s+is\s+(?:this|it)", cf):
            return ParsedFileCommand(intent="get_file_info", target_ref="selected_file")

        m_modified = re.fullmatch(
            r"when\s+was\s+(?P<target>.+?)\s+(?:last\s+)?modified",
            cleaned,
            re.IGNORECASE,
        )
        if m_modified:
            t = m_modified.group("target").strip()
            if cls._UNSAFE_CONNECTOR_RE.search(t):
                return None
            if t.casefold() in cls.FILE_CONTEXT_REFS:
                return ParsedFileCommand(intent="get_file_info", target_ref="selected_file")
            return ParsedFileCommand(intent="get_file_info", search_query=cls._clean_query_noun(t))

        m_count = re.fullmatch(
            r"how\s+many\s+files\s+(?:are\s+)?(?:inside|in)\s+(?P<loc>.+)",
            cleaned,
            re.IGNORECASE,
        )
        if m_count:
            loc_raw = m_count.group("loc").strip()
            if cls._UNSAFE_CONNECTOR_RE.search(loc_raw):
                return None
            return ParsedFileCommand(intent="list_directory", arguments={"location": cls._clean_location(loc_raw)})

        return None

    @staticmethod
    def _normalize_created_filename(raw_name: str, ftype: str) -> str:
        from pathlib import Path

        cleaned = raw_name.strip(" \"'")
        if not cleaned:
            return cleaned
        ext = Path(cleaned).suffix
        if not ext and ftype in FileCommandParser.SPOKEN_CREATE_EXTENSIONS:
            return f"{cleaned}{FileCommandParser.SPOKEN_CREATE_EXTENSIONS[ftype]}"
        return cleaned

    @classmethod
    def parse_incomplete_drive_mention(cls, original_text: str) -> Optional[ParsedFileCommand]:
        """Detect standalone drive mentions like 'D drive, C drive' or 'D drive' to ask clarification."""
        cleaned = cls._strip_wrappers(original_text)
        if not cleaned:
            return None
        parts = [
            p.strip(" .,;:")
            for p in re.split(r"(?:\s*,\s*|\s+and\s+|\s+or\s+)", cleaned, flags=re.IGNORECASE)
            if p.strip(" .,;:")
        ]
        if not parts:
            return None
        drives = [cls._normalize_drive_token(p) for p in parts]
        if all(d is not None for d in drives):
            return ParsedFileCommand(
                intent="__clarify_drive__",
                arguments={"drives": [d for d in drives if d]},
            )
        return None

    @classmethod
    def parse_uncertain_asr(cls, original_text: str) -> Optional[ParsedFileCommand]:
        """Handle narrow uncertain speech transcriptions by requesting clarification (never executes directly)."""
        cleaned = cls._strip_wrappers(original_text)
        if not cleaned:
            return None
        m_asr_folder_and_loc = re.fullmatch(
            r"(?:create|make)\s+(?:a\s+)?(?:new\s+)?folder\s+and\s+(?:the\s+|my\s+)?(?P<loc>desktop|documents|downloads|pictures|videos|music|projects?)",
            cleaned,
            re.IGNORECASE,
        )
        if m_asr_folder_and_loc:
            maybe_loc = cls._clean_location(m_asr_folder_and_loc.group("loc"))
            return ParsedFileCommand(
                intent="__clarify_contextual__",
                arguments={"proposed_action": "create_folder", "location": maybe_loc},
                missing_slots=("folder_name",),
                entity_kind="folder",
            )
        return None

    @classmethod
    def _extract_create_intent(cls, cleaned: str) -> Optional[ParsedFileCommand]:
        """Unified attribute extractor for folder and empty-file creation variations."""
        from pathlib import Path

        m_verb = re.fullmatch(r"(?P<verb>create|make|add)\s+(?P<body>.+)", cleaned, re.IGNORECASE)
        if not m_verb:
            return None

        verb = m_verb.group("verb").casefold()
        body = m_verb.group("body").strip()
        if cls._UNSAFE_CONNECTOR_RE.search(body):
            return None

        # Only treat "add ..." as filesystem creation when targeting a file/folder/extension cleanly.
        if verb == "add" and not re.search(
            r"\b(?:folder|directory|file)\b|\.[a-z0-9]{1,8}\b",
            body,
            re.IGNORECASE,
        ):
            return None

        # 1. Default folder shortcut ("create a default folder [in <loc>]")
        m_default = re.fullmatch(
            r"(?:a\s+)?default\s+folder(?:\s+(?:in|inside|into|on|to)\s+(?P<loc>.+))?",
            body,
            re.IGNORECASE,
        )
        if m_default:
            loc_raw = m_default.group("loc")
            args: dict[str, Any] = {"use_default_name": True}
            if loc_raw:
                loc = cls._clean_location(loc_raw)
                if loc == "__selected_folder__":
                    return ParsedFileCommand(
                        intent="create_folder",
                        arguments=args,
                        target_ref="selected_folder",
                        entity_kind="folder",
                    )
                args["location"] = loc
                return ParsedFileCommand(intent="create_folder", arguments=args, entity_kind="folder")
            return ParsedFileCommand(intent="create_folder", arguments=args, missing_slots=("location",), entity_kind="folder")

        # 2. Extract location-before-name for folders ("folder on Desktop called DirOne")
        m_loc_first_folder = re.fullmatch(
            r"(?:a\s+)?(?:new\s+)?(?:folder|directory)\s+(?:in|inside|into|on|to)\s+(?P<loc>.+?)\s+(?:called|named)\s+(?P<fname>.+)",
            body,
            re.IGNORECASE,
        )
        if m_loc_first_folder:
            loc = cls._clean_location(m_loc_first_folder.group("loc"))
            fname = m_loc_first_folder.group("fname").strip(" \"'")
            if loc == "__selected_folder__":
                return ParsedFileCommand(
                    intent="create_folder",
                    arguments={"folder_name": fname},
                    target_ref="selected_folder",
                    entity_kind="folder",
                )
            return ParsedFileCommand(
                intent="create_folder",
                arguments={"folder_name": fname, "location": loc},
                entity_kind="folder",
            )

        # 3. Extract trailing destination if present ("... inside this folder", "... to this project")
        head = body
        loc_raw: Optional[str] = None
        m_loc_tail = cls._CREATE_LOC_TAIL_RE.match(body)
        if m_loc_tail:
            head = m_loc_tail.group("head").strip()
            loc_raw = m_loc_tail.group("loc").strip()

        loc_clean = cls._clean_location(loc_raw) if loc_raw else None

        # 4. Determine whether target is a folder or a file + extract spoken type & name independently.
        head_clean = re.sub(r"^(?:an?|the)\s+", "", head, flags=re.IGNORECASE).strip()
        head_clean = re.sub(r"^(?:new|empty)\s+", "", head_clean, flags=re.IGNORECASE).strip()

        # Case A: Folder creation
        m_folder_head = re.fullmatch(
            r"(?:folder|directory)(?:\s+(?:called|named))?(?:\s+(?P<fname>.+))?",
            head_clean,
            re.IGNORECASE,
        )
        if m_folder_head:
            raw_fname = (m_folder_head.group("fname") or "").strip(" \"'")
            if raw_fname and loc_clean == "__selected_folder__":
                return ParsedFileCommand(
                    intent="create_folder",
                    arguments={"folder_name": raw_fname},
                    target_ref="selected_folder",
                    entity_kind="folder",
                )
            if raw_fname and loc_clean:
                return ParsedFileCommand(
                    intent="create_folder",
                    arguments={"folder_name": raw_fname, "location": loc_clean},
                    entity_kind="folder",
                )
            if raw_fname:
                return ParsedFileCommand(
                    intent="create_folder",
                    arguments={"folder_name": raw_fname},
                    missing_slots=("location",),
                    target_ref="selected_folder",
                    entity_kind="folder",
                )
            if loc_clean == "__selected_folder__":
                return ParsedFileCommand(
                    intent="create_folder",
                    arguments={},
                    target_ref="selected_folder",
                    entity_kind="folder",
                    missing_slots=("folder_name",),
                )
            if loc_clean:
                return ParsedFileCommand(
                    intent="create_folder",
                    arguments={"location": loc_clean},
                    missing_slots=("folder_name",),
                    entity_kind="folder",
                )
            return ParsedFileCommand(
                intent="create_folder",
                arguments={},
                missing_slots=("folder_name", "location"),
                entity_kind="folder",
            )

        # Case B: File creation (with or without 'file', with or without 'called'/'named')
        type_pattern = (
            r"^(?P<ftype>text|python|markdown|json|html|css|javascript|js|typescript|ts|csv|yaml|yml|log|"
            r"pdf|word|excel|powerpoint|presentation|spreadsheet)\b\s*"
        )
        m_type = re.match(type_pattern, head_clean, re.IGNORECASE)
        ftype = ""
        rest_name = head_clean
        saw_file_marker = False
        if m_type:
            ftype = m_type.group("ftype").casefold()
            rest_name = head_clean[m_type.end():].strip()
            saw_file_marker = True

        m_file_kw = re.match(r"^(?:file|document)\b\s*", rest_name, re.IGNORECASE)
        if m_file_kw:
            saw_file_marker = True
            rest_name = rest_name[m_file_kw.end():].strip()

        rest_name = re.sub(r"^(?:called|named)\s+", "", rest_name, flags=re.IGNORECASE).strip(" \"'")

        # Accept if explicit 'file'/'<type> file' keyword OR explicit filename with extension (e.g. README.md)
        has_ext = bool(re.fullmatch(r"[^\s/\\]+?\.[a-z0-9]{1,8}", rest_name, re.IGNORECASE))
        if not saw_file_marker and not has_ext:
            return None

        if ftype in cls.UNSUPPORTED_CREATE_TYPES:
            return ParsedFileCommand(
                intent="__file_create_unsupported__",
                arguments={"file_type": ftype},
            )

        if rest_name:
            fname = cls._normalize_created_filename(rest_name, ftype)
            ext_lower = Path(fname).suffix.lower().lstrip(".")
            if ext_lower in cls.UNSUPPORTED_CREATE_TYPES:
                return ParsedFileCommand(
                    intent="__file_create_unsupported__",
                    arguments={"file_type": Path(fname).suffix.lower()},
                )
            if loc_clean == "__selected_folder__":
                return ParsedFileCommand(
                    intent="create_empty_file",
                    arguments={"file_name": fname},
                    target_ref="selected_folder",
                    entity_kind="folder",
                )
            if loc_clean:
                return ParsedFileCommand(
                    intent="create_empty_file",
                    arguments={"file_name": fname, "location": loc_clean},
                    entity_kind="folder",
                )
            return ParsedFileCommand(
                intent="create_empty_file",
                arguments={"file_name": fname},
                missing_slots=("location",),
                target_ref="selected_folder",
                entity_kind="folder",
            )

        args = {"file_category": ftype} if ftype else {}
        if loc_clean == "__selected_folder__":
            return ParsedFileCommand(
                intent="create_empty_file",
                arguments=args,
                target_ref="selected_folder",
                entity_kind="folder",
                missing_slots=("file_name",),
            )
        if loc_clean:
            args["location"] = loc_clean
            return ParsedFileCommand(
                intent="create_empty_file",
                arguments=args,
                missing_slots=("file_name",),
                entity_kind="folder",
            )
        return ParsedFileCommand(
            intent="create_empty_file",
            arguments=args,
            missing_slots=("location", "file_name"),
            entity_kind="folder",
        )

    @classmethod
    def parse(cls, original_text: str) -> Optional[ParsedFileCommand]:
        cleaned = cls._strip_wrappers(original_text)
        if not cleaned:
            return None
        cf = cleaned.casefold()

        # -1. Statement + contextual follow-up ("Project X is inside the Desktop. Open that folder.")
        m_stmt_action = re.fullmatch(
            r"(?P<subj>.+?)\s+is\s+(?:in|inside|on)\s+(?:the\s+|my\s+)?(?P<loc>.+?)[.?!,;]+\s*"
            r"(?:please\s+)?(?:now\s+)?(?P<verb>open|launch|show|list)\s+(?P<act_target>.+?)(?:\s+in\s+(?P<editor>vs\s*code|vscode|visual\s+studio\s+code|antigravity(?:\s+ide)?|notepad\+\+|pycharm|cursor))?",
            cleaned,
            re.IGNORECASE,
        )
        if m_stmt_action:
            subj = re.sub(r"^(?:the|my|a|an)\s+(?:folder|file|document)\s+", "", m_stmt_action.group("subj").strip(), flags=re.IGNORECASE)
            subj = re.sub(r"^(?:the|my)\s+", "", subj, flags=re.IGNORECASE).strip(" \"'")
            loc = cls._clean_location(m_stmt_action.group("loc"))
            verb = m_stmt_action.group("verb").casefold()
            act_target = m_stmt_action.group("act_target").casefold()
            editor = (m_stmt_action.group("editor") or "").strip()
            if subj and not cls._UNSAFE_CONNECTOR_RE.search(subj):
                item_type = "folder" if "folder" in act_target or "directory" in act_target else ("file" if "file" in act_target else None)
                if editor:
                    return ParsedFileCommand(
                        intent="open_folder_in_editor",
                        arguments={"editor_name": editor, "query": subj, "location": loc, "item_type": "folder"},
                        search_query=subj,
                        search_location=loc,
                        entity_kind="folder",
                    )
                if verb == "list":
                    return ParsedFileCommand(
                        intent="list_directory",
                        arguments={"location": subj},
                        search_query=subj,
                        search_location=loc,
                        entity_kind="folder",
                    )
                args: dict[str, Any] = {"query": subj, "location": loc}
                if item_type:
                    args["item_type"] = item_type
                return ParsedFileCommand(
                    intent="open_file_or_folder",
                    arguments=args,
                    search_query=subj,
                    search_location=loc,
                    entity_kind=item_type,
                )

        # -0.5 Partial / incomplete contextual fragments ("and that folder in VS Code", "and the folder Project X")
        m_partial_editor = re.fullmatch(
            r"and\s+(?P<target>that\s+folder|this\s+folder|the\s+folder(?:\s+(?:called|named))?(?:\s+[\w .+-]+)?|it|that)\s+in\s+(?P<editor>vs\s*code|vscode|visual\s+studio\s+code|antigravity(?:\s+ide)?|notepad\+\+|pycharm|cursor)",
            cleaned,
            re.IGNORECASE,
        )
        if m_partial_editor:
            t_raw = m_partial_editor.group("target").strip()
            editor = m_partial_editor.group("editor").strip()
            t_ref, t_kind = cls._classify_context_ref(t_raw)
            q = None
            if t_ref is None:
                m_fn = re.fullmatch(r"the\s+folder(?:\s+(?:called|named))?\s+(?P<n>.+)", t_raw, re.IGNORECASE)
                q = m_fn.group("n").strip(" \"'") if m_fn else None
            return ParsedFileCommand(
                intent="__clarify_contextual__",
                arguments={"proposed_action": "open_folder_in_editor", "editor_name": editor, **({"query": q} if q else {})},
                target_ref=t_ref or "selected_folder",
                entity_kind="folder",
            )

        m_partial_folder = re.fullmatch(
            r"and\s+(?:the\s+|that\s+)?(?:folder|directory)(?:\s+(?:called|named))?\s+(?P<n>[\w .+-]+)",
            cleaned,
            re.IGNORECASE,
        )
        if m_partial_folder and not cls._UNSAFE_CONNECTOR_RE.search(m_partial_folder.group("n")):
            return ParsedFileCommand(
                intent="__clarify_contextual__",
                arguments={"proposed_action": "open_file_or_folder", "query": m_partial_folder.group("n").strip(" \"'")},
                entity_kind="folder",
            )

        # Handle uncertain ASR transcription like "create a folder and desktop" -> ask clarification
        m_asr_folder_and_loc = re.fullmatch(
            r"(?:create|make)\s+(?:a\s+)?(?:new\s+)?folder\s+and\s+(?:the\s+|my\s+)?(?P<loc>desktop|documents|downloads|pictures|videos|music|projects?)",
            cleaned,
            re.IGNORECASE,
        )
        if m_asr_folder_and_loc:
            maybe_loc = cls._clean_location(m_asr_folder_and_loc.group("loc"))
            return ParsedFileCommand(
                intent="__clarify_contextual__",
                arguments={"proposed_action": "create_folder", "location": maybe_loc},
                missing_slots=("folder_name",),
                entity_kind="folder",
            )

        # Normalize safe explicit continuations: "Now open it", "And open it in VS Code", "And create a folder"
        m_cont = re.match(
            r"^(?:now|and)\s+(?=(?:open|launch|show|list|create|make|rename|copy|move|delete|remove|trash|recycle)\s+"
            r"(?:it\b|that\b|this\b|the\s+(?:folder|file|selected)\b|"
            r"(?:an?\s+)?(?:empty\s+|new\s+|text\s+|python\s+|markdown\s+|json\s+|html\s+|css\s+|csv\s+)?(?:file|folder|directory)\b|"
            r"[^\s/\\]+?\.[a-z0-9]{1,6}\b|me\s+what))",
            cleaned,
            re.IGNORECASE,
        )
        if m_cont:
            cleaned = cleaned[m_cont.end():].strip()
            cf = cleaned.casefold()

        # 0. Block ambiguous bulk deletes cleanly.
        if cls._BULK_DELETE_RE.match(cf):
            return ParsedFileCommand(
                intent="file_bulk_blocked",
                is_rejected_bulk=True,
                ambiguity_reason="Bulk deletion is not allowed.",
            )

        # 1. Deterministic directory listing commands ("List folders in D drive", "Show contents of Documents")
        if re.fullmatch(
            r"(?:(?:show|list)\s+(?:its\s+contents|(?:the\s+)?contents\s+of\s+(?:it|that|that\s+folder|this\s+folder|the\s+selected\s+folder|the\s+folder\s+you\s+just\s+created))|"
            r"(?:show|tell)\s+(?:me\s+)?what(?:'s|\s+is)\s+inside(?:\s+(?:it|that|that\s+folder|this\s+folder))?)",
            cf,
        ):
            return ParsedFileCommand(
                intent="list_directory",
                target_ref="selected_folder",
                entity_kind="folder",
            )

        m_list_contents = re.fullmatch(
            r"(?:list|show)\s+(?:the\s+)?contents\s+of\s+(?P<loc>.+)",
            cleaned,
            re.IGNORECASE,
        )
        if m_list_contents:
            loc_raw = m_list_contents.group("loc").strip()
            if cls._UNSAFE_CONNECTOR_RE.search(loc_raw):
                return None
            loc_clean = cls._clean_location(loc_raw)
            if loc_clean == "__selected_folder__":
                return ParsedFileCommand(
                    intent="list_directory",
                    target_ref="selected_folder",
                    entity_kind="folder",
                )
            return ParsedFileCommand(
                intent="list_directory",
                arguments={"location": loc_clean},
            )

        if re.fullmatch(r"show\s+(?:my\s+)?recent(?:ly)?\s+downloads", cf):
            return ParsedFileCommand(
                intent="list_directory",
                arguments={"location": "downloads", "sort_by": "latest"},
            )

        if re.fullmatch(r"(?:show|list)\s+recently\s+modified\s+files?", cf):
            return ParsedFileCommand(
                intent="search_files",
                arguments={"query": "", "item_type": "file", "sort_by": "latest"},
                modified_window="recent",
            )

        m_list = re.fullmatch(
            r"(?:list|show)\s+(?:all\s+|the\s+)?(?P<what>.+?)\s+(?:in|inside|on)\s+(?:my\s+|the\s+)?(?P<loc>.+)",
            cleaned,
            re.IGNORECASE,
        )
        if m_list:
            what = m_list.group("what").strip()
            loc_raw = m_list.group("loc").strip()
            if cls._UNSAFE_CONNECTOR_RE.search(what) or cls._UNSAFE_CONNECTOR_RE.search(loc_raw):
                return None
            loc = cls._clean_location(loc_raw)
            w_cf = what.casefold()
            if w_cf in ("folders", "directories", "subfolders"):
                if loc == "__selected_folder__":
                    return ParsedFileCommand(
                        intent="list_directory",
                        arguments={"item_type": "folder"},
                        target_ref="selected_folder",
                        entity_kind="folder",
                    )
                return ParsedFileCommand(
                    intent="list_directory",
                    arguments={"location": loc, "item_type": "folder"},
                )
            if w_cf == "files":
                if loc == "__selected_folder__":
                    return ParsedFileCommand(
                        intent="list_directory",
                        arguments={"item_type": "file"},
                        target_ref="selected_folder",
                        entity_kind="folder",
                    )
                return ParsedFileCommand(
                    intent="list_directory",
                    arguments={"location": loc, "item_type": "file"},
                )
            cat, rem_q = cls._detect_spoken_category(what)
            if cat:
                if loc == "__selected_folder__":
                    return ParsedFileCommand(
                        intent="list_directory",
                        arguments={"item_type": "file", "file_category": cat},
                        target_ref="selected_folder",
                        entity_kind="folder",
                    )
                return ParsedFileCommand(
                    intent="list_directory",
                    arguments={"location": loc, "item_type": "file", "file_category": cat},
                )

        # 2. Reveal / containing folder
        if re.fullmatch(r"show\s+(?:this|the\s+selected|selected)\s+(?:file|folder|document|item)\s+in\s+(?:file\s+)?explorer", cf):
            return ParsedFileCommand(intent="reveal_in_explorer", target_ref="selected_file")

        if re.fullmatch(r"open\s+(?:the\s+)?containing\s+folder", cf):
            return ParsedFileCommand(
                intent="open_file_or_folder",
                arguments={"containing_folder": True},
                target_ref="selected_file",
            )

        # 3. Open project/folder in installed editor ("Open FRIDAY in VS Code", "Open it in VS Code")
        m_editor = re.fullmatch(
            r"(?:open|launch)\s+(?P<target>.+?)\s+in\s+(?P<editor>vs\s*code|vscode|visual\s+studio\s+code|antigravity(?:\s+ide)?|notepad\+\+|pycharm|cursor)",
            cleaned,
            re.IGNORECASE,
        )
        if m_editor:
            raw_target = m_editor.group("target").strip()
            editor = m_editor.group("editor").strip()
            if cls._UNSAFE_CONNECTOR_RE.search(raw_target):
                return None
            t_ref, t_kind = cls._classify_context_ref(raw_target)
            if t_ref is not None:
                return ParsedFileCommand(
                    intent="open_folder_in_editor",
                    arguments={"editor_name": editor},
                    target_ref="created_folder" if t_ref == "created_folder" else "selected_folder",
                    entity_kind="folder",
                )
            return ParsedFileCommand(
                intent="open_folder_in_editor",
                arguments={"editor_name": editor, "location": cls._clean_location(raw_target)},
                entity_kind="folder",
            )

        # 4. File & folder creation (unified attribute extractor)
        created_cmd = cls._extract_create_intent(cleaned)
        if created_cmd is not None:
            return created_cmd

        # 5. Copy / Move / Rename / Recycle Bin (including slot-filling when target destination/new_name missing!)
        m_copy_full = re.fullmatch(r"copy\s+(?P<src>.+?)\s+to\s+(?P<dest>.+)", cleaned, re.IGNORECASE)
        if m_copy_full:
            src_raw, dest_raw = m_copy_full.group("src").strip(), m_copy_full.group("dest").strip()
            if cls._UNSAFE_CONNECTOR_RE.search(src_raw) or cls._UNSAFE_CONNECTOR_RE.search(dest_raw):
                return None
            dest_loc = cls._clean_location(dest_raw)
            if src_raw.casefold() in cls.FILE_CONTEXT_REFS:
                return ParsedFileCommand(intent="copy_file_or_folder", target_ref="selected_file", destination_location=dest_loc)
            return ParsedFileCommand(intent="copy_file_or_folder", search_query=cls._clean_query_noun(src_raw), destination_location=dest_loc)

        m_copy_no_dest = re.fullmatch(r"copy\s+(?P<src>.+)", cleaned, re.IGNORECASE)
        if m_copy_no_dest:
            src_raw = m_copy_no_dest.group("src").strip()
            if cls._UNSAFE_CONNECTOR_RE.search(src_raw):
                return None
            if src_raw.casefold() in cls.FILE_CONTEXT_REFS:
                return ParsedFileCommand(intent="copy_file_or_folder", target_ref="selected_file", missing_slots=("destination_location",))
            return ParsedFileCommand(intent="copy_file_or_folder", search_query=cls._clean_query_noun(src_raw), missing_slots=("destination_location",))

        m_move_bin = re.fullmatch(r"move\s+(?P<src>.+?)\s+to\s+(?:the\s+)?recycle\s+bin", cleaned, re.IGNORECASE)
        if m_move_bin:
            src_raw = m_move_bin.group("src").strip()
            if cls._UNSAFE_CONNECTOR_RE.search(src_raw):
                return None
            if src_raw.casefold() in cls.FILE_CONTEXT_REFS:
                return ParsedFileCommand(intent="prepare_recycle_file", target_ref="selected_file")
            return ParsedFileCommand(intent="prepare_recycle_file", search_query=cls._clean_query_noun(src_raw))

        m_move_full = re.fullmatch(r"move\s+(?P<src>.+?)\s+to\s+(?P<dest>.+)", cleaned, re.IGNORECASE)
        if m_move_full:
            src_raw, dest_raw = m_move_full.group("src").strip(), m_move_full.group("dest").strip()
            if cls._UNSAFE_CONNECTOR_RE.search(src_raw) or cls._UNSAFE_CONNECTOR_RE.search(dest_raw):
                return None
            dest_loc = cls._clean_location(dest_raw)
            if src_raw.casefold() in cls.FILE_CONTEXT_REFS:
                return ParsedFileCommand(intent="prepare_move_file", target_ref="selected_file", destination_location=dest_loc)
            return ParsedFileCommand(intent="prepare_move_file", search_query=cls._clean_query_noun(src_raw), destination_location=dest_loc)

        m_move_no_dest = re.fullmatch(r"move\s+(?P<src>.+)", cleaned, re.IGNORECASE)
        if m_move_no_dest:
            src_raw = m_move_no_dest.group("src").strip()
            if cls._UNSAFE_CONNECTOR_RE.search(src_raw):
                return None
            if src_raw.casefold() in cls.FILE_CONTEXT_REFS:
                return ParsedFileCommand(intent="prepare_move_file", target_ref="selected_file", missing_slots=("destination_location",))
            return ParsedFileCommand(intent="prepare_move_file", search_query=cls._clean_query_noun(src_raw), missing_slots=("destination_location",))

        m_rename_full = re.fullmatch(r"rename\s+(?P<src>.+?)\s+to\s+(?P<new_name>.+)", cleaned, re.IGNORECASE)
        if m_rename_full:
            src_raw, new_name = m_rename_full.group("src").strip(), m_rename_full.group("new_name").strip(" \"'")
            if cls._UNSAFE_CONNECTOR_RE.search(src_raw):
                return None
            if src_raw.casefold() in cls.FILE_CONTEXT_REFS:
                return ParsedFileCommand(intent="prepare_rename_file", arguments={"new_name": new_name}, target_ref="selected_file")
            return ParsedFileCommand(intent="prepare_rename_file", arguments={"new_name": new_name}, search_query=cls._clean_query_noun(src_raw))

        m_rename_no_target = re.fullmatch(r"rename\s+(?P<src>.+)", cleaned, re.IGNORECASE)
        if m_rename_no_target:
            src_raw = m_rename_no_target.group("src").strip()
            if cls._UNSAFE_CONNECTOR_RE.search(src_raw):
                return None
            if src_raw.casefold() in cls.FILE_CONTEXT_REFS:
                return ParsedFileCommand(intent="prepare_rename_file", target_ref="selected_file", missing_slots=("new_name",))
            return ParsedFileCommand(intent="prepare_rename_file", search_query=cls._clean_query_noun(src_raw), missing_slots=("new_name",))

        m_delete = re.fullmatch(r"(?:delete|remove|trash|recycle)\s+(?P<target>.+)", cleaned, re.IGNORECASE)
        if m_delete:
            target = m_delete.group("target").strip()
            if cls._UNSAFE_CONNECTOR_RE.search(target):
                return None
            if target.casefold() in cls.FILE_CONTEXT_REFS:
                return ParsedFileCommand(intent="prepare_recycle_file", target_ref="selected_file")
            return ParsedFileCommand(intent="prepare_recycle_file", search_query=cls._clean_query_noun(target))

        # 6. Search commands
        if re.fullmatch(r"show\s+(?:my\s+)?recent\s+downloads", cf):
            return ParsedFileCommand(intent="search_files", arguments={"query": "", "location": "downloads", "sort_by": "latest"})

        m_search = re.fullmatch(r"(?:find|search(?:\s+for)?)\s+(?P<body>.+)", cleaned, re.IGNORECASE)
        if m_search:
            body = m_search.group("body").strip()
            if cls._UNSAFE_CONNECTOR_RE.search(body):
                return None
            location: Optional[str] = None
            m_loc = cls._LOCATION_TAIL_RE.match(body)
            if m_loc:
                head = m_loc.group("head").strip()
                location = cls._clean_location(m_loc.group("loc"))
            else:
                head = body

            head_cf = head.casefold()
            if re.fullmatch(r"(?:all\s+)?files\s+modified\s+today", head_cf):
                return ParsedFileCommand(
                    intent="search_files",
                    arguments={"query": "", **({"location": location} if location else {}), "item_type": "file", "sort_by": "latest"},
                    modified_window="today",
                )
            if re.fullmatch(r"recently\s+modified\s+documents?", head_cf):
                return ParsedFileCommand(
                    intent="search_files",
                    arguments={"query": "", "location": location or "documents", "file_category": "documents", "item_type": "file", "sort_by": "latest"},
                    modified_window="recent",
                )

            cat, rem_q = cls._detect_spoken_category(head)
            if cat:
                args = {"query": rem_q, "file_category": cat, "item_type": "file"}
                if location:
                    args["location"] = location
                return ParsedFileCommand(intent="search_files", arguments=args)

            m_folder = re.fullmatch(r"(?:a\s+)?folder\s+(?:called|named)\s+(?P<fname>.+)", head, re.IGNORECASE)
            if m_folder:
                args = {"query": m_folder.group("fname").strip(" \"'"), "item_type": "folder"}
                if location:
                    args["location"] = location
                return ParsedFileCommand(intent="search_files", arguments=args)

            m_latest = re.fullmatch(r"(?:the\s+)?latest(?:\s+version\s+of)?\s+(?P<q>.+)", head, re.IGNORECASE)
            if m_latest:
                q = cls._clean_query_noun(m_latest.group("q"))
                args = {"query": q, "sort_by": "latest"}
                if location:
                    args["location"] = location
                return ParsedFileCommand(intent="search_files", arguments=args)

            if re.search(r"\bproject\b", head_cf):
                q = re.sub(r"^(?:my|the)\s+", "", head, flags=re.IGNORECASE)
                q = re.sub(r"\s+project$", "", q, flags=re.IGNORECASE).strip()
                return ParsedFileCommand(intent="search_files", arguments={"query": q, "location": "projects_root", "item_type": "folder"})

            q = cls._clean_query_noun(head)
            args = {"query": q}
            if location:
                args["location"] = location
            return ParsedFileCommand(intent="search_files", arguments=args)

        # 7. Intelligent Document, Folder & Drive Opening (BEFORE open_application!)
        m_open = re.fullmatch(r"(?:open|show)\s+(?P<target>.+)", cleaned, re.IGNORECASE)
        if m_open:
            raw_target = m_open.group("target").strip()
            t_cf = raw_target.casefold()
            if cls._UNSAFE_CONNECTOR_RE.search(raw_target):
                return None

            # 7a. Explicit Drive ("Open D drive", "Open Drive D", "Open D colon", "Open V drive")
            drv_only = cls._normalize_drive_token(raw_target)
            if drv_only is not None:
                return ParsedFileCommand(
                    intent="open_file_or_folder",
                    arguments={"location": drv_only, "item_type": "folder"},
                )

            # 7b. Contextual selected/created folder or file
            if t_cf not in ("it", "that", "that one"):
                ctx_ref, ctx_kind = cls._classify_context_ref(raw_target)
                if ctx_ref is not None:
                    return ParsedFileCommand(
                        intent="open_file_or_folder",
                        target_ref=ctx_ref,
                        entity_kind=ctx_kind,
                    )

            # 7c. Folder/File/Document inside another drive or folder ("Open Project folder in D drive", "Open the PDF in Downloads")
            m_nested = cls._LOCATION_TAIL_RE.match(raw_target)
            if m_nested:
                head = m_nested.group("head").strip()
                loc_clean = cls._clean_location(m_nested.group("loc"))
                head_cf = head.casefold()

                if re.search(r"\b(?:folder|directory)\b", head_cf):
                    q = re.sub(r"^(?:my|the|a|an)\s+", "", head, flags=re.IGNORECASE)
                    q = re.sub(r"^(?:folder|directory)\s+(?:called\s+|named\s+)?", "", q, flags=re.IGNORECASE)
                    q = re.sub(r"\s+(?:folder|directory)$", "", q, flags=re.IGNORECASE).strip()
                    return ParsedFileCommand(
                        intent="open_file_or_folder",
                        arguments={"query": q, "location": loc_clean, "item_type": "folder"},
                        search_query=q,
                        search_location=loc_clean,
                        entity_kind="folder",
                    )

                cat, rem_q = cls._detect_spoken_category(head)
                if cat:
                    return ParsedFileCommand(
                        intent="open_file_or_folder",
                        arguments={"query": rem_q, "file_category": cat, "location": loc_clean, "item_type": "file"},
                        entity_kind="file",
                    )

                if cls._KNOWN_EXTENSION_RE.search(head) or head_cf.endswith(" notes"):
                    return ParsedFileCommand(
                        intent="open_file_or_folder",
                        arguments={"query": cls._clean_query_noun(head), "location": loc_clean},
                    )

            # 7d. Known folders directly ("Open Downloads", "Open Desktop")
            if t_cf in cls.KNOWN_FOLDER_NAMES:
                return ParsedFileCommand(
                    intent="open_file_or_folder",
                    arguments={"location": cls._clean_location(raw_target), "item_type": "folder"},
                    entity_kind="folder",
                )

            # 7d-bis. Prefix or suffix folder/directory specifications:
            # "Open folder Project X", "Open the folder Project X", "Open the folder called Project X",
            # "Open Project X folder", "Open the Project X folder", "Open my Project X folder".
            m_folder_spec = re.fullmatch(
                r"(?:(?:the|my|a)\s+)?(?:folder|directory)\s+(?:(?:called|named)\s+)?(?P<q_prefix>.+)"
                r"|(?:(?:the|my|a)\s+)?(?P<q_suffix>.+?)\s+(?:folder|directory)",
                raw_target,
                re.IGNORECASE,
            )
            if m_folder_spec:
                q_raw = (m_folder_spec.group("q_prefix") or m_folder_spec.group("q_suffix") or "").strip(" \"'")
                q_cf = q_raw.casefold()
                if q_cf in cls.KNOWN_FOLDER_NAMES or q_cf in ("project", "projects"):
                    return ParsedFileCommand(
                        intent="open_file_or_folder",
                        arguments={"location": cls._clean_location(raw_target), "item_type": "folder"},
                        entity_kind="folder",
                    )
                if q_raw:
                    return ParsedFileCommand(
                        intent="open_file_or_folder",
                        arguments={"query": q_raw, "item_type": "folder"},
                        search_query=q_raw,
                        entity_kind="folder",
                    )

            # 7d-ter. Prefix file/document specifications ("Open file Notes.txt", "Open the file called main")
            # Guard: never hijack Windows "File Explorer" as a file named Explorer.
            m_file_prefix = (
                None
                if t_cf in ("file explorer", "the file explorer", "my file explorer")
                else re.fullmatch(
                    r"(?:(?:the|my|a)\s+)?(?:file|document)\s+(?:(?:called|named)\s+)?(?P<q>.+)",
                    raw_target,
                    re.IGNORECASE,
                )
            )
            if m_file_prefix:
                q_file = m_file_prefix.group("q").strip(" \"'")
                if q_file:
                    return ParsedFileCommand(
                        intent="open_file_or_folder",
                        arguments={"query": q_file, "item_type": "file"},
                        search_query=q_file,
                        entity_kind="file",
                    )

            # 7e. "... project" ("Open my FRIDAY project", "Open my portfolio project")
            if t_cf.endswith(" project"):
                q = re.sub(r"^(?:my|the)\s+", "", raw_target, flags=re.IGNORECASE)
                q = re.sub(r"\s+project$", "", q, flags=re.IGNORECASE).strip()
                if q.casefold() == "friday":
                    return ParsedFileCommand(intent="open_file_or_folder", arguments={"location": "friday_project", "item_type": "folder"})
                return ParsedFileCommand(
                    intent="open_file_or_folder",
                    arguments={"query": q, "location": "projects_root", "item_type": "folder"},
                )

            # 7f. "latest ..." ("Open my latest resume", "Open the latest AIML PDF")
            m_latest_open = re.fullmatch(
                r"(?:my\s+|the\s+)?latest(?:\s+version\s+of)?\s+(?P<q>.+)",
                raw_target,
                re.IGNORECASE,
            )
            if m_latest_open:
                inner = m_latest_open.group("q").strip()
                cat, rem_q = cls._detect_spoken_category(inner)
                if cat:
                    return ParsedFileCommand(
                        intent="open_file_or_folder",
                        arguments={"query": rem_q, "file_category": cat, "item_type": "file", "sort_by": "latest"},
                    )
                return ParsedFileCommand(
                    intent="open_file_or_folder",
                    arguments={"query": cls._clean_query_noun(inner), "sort_by": "latest"},
                )

            # 7g. Spoken extension/document type ("Open the AIML PDF", "Open my Resume PDF", "Open the Excel file called expenses")
            cat, rem_q = cls._detect_spoken_category(raw_target)
            if cat:
                return ParsedFileCommand(
                    intent="open_file_or_folder",
                    arguments={"query": rem_q, "file_category": cat, "item_type": "file"},
                )

            # 7h. Explicit filename with extension ("Open Resume.pdf")
            if cls._KNOWN_EXTENSION_RE.search(raw_target):
                return ParsedFileCommand(
                    intent="open_file_or_folder",
                    arguments={"query": cls._clean_query_noun(raw_target)},
                )

            # 7i. General notes document phrase ("Open the machine learning notes")
            if t_cf.endswith(" notes"):
                return ParsedFileCommand(
                    intent="open_file_or_folder",
                    arguments={"query": cls._clean_query_noun(raw_target)},
                )

        return None
