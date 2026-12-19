from tools.executor import ToolResult


class ResponseFormatter:

    _NUMBER_WORDS = {
        1: "one",
        2: "two",
        3: "three",
        4: "four",
        5: "five",
    }

    @classmethod
    def _number_word(cls, count: int) -> str:
        return cls._NUMBER_WORDS.get(count, str(count))

    @staticmethod
    def format(result: ToolResult) -> str:
        if not result.success:
            err = (result.error or "").lower()
            if "expired" in err:
                return "That confirmation has expired."
            return "I couldn't complete that request."

        data = result.data

        if not isinstance(data, dict):
            return "I couldn't interpret the result."

        tool_name = result.tool_name

        if tool_name == "open_application":
            return ResponseFormatter._format_application(data)

        if tool_name in (
            "minimize_window",
            "maximize_window",
            "restore_window",
            "focus_window",
            "prepare_close_window",
            "close_window",
            "show_desktop",
            "switch_previous_window",
        ):
            return ResponseFormatter._format_window_action(tool_name, data)

        if tool_name in (
            "resolve_known_folder",
            "search_files",
            "list_directory",
            "get_file_info",
            "open_file_or_folder",
            "open_folder_in_editor",
            "reveal_in_explorer",
            "create_folder",
            "create_empty_file",
            "copy_file_or_folder",
            "prepare_move_file",
            "move_file_or_folder",
            "prepare_rename_file",
            "rename_file_or_folder",
            "prepare_recycle_file",
            "recycle_file_or_folder",
        ):
            return ResponseFormatter._format_file_action(tool_name, data)

        if tool_name == "get_current_time":
            time = data.get("time")
            if time:
                return f"It's {time}."

        if tool_name == "get_current_date":
            date = data.get("date")
            day = data.get("day")
            if date and day:
                return f"Today is {day}, {date}."

        if tool_name == "get_battery_status":
            if not data.get("available"):
                return "Battery information is unavailable."

            percentage = data.get("percentage")
            if percentage is not None:
                return f"Your battery is at {percentage:g} percent."

        if tool_name == "get_cpu_usage":
            usage = data.get("usage_percent")
            if usage is not None:
                return f"CPU usage is currently {usage:g} percent."

        if tool_name == "get_ram_usage":
            usage = data.get("usage_percent")
            if usage is not None:
                return f"Memory usage is currently {usage:g} percent."

        if tool_name == "get_disk_usage":
            drive = data.get("drive")
            free_gib = data.get("free_gib")
            total_gib = data.get("total_gib")
            usage = data.get("usage_percent")
            if drive and free_gib is not None and total_gib is not None:
                return f"{drive} has {free_gib:g} GB free out of {total_gib:g} GB ({usage:g} percent used)."

        if tool_name == "get_active_window":
            if data.get("status") == "detected":
                application = data.get("application")
                if application:
                    return f"You're currently using {application}."

            return "I couldn't detect the active application."

        if tool_name == "list_open_applications":
            applications = data.get("applications", [])
            names = [
                app["application"]
                for app in applications
                if app.get("application")
            ]

            if not names:
                return "I couldn't detect any open applications."

            if len(names) == 1:
                return f"{names[0]} is open."

            names_text = ", ".join(names[:-1]) + " and " + names[-1]
            return f"{names_text} are open."

        return "I couldn't interpret the tool result."

    @staticmethod
    def _format_application(data: dict) -> str:
        status = data.get("status")

        name = (
            data.get("name")
            or data.get("application")
            or data.get("requested_name")
            or "that application"
        )

        if status == "launch_requested":
            if data.get("running_without_detected_window"):
                return f"{name} is running in the background. Requesting Windows to open it."
            if data.get("new_window"):
                return f"Opening a new {name} window."
            return f"Opening {name}."

        if status == "focused":
            return f"Bringing {name} to the front."

        if status == "already_focused":
            return f"{name} is already in focus."

        if status == "focus_unconfirmed":
            return "Windows didn't confirm the window switch."

        if status == "already_running":
            return f"{name} is already running."

        if status == "not_found":
            return f"I couldn't find {name}."

        if status == "broken_shortcut":
            return f"The application shortcut for {name} appears to be broken."

        if status == "clarification_required":
            if data.get("clarification_kind") == "window_selection":
                count = int(data.get("window_count", 2))
                return (
                    f"There are {ResponseFormatter._number_word(count)} "
                    f"{name} windows. Which one should I bring to the front?"
                )

            alternatives = data.get("alternatives", [])

            if len(alternatives) == 1:
                return f"Did you mean {alternatives[0]}?"

            if alternatives:
                choices = ", ".join(alternatives[:3])
                return f"Which application did you mean: {choices}?"

            return "Which application did you mean?"

        if status == "launch_cancelled":
            return "The application launch was canceled."

        if status == "elevation_required":
            return "Windows requires additional permission to open that application."

        if status == "permission_denied":
            return f"Permission was denied to open {name}."

        if status in ("failed", "launch_failed"):
            return f"I couldn't open {name}."

        if status == "invalid_request":
            return "Which application should I open?"

        return "I couldn't confirm the launch request."

    @staticmethod
    def _format_window_action(tool_name: str, data: dict) -> str:
        status = data.get("status")
        app = (
            data.get("application")
            or data.get("requested_name")
            or "that application"
        )

        if status == "minimized":
            return f"{app} is minimized."

        if status == "maximized":
            return f"{app} is maximized."

        if status == "restored":
            return f"{app} is restored."

        if status == "focused":
            if data.get("already_focused"):
                return f"{app} is already in focus."
            return f"Bringing {app} to the front."

        if status == "focus_unconfirmed":
            return "Windows didn't confirm the window switch."

        if status == "state_change_unconfirmed":
            return f"Windows didn't confirm the window change for {app}."

        if status == "window_not_found":
            return f"I couldn't find an open {app} window."

        if status == "window_unavailable":
            return "That window is no longer available."

        if status == "previous_window_unavailable":
            return "I couldn't find a previous application window to switch back to."

        if status == "clarification_required":
            count = int(data.get("window_count", 2))
            count_word = ResponseFormatter._number_word(count)
            if tool_name == "prepare_close_window":
                return f"There are {count_word} {app} windows. Which one should I close?"
            return f"There are {count_word} {app} windows. Which one did you mean?"

        if status == "confirmation_required":
            ordinal = data.get("ordinal_label")
            if ordinal:
                return f"Should I close the {ordinal} {app} window?"
            return f"Should I close {app}?"

        if status == "close_verified":
            return f"Closed {app}."

        if status == "close_requested":
            if data.get("ordinal_label"):
                return f"I've requested that {app} window to close."
            return f"I've requested {app} to close."

        if status == "close_failed":
            return f"I couldn't close {app}."

        if status == "desktop_shown":
            return "Showing the desktop."

        if status == "desktop_action_unconfirmed":
            return "I requested Windows to show the desktop, though I couldn't verify all windows minimized."

        if status == "desktop_action_failed":
            return "I couldn't show the desktop."

        if status == "window_action_failed":
            return f"I couldn't update the {app} window."

        if status == "invalid_request":
            return "Which application window did you mean?"

        return "I couldn't complete that window action."

    @staticmethod
    def _format_size(num_bytes: int) -> str:
        if num_bytes < 1024:
            return f"{num_bytes} bytes"
        kb = num_bytes / 1024.0
        if kb < 1024.0:
            return f"{round(kb)} kilobytes"
        mb = kb / 1024.0
        if mb < 1024.0:
            return f"{mb:.1f} megabytes"
        gb = mb / 1024.0
        return f"{gb:.2f} gigabytes"

    @staticmethod
    def _format_file_action(tool_name: str, data: dict) -> str:
        from datetime import datetime

        status = data.get("status")
        name = data.get("name") or data.get("query") or "that item"

        if status == "found":
            if tool_name == "resolve_known_folder":
                return f"{name} is located at {data.get('path', '')}."
            entries = data.get("entries") or []
            if len(entries) == 1:
                entry = entries[0]
                parent = entry.get("parent_name")
                sort_by = data.get("sort_by")
                partial_note = " Search limits were reached, so results may be partial." if data.get("partial") else ""
                if sort_by == "latest":
                    loc = f" in {parent}" if parent else ""
                    return f"The most recently modified match is {entry['name']}{loc}.{partial_note}"
                if parent:
                    return f"I found {entry['name']} in {parent}.{partial_note}"
                return f"I found {entry['name']}.{partial_note}"
            if entries:
                entry = entries[0]
                parent = entry.get("parent_name")
                loc = f" in {parent}" if parent else ""
                return f"The most recently modified match is {entry['name']}{loc}."
            return f"I found {name}."

        if status == "multiple_matches":
            entries = data.get("entries") or []
            count = len(entries)
            count_word = ResponseFormatter._number_word(count)
            partial_note = " Results may be partial." if data.get("partial") else ""
            if tool_name == "search_files":
                q = data.get("query")
                if q:
                    return f"I found {count_word} matching items for {q}. Which one would you like?{partial_note}"
                loc = data.get("location")
                if loc:
                    return f"I found {count_word} items in {loc}. Which one would you like?{partial_note}"
                return f"I found {count_word} matching items. Which one would you like?{partial_note}"
            return f"I found {count_word} matching items. Which one would you like?"

        if status == "clarification_required":
            entries = data.get("entries") or []
            if len(entries) == 1:
                return f"Did you mean {entries[0]['name']}?"
            if entries:
                names = ", ".join(e["name"] for e in entries[:3])
                return f"I found multiple matches: {names}. Which one did you mean?"
            return data.get("message") or "Which file or folder did you mean?"

        if status == "not_found":
            searched = data.get("searched_locations") or []
            if searched and tool_name == "search_files":
                return f"I couldn't find any matching files in the searched folders."
            return f"I couldn't find {name}."

        if status == "partial_not_found":
            return (
                f"I searched within my safety limits but couldn't find a match for {name}. "
                "It may exist in an unsearched or restricted location."
            )

        if status == "drive_not_found":
            drv = data.get("drive") or "that drive"
            avail = data.get("available_drives") or []
            if avail:
                drives_str = ", ".join(d.rstrip("\\") for d in avail[:4])
                return f"I couldn't find {drv}. Available local drives are {drives_str}. Did you mean one of those?"
            return f"I couldn't find {drv}."

        if status == "folder_not_found":
            loc = data.get("location") or "that folder"
            return f"I couldn't find the {loc} folder."

        if status == "canceled":
            return "The file operation was canceled."

        if status == "listed":
            folder = data.get("name") or data.get("location") or "that folder"
            if len(folder) == 3 and folder.endswith(":\\"):
                folder = f"{folder[0]} drive"
            elif len(folder) == 2 and folder.endswith(":"):
                folder = f"{folder[0]} drive"
            total = int(data.get("total_count", 0))
            partial = bool(data.get("partial"))
            item_type = data.get("item_type", "any")
            file_cat = data.get("file_category") or ""
            entries = data.get("entries") or []
            noun = (
                "folders" if item_type == "folder"
                else (f"{file_cat.upper()} files" if file_cat else ("files" if item_type == "file" else "items"))
            )
            if total == 0:
                return f"There are no {noun} in {folder}."
            if total == 1:
                only_name = entries[0]["name"] if entries else "one item"
                single_noun = noun[:-1] if noun.endswith("s") else noun
                return f"I found one {single_noun} in {folder}: {only_name}."
            sample = ", ".join(e["name"] for e in entries[:3])
            count_txt = ResponseFormatter._number_word(total)
            suffix = ", and more" if partial or total > 3 else ""
            if sample:
                return f"I found {count_txt} {noun} in {folder}, including {sample}{suffix}."
            return f"I found {count_txt} {noun} in {folder}."

        if status == "info":
            size_b = int(data.get("size_bytes") or 0)
            size_text = ResponseFormatter._format_size(size_b)
            partial_note = " Note that some subfolders or links were skipped, so the size is partial." if data.get("partial") else ""
            if data.get("is_dir"):
                f_count = int(data.get("file_count") or 0)
                return f"{name} contains {f_count} files totaling {size_text}.{partial_note}"
            mod_ts = data.get("modified_ts")
            mod_str = ""
            if mod_ts:
                dt = datetime.fromtimestamp(float(mod_ts))
                mod_str = f", last modified on {dt.strftime('%d %B %Y at %I:%M %p')}"
            disk_b = data.get("disk_size_bytes")
            disk_str = (
                f" Logical size is {size_text} and disk usage is {ResponseFormatter._format_size(int(disk_b))}."
                if disk_b is not None and int(disk_b) != size_b
                else f" It is {size_text}."
            )
            ext = data.get("extension") or "file"
            return f"{name} is a {ext} item.{disk_str.lstrip()}{mod_str}."

        if status == "opened_file":
            return f"Opening {name}."
        if status == "opened_folder":
            return f"Opening the {name} folder."
        if status == "opened_in_editor":
            editor = data.get("editor") or "the editor"
            return f"Opening {name} in {editor}."
        if status == "revealed":
            return f"Showing {name} in File Explorer."
        if status in ("editor_not_found", "editor_unavailable"):
            editor = data.get("editor") or "that editor"
            return f"I couldn't locate {editor} in installed applications."
        if status == "unsafe_file_type":
            return f"I can't open {name} automatically because it's an executable or script type."
        if status == "unsafe_target":
            return data.get("message") or f"I can't act on {name} because it's a symbolic link or junction."
        if status == "protected_path":
            return data.get("message") or "That location is protected and cannot be modified."
        if status in ("invalid_name", "invalid_path", "invalid_operation"):
            return data.get("message") or "That file name or path isn't valid."
        if status == "created_folder":
            parent = data.get("parent_name")
            return f"Created the folder {name} in {parent}." if parent else f"Created the folder {name}."
        if status == "created_file":
            parent = data.get("parent_name")
            return f"Created {name} in {parent}." if parent else f"Created {name}."
        if status in ("already_exists", "destination_conflict"):
            return f"{name} already exists there, and I won't overwrite existing items."
        if status == "copied":
            dest = data.get("destination_name")
            return f"I've copied {name} to {dest}." if dest else f"I've copied {name}."
        if status == "confirmation_required":
            op = data.get("operation")
            if op == "move":
                return f"Should I move {name} to {data.get('destination_name', 'that folder')}?"
            if op == "rename":
                return f"Should I rename {name} to {data.get('new_name', 'the new name')}?"
            if op == "recycle":
                parent = data.get("parent_name")
                if data.get("is_dir"):
                    loc = f" from {parent}" if parent else ""
                    return f"Should I move the folder {name} and its contents{loc} to the Recycle Bin?"
                loc = f" from {parent}" if parent else ""
                return f"Should I move {name}{loc} to the Recycle Bin?"
            if data.get("reason") == "large_copy":
                return f"{name} is quite large to copy right away. Let's handle smaller batches cleanly."
            return f"Should I proceed with {name}?"
        if status == "moved":
            dest = data.get("destination_name")
            return f"Moved {name} to {dest}." if dest else f"Moved {name}."
        if status == "renamed":
            return f"Renamed {name} to {data.get('new_name', 'the new name')}."
        if status == "recycled":
            return f"{name} was moved to the Recycle Bin."
        if status == "recycle_cancelled":
            return f"Canceled moving {name} to the Recycle Bin."
        if status == "recycle_unconfirmed":
            return f"I attempted to move {name} to the Recycle Bin, but it still appears on disk."
        if status == "recycle_failed":
            return data.get("message") or f"I couldn't move {name} to the Recycle Bin."
        if status == "identity_changed":
            return f"The file {name} changed before execution, so I canceled the action."
        if status == "permission_denied":
            return f"Windows denied permission for {name}."
        if status == "open_failed":
            return f"I couldn't open {name}."

        return data.get("message") or "I couldn't complete that file operation."
