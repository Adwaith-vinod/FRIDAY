from desktop.file_manager import FileManager
from tools.registry import (
    PermissionLevel,
    Tool,
    ToolRegistry,
)


def register_file_tools(
    registry: ToolRegistry,
    manager: FileManager,
):
    """Register READ_ONLY, SAFE_ACTION, and CONFIRMATION_REQUIRED file tools."""

    registry.register(
        Tool(
            name="resolve_known_folder",
            description="Resolve a standard Windows folder or configured project directory path.",
            parameters={
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                },
                "required": ["location"],
                "additionalProperties": False,
            },
            handler=manager.resolve_known_folder,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="search_files",
            description=(
                "Search for files or folders across Windows Known Folders "
                "and configured project directories using bounded traversal."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "location": {"type": "string"},
                    "explicit_path": {"type": "string"},
                    "extensions": {"type": "array"},
                    "file_category": {"type": "string"},
                    "item_type": {"type": "string"},
                    "modified_after_ts": {"type": "number"},
                    "sort_by": {"type": "string"},
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=manager.search_files,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="list_directory",
            description="List files and subfolders in an accessible folder or drive with bounded output.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "location": {"type": "string"},
                    "item_type": {"type": "string"},
                    "extensions": {"type": "array"},
                    "file_category": {"type": "string"},
                    "sort_by": {"type": "string"},
                    "max_entries": {"type": "integer"},
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=manager.list_directory,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="get_file_info",
            description="Retrieve file size, modification timestamp, file type, or bounded folder size and count.",
            parameters={
                "type": "object",
                "properties": {
                    "target_path": {"type": "string"},
                    "location": {"type": "string"},
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=manager.get_file_info,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="open_file_or_folder",
            description="Open an accessible folder, drive, or safe ordinary document in its default Windows application.",
            parameters={
                "type": "object",
                "properties": {
                    "target_path": {"type": "string"},
                    "location": {"type": "string"},
                    "query": {"type": "string"},
                    "extensions": {"type": "array"},
                    "file_category": {"type": "string"},
                    "item_type": {"type": "string"},
                    "sort_by": {"type": "string"},
                    "containing_folder": {"type": "boolean"},
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=manager.open_item,
            permission=PermissionLevel.SAFE_ACTION,
        )
    )

    registry.register(
        Tool(
            name="open_folder_in_editor",
            description="Open a project or folder in a validated installed editor such as VS Code or Antigravity.",
            parameters={
                "type": "object",
                "properties": {
                    "editor_name": {"type": "string"},
                    "target_path": {"type": "string"},
                    "location": {"type": "string"},
                },
                "required": ["editor_name"],
                "additionalProperties": False,
            },
            handler=manager.open_in_editor,
            permission=PermissionLevel.SAFE_ACTION,
        )
    )

    registry.register(
        Tool(
            name="reveal_in_explorer",
            description="Highlight a file or folder in Windows File Explorer.",
            parameters={
                "type": "object",
                "properties": {
                    "target_path": {"type": "string"},
                },
                "required": ["target_path"],
                "additionalProperties": False,
            },
            handler=manager.reveal_in_explorer,
            permission=PermissionLevel.SAFE_ACTION,
        )
    )

    registry.register(
        Tool(
            name="create_folder",
            description="Create a new folder in an accessible non-protected directory.",
            parameters={
                "type": "object",
                "properties": {
                    "folder_name": {"type": "string"},
                    "parent_path": {"type": "string"},
                    "location": {"type": "string"},
                    "use_default_name": {"type": "boolean"},
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=manager.create_folder,
            permission=PermissionLevel.SAFE_ACTION,
        )
    )

    registry.register(
        Tool(
            name="create_empty_file",
            description="Create a new empty file without overwriting any existing file.",
            parameters={
                "type": "object",
                "properties": {
                    "file_name": {"type": "string"},
                    "parent_path": {"type": "string"},
                    "location": {"type": "string"},
                },
                "required": ["file_name"],
                "additionalProperties": False,
            },
            handler=manager.create_empty_file,
            permission=PermissionLevel.SAFE_ACTION,
        )
    )

    registry.register(
        Tool(
            name="copy_file_or_folder",
            description="Copy an ordinary file or folder to a destination folder without overwriting.",
            parameters={
                "type": "object",
                "properties": {
                    "source_path": {"type": "string"},
                    "destination_dir": {"type": "string"},
                    "destination_location": {"type": "string"},
                    "new_name": {"type": "string"},
                },
                "required": ["source_path"],
                "additionalProperties": False,
            },
            handler=manager.copy_item,
            permission=PermissionLevel.SAFE_ACTION,
        )
    )

    registry.register(
        Tool(
            name="prepare_move_file",
            description="Validate and inspect source and destination before requesting move confirmation.",
            parameters={
                "type": "object",
                "properties": {
                    "source_path": {"type": "string"},
                    "destination_dir": {"type": "string"},
                    "destination_location": {"type": "string"},
                },
                "required": ["source_path"],
                "additionalProperties": False,
            },
            handler=manager.prepare_move_item,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="move_file_or_folder",
            description="Move a confirmed file or folder to a validated destination without overwriting.",
            parameters={
                "type": "object",
                "properties": {
                    "source_path": {"type": "string"},
                    "destination_path": {"type": "string"},
                    "expected_identity": {"type": "object"},
                },
                "required": ["source_path", "destination_path"],
                "additionalProperties": False,
            },
            handler=manager.move_item,
            permission=PermissionLevel.CONFIRMATION_REQUIRED,
        )
    )

    registry.register(
        Tool(
            name="prepare_rename_file",
            description="Validate a rename target before requesting user confirmation.",
            parameters={
                "type": "object",
                "properties": {
                    "source_path": {"type": "string"},
                    "new_name": {"type": "string"},
                },
                "required": ["source_path", "new_name"],
                "additionalProperties": False,
            },
            handler=manager.prepare_rename_item,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="rename_file_or_folder",
            description="Rename a confirmed file or folder safely without overwriting.",
            parameters={
                "type": "object",
                "properties": {
                    "source_path": {"type": "string"},
                    "destination_path": {"type": "string"},
                    "expected_identity": {"type": "object"},
                },
                "required": ["source_path", "destination_path"],
                "additionalProperties": False,
            },
            handler=manager.rename_item,
            permission=PermissionLevel.CONFIRMATION_REQUIRED,
        )
    )

    registry.register(
        Tool(
            name="prepare_recycle_file",
            description="Validate a file or folder before requesting confirmation to move it to the Recycle Bin.",
            parameters={
                "type": "object",
                "properties": {
                    "source_path": {"type": "string"},
                },
                "required": ["source_path"],
                "additionalProperties": False,
            },
            handler=manager.prepare_recycle_item,
            permission=PermissionLevel.READ_ONLY,
        )
    )

    registry.register(
        Tool(
            name="recycle_file_or_folder",
            description="Move a confirmed file or folder to the Windows Recycle Bin (never permanent delete).",
            parameters={
                "type": "object",
                "properties": {
                    "source_path": {"type": "string"},
                    "expected_identity": {"type": "object"},
                },
                "required": ["source_path"],
                "additionalProperties": False,
            },
            handler=manager.recycle_item,
            permission=PermissionLevel.CONFIRMATION_REQUIRED,
        )
    )
