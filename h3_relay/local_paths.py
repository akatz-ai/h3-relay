"""Keep workflow-selected files and their existing parents inside ComfyUI roots."""
from pathlib import Path, PureWindowsPath


def child_path(root, *parts):
    """Resolve before I/O. A configured root can itself be a symlink."""
    root = Path(root).resolve()
    for part in parts:
        name = str(part)
        windows = PureWindowsPath(name)
        if (".." in windows.parts or str(windows.drive).startswith("\\\\")
                or (windows.drive and not Path(name).is_absolute())
                or ":" in name[len(windows.drive):] or "\x00" in name):
            raise ValueError("Relay files must stay inside ComfyUI storage")
    try:
        path = root.joinpath(*parts).resolve()
    except (OSError, RuntimeError) as error:
        raise ValueError("Cannot resolve Relay path") from error
    if path == root or not path.is_relative_to(root):
        raise ValueError("Relay path must stay inside ComfyUI storage")
    return path


def staged_npz(name):
    import folder_paths
    path = child_path(folder_paths.get_input_directory(), name)
    if path.suffix.lower() != ".npz" or not path.is_file():
        raise ValueError("Expected a regular NPZ file inside ComfyUI input")
    return path


def annotated_media(name):
    import folder_paths
    filename, directory = folder_paths.annotated_filepath(name)
    path = child_path(directory or folder_paths.get_input_directory(), filename)
    if not path.is_file():
        raise FileNotFoundError("No regular file at the annotated media path")
    return path
