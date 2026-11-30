"""Resolve Relay's media executables without modifying ComfyUI's PATH."""
import shutil
import sys
from importlib.util import find_spec
from pathlib import Path


def find_media_tool(name):
    if sys.platform == "win32":
        package = find_spec("ffmpeg_binaries")
        if package and package.origin:
            binary = Path(package.origin).parent / "binaries" / "bin" / (name + ".exe")
            if binary.is_file():
                return str(binary)
    return shutil.which(name)


def require_media_tool(name):
    binary = find_media_tool(name)
    if binary:
        return binary
    if sys.platform == "win32":
        raise RuntimeError(f"H3 Relay could not find {name}. Reinstall H3 Relay with ComfyUI Manager and restart ComfyUI.")
    raise RuntimeError(f"H3 Relay requires {name} on PATH.")
