"""Run on Windows x64 after installing the node's requirements."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "h3_relay"))
from media_tools import require_media_tool

if __name__ == "__main__":
    assert sys.platform == "win32"
    os.environ["PATH"] = ""
    with tempfile.TemporaryDirectory(prefix="h3 relay ") as directory:
        clip = Path(directory) / "source clip.mkv"
        subprocess.run([require_media_tool("ffmpeg"), "-v", "error", "-f", "lavfi",
                        "-i", "color=s=96x160:r=24", "-frames:v", "12", "-c:v", "ffv1", str(clip)], check=True)
        stream = json.loads(subprocess.check_output([require_media_tool("ffprobe"), "-v", "error",
                            "-select_streams", "v:0", "-show_streams", "-of", "json", str(clip)]))["streams"][0]
        assert (stream["width"], stream["height"], stream["codec_name"]) == (96, 160, "ffv1")
