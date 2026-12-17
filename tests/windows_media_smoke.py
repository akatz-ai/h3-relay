"""Exercise both complete and incomplete Windows x64 installs with an empty PATH."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types

import av

# Load the same source preparation code without starting ComfyUI or loading models.
package = types.ModuleType("relay_media_test")
package.__path__ = [str(Path(__file__).resolve().parents[1] / "h3_relay")]
sys.modules[package.__name__] = package
from relay_media_test.local_paths import child_path
from relay_media_test.media_tools import find_media_tool, require_media_tool
from relay_media_test.source_media import prepare_source


def check_preparation(clip, output):
    for limit, count in ((None, 24), (12, 12)):
        assert prepare_source(str(clip), str(output), "480", limit, True) == (96, 160)
        with av.open(str(output)) as src:
            assert src.streams.video[0].average_rate == 24
            assert len(list(src.decode(video=0))) == count
        with av.open(str(output)) as src:
            samples = sum(frame.samples for frame in src.decode(audio=0))
            # Matroska timestamps round to milliseconds. The node slices the
            # final PCM packet to the source timeline after reading this file.
            if limit is None:
                assert samples == 24000
            else:
                assert 12000 - 24 <= samples < 12000 + 1024


if __name__ == "__main__":
    assert sys.platform == "win32"
    os.environ["PATH"] = ""
    with tempfile.TemporaryDirectory(prefix="h3 relay ") as directory:
        clip = child_path(directory, "source clip.mkv")
        assert child_path(directory, clip) == clip
        for name in (r"..\outside.mkv", r"C:relative.mkv", "clip.mkv:stream", r"\\server\share\clip.mkv"):
            try:
                child_path(directory, name)
            except ValueError:
                continue
            raise AssertionError(f"Unexpected Windows path accepted: {name}")
        if "--no-binaries" in sys.argv:
            assert not find_media_tool("ffprobe") and not find_media_tool("ffmpeg")
            # Reuse the clip made in the complete-install step.
            clip = Path(sys.argv[2])
        else:
            subprocess.run([require_media_tool("ffmpeg"), "-v", "error", "-f", "lavfi",
                            "-i", "color=s=96x160:r=30", "-f", "lavfi", "-i",
                            "sine=frequency=440:sample_rate=24000", "-t", "1",
                            "-c:v", "ffv1", "-c:a", "pcm_s16le", str(clip)], check=True)
            stream = json.loads(subprocess.check_output([require_media_tool("ffprobe"), "-v", "error",
                                "-select_streams", "v:0", "-show_streams", "-of", "json", str(clip)]))["streams"][0]
            assert (stream["width"], stream["height"], stream["codec_name"]) == (96, 160, "ffv1")
            if len(sys.argv) > 1:
                Path(sys.argv[1]).write_bytes(clip.read_bytes())
        check_preparation(clip, Path(directory) / "prepared clip.mkv")
