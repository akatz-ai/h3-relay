"""Exercise Windows media preparation and export with an empty PATH."""
import os
from pathlib import Path
import sys
import tempfile
import types

import av
import numpy as np

# Load the same source preparation code without starting ComfyUI or loading models.
package = types.ModuleType("relay_media_test")
package.__path__ = [str(Path(__file__).resolve().parents[1] / "h3_relay")]
sys.modules[package.__name__] = package
from relay_media_test.local_paths import child_path
from relay_media_test.portable_video import write_history, transcode_video
from relay_media_test.source_media import prepare_source


def make_source(path):
    with av.open(str(path), "w") as dst:
        video = dst.add_stream("ffv1", rate=30)
        video.width, video.height, video.pix_fmt = 96, 160, "yuv420p"
        audio = dst.add_stream("pcm_s16le", rate=24000)
        audio.layout = "mono"
        for i in range(30):
            image = np.full((160, 96, 3), i * 8, dtype=np.uint8)
            dst.mux(video.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
            samples = np.arange(800 * i, 800 * (i + 1))
            pcm = (8000 * np.sin(2 * np.pi * 440 * samples / 24000)).astype("<i2")
            frame = av.AudioFrame.from_ndarray(pcm[None], format="s16", layout="mono")
            frame.sample_rate = 24000
            dst.mux(audio.encode(frame))
        dst.mux(video.encode())
        dst.mux(audio.encode())


def check_exports(root):
    pixels = np.arange(32 * 32 * 3, dtype="<u2").reshape(32, 32, 3) * 17
    history = root / "continuation master.mkv"
    write_history(history, [pixels, pixels], 32, 32)
    with av.open(str(history)) as src:
        frames = list(src.decode(video=0))
        assert len(frames) == 2
        np.testing.assert_array_equal(frames[0].to_ndarray(format="rgb48le"), pixels)
    preview = root / "encoded preview.mp4"
    transcode_video(str(history), str(preview), 18)
    with av.open(str(preview)) as src:
        assert src.streams.video[0].codec_context.name == "h264"
        assert len(list(src.decode(video=0))) == 2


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
        make_source(clip)
        check_preparation(clip, Path(directory) / "prepared clip.mkv")
        check_exports(Path(directory))
