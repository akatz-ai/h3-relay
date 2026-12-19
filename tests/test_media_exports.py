"""Real Relay video, audio and cache regression checks on CPU."""
import ast
from fractions import Fraction
import hashlib
from pathlib import Path
import tempfile
import unittest

import av
import numpy as np
import torch

from h3_relay import nodes
from h3_relay.portable_video import read_generated_wav, write_history
from h3_relay.review_revision import REVIEW_IMPLEMENTATION
from h3_relay.vendor.context_loop import chain_nodes as chain


ROOT = Path(__file__).resolve().parents[1] / "h3_relay"


class MediaExports(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="H3 media ")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_stereo_interpolation_and_reencode(self):
        source = str(self.root / "silent.mp4")
        final = str(self.root / "audio.mp4")
        compressed = str(self.root / "compressed.mp4")
        wav = str(self.root / "generated.wav")
        wave = torch.sin(torch.arange(12000) * .1) * .5
        stereo = torch.stack([wave, -wave])[None]
        chain._write_wav({"sample_rate": 24000, "waveform": stereo}, wav)
        pcm, rate = read_generated_wav(wav)
        np.testing.assert_allclose(pcm, stereo[0].numpy(), atol=.00004)
        chain._write_segment_video(torch.rand(24, 32, 32, 3), source, 48, 18, {"h3_seed": "33"})
        nodes._mux_interpolation_audio(
            source, final, {"waveform": torch.from_numpy(pcm)[None], "sample_rate": rate}, 24, 48)
        nodes._transcode_video(final, compressed, 24)
        for path in (final, compressed):
            with av.open(path) as src:
                self.assertEqual(src.metadata["h3_seed"], "33")
                self.assertEqual([frame.time_base * frame.pts for frame in src.decode(video=0)],
                                 [Fraction(i, 48) for i in range(24)])
            with av.open(path) as src:
                audio = src.streams.audio[0]
                self.assertEqual(audio.layout.name, "stereo")
                self.assertAlmostEqual(float(audio.duration * audio.time_base), .5, delta=.001)
                decoded = np.concatenate([frame.to_ndarray() for frame in src.decode(audio)], axis=1)
                self.assertGreater(np.corrcoef(decoded[0, :12000], pcm[0])[0, 1], .98)

    def test_join_at_delivered_rate_and_blend_at_native_rate(self):
        clips = [str(self.root / f"clip {i}.mp4") for i in range(2)]
        joined = str(self.root / "joined.mp4")
        for i, path in enumerate(clips):
            chain._write_steer_enhanced_segment(
                torch.full((12, 32, 32, 3), float(i)),
                {"sample_rate": 24000, "waveform": torch.zeros(1, 1, 6000)}, path, 48, 18, {})
        chain._pyav_concat_video(clips, [12, 12], joined, {}, 48)
        with av.open(joined) as src:
            self.assertEqual([frame.pts * frame.time_base for frame in src.decode(video=0)],
                             [Fraction(i, 48) for i in range(24)])
        records = [{"path": path, "input_frames": 12, "blend_frames": i * 2}
                   for i, path in enumerate(clips)]
        blended = str(self.root / "blend.mp4")
        chain._pyav_blend_video(records, blended, {}, 22, 18)
        with av.open(blended) as src:
            self.assertEqual(src.streams.video[0].average_rate, 24)
            levels = [frame.to_ndarray(format="rgb24").mean() for frame in src.decode(video=0)]
            self.assertEqual(len(levels), 22)
            np.testing.assert_allclose(levels[9:13], [0, 85, 170, 255], atol=6)

    def test_history_failure_does_not_clobber_or_leave_partial_file(self):
        path = self.root / "history.mkv"
        with self.assertRaises(ValueError):
            write_history(path, [], 32, 32)
        self.assertFalse(path.exists())
        path.write_bytes(b"prior history")
        with self.assertRaises(FileExistsError):
            write_history(path, [], 32, 32)
        self.assertEqual(path.read_bytes(), b"prior history")


class RegistryContracts(unittest.TestCase):
    def test_review_cache_revision_matches_sources(self):
        source = b"".join((ROOT / name).read_bytes().replace(b"\r\n", b"\n")
                          for name in ("window_review.py", "toolkit.py"))
        self.assertEqual(hashlib.sha256(source).hexdigest(), REVIEW_IMPLEMENTATION,
                         "Update review_revision.py when the review implementation changes")

    def test_no_subprocess_or_environment_lookups(self):
        for path in ROOT.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    self.assertNotIn("subprocess", [alias.name for alias in node.names], path)
                if isinstance(node, ast.ImportFrom):
                    self.assertNotEqual(node.module, "subprocess", path)
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    if node.value.id == "os":
                        self.assertNotIn(node.attr, ("environ", "getenv", "system", "popen"), path)
