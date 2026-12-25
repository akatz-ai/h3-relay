"""Real Relay video, audio and cache regression checks on CPU."""
import ast
from fractions import Fraction
import hashlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image

import av
import numpy as np
import torch

from h3_relay import compat, nodes
from h3_relay.portable_video import read_generated_wav, write_history
from h3_relay.review_revision import REVIEW_SOURCE_SHA256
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

    def test_disable_metadata_applies_to_new_and_cached_sources(self):
        frames = torch.rand(12, 32, 32, 3)
        tags = {"prompt": "private", "workflow": "private", "h3_seed": "123"}
        old = str(self.root / "old.mp4")
        chain._write_segment_video(frames, old, 24, 18, tags)
        with av.open(old) as src:
            self.assertEqual(src.metadata["workflow"], "private")
        with patch.object(chain.comfy_args, "disable_metadata", True):
            new, remux, transcode, join, png = [str(self.root / f) for f in
                ("new.mp4", "sound.mp4", "transcode.mp4", "join.mp4", "frame.png")]
            chain._write_segment_video(frames, new, 24, 18, tags)
            chain._pyav_mux_audio(old, {"sample_rate": 24000, "waveform": torch.zeros(1, 1, 12000)},
                                  remux, 192, 12)
            nodes._transcode_video(old, transcode, 21)
            chain._pyav_concat_video([old], [12], join, tags)
            for path in (new, remux, transcode, join):
                with av.open(path) as src:
                    self.assertTrue(tags.keys().isdisjoint(src.metadata))
                    self.assertEqual(len(list(src.decode(video=0))), 12)
            chain._write_png(png, frames[0], 1, tags)
            with Image.open(png) as image:
                self.assertTrue(tags.keys().isdisjoint(image.info))
            self.assertEqual(chain._manifest_media_metadata({"run_name": "private"}), {})

    def test_private_archive_preserves_plan_and_leaves_older_graphs_untouched(self):
        plan = {"run_name": "test", "shots": []}
        with patch.object(chain.relay_cache, "cache_root", return_value=str(self.root)), \
                patch.object(chain.comfy_args, "disable_metadata", True):
            files = chain._run_archive_paths(plan)
            old = Path(files["workflow"])
            old.parent.mkdir(parents=True, exist_ok=True)
            old.write_text("previous")
            archives = chain._write_run_archives(plan, {"x": {}}, {"workflow": {"nodes": []}})
            self.assertEqual(set(archives), {"plan"})
            self.assertEqual(chain._available_run_archives(plan), archives)
            self.assertTrue(Path(files["plan"]).is_file())
            self.assertFalse(Path(files["api_prompt"]).exists())
            self.assertEqual(old.read_text(), "previous")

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
    def test_kernel_compatibility_preserves_external_replacements(self):
        upstream = SimpleNamespace(__name__="kitchen")
        fixed = SimpleNamespace()
        for name in compat._KERNELS:
            fn = SimpleNamespace(__module__="kitchen", __name__=name)
            setattr(upstream, name, SimpleNamespace(base_fn=fn))
            setattr(fixed, name, object())
        first, second = compat._KERNELS
        original = getattr(upstream, second)
        external = object()
        with patch.object(upstream, first, external), self.assertLogs(level="WARNING"):
            compat._install_if_original(upstream, fixed)
            self.assertIs(getattr(upstream, first), external)
            self.assertIs(getattr(upstream, second), original)
        compat._install_if_original(upstream, fixed)
        compat._install_if_original(upstream, fixed)
        for name in compat._KERNELS:
            self.assertIs(getattr(upstream, name), getattr(fixed, name))


    def test_review_cache_revision_matches_sources(self):
        source = b"".join((ROOT / name).read_bytes().replace(b"\r\n", b"\n")
                          for name in ("window_review.py", "toolkit.py"))
        self.assertEqual(hashlib.sha256(source).hexdigest(), REVIEW_SOURCE_SHA256,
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
