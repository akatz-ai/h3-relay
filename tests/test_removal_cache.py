"""Raw checkpoint fidelity, prefix dependency rules, and stale-lock rejection."""
from module_fixture import load
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

m = load("removal_cache")


class CacheTests(unittest.TestCase):
    def test_window_seed_derivation_is_stable_distinct_and_bounded(self):
        self.assertEqual([m.window_seed(904234, i) for i in range(3)],
                         [904234, 904235, 904236])
        self.assertEqual([m.window_seed(1, i) for i in range(3)], [1, 2, 3])
        self.assertEqual([m.window_seed(m.MAX_SEED, i) for i in range(3)],
                         [m.MAX_SEED, 0, 1])
        seeds = [m.window_seed(904234, i) for i in range(100)]
        self.assertEqual(len(set(seeds)), 100)
        self.assertTrue(all(0 <= s <= m.MAX_SEED for s in seeds))
        self.assertTrue(all(m.window_seed(904235, i) != seeds[i] for i in range(100)))

    def test_seed_scheme_change_clears_old_hashed_checkpoint_controls(self):
        controls = json.dumps({'config_key': 'old-hash-scheme', 'windows': {
            '0': {'seed': '1384856719383077662', 'locked': True, 'record_id': 'old'}}})
        fresh, reset = m.controls_for_configuration(controls, self.scope, 'new-increment-scheme')
        self.assertTrue(reset)
        choices = m.plan(fresh, self.scope, 'new-increment-scheme', [0, 21], 22, 43,
                         904234, derive_seeds=True)
        self.assertEqual(choices, [{'seed': 904234, 'record_id': ''},
                                  {'seed': 904235, 'record_id': ''}])

    def test_master_change_resets_overrides_while_same_master_keeps_rerolls(self):
        def key(master):
            return m.configuration_key(self.frames, self.frames[:1],
                {'master_seed': str(master), 'seed_scheme': m.SEED_SCHEME}, {}, '18')
        original = key(123)
        record = m.save(self.scope, original, 0, 0, 22, 43,
                        m.window_seed(123, 0), [], self.frames, self.audio)
        controls = json.dumps({'config_key': original, 'windows': {
            '0': {'locked': True, 'record_id': record['record_id'], 'seed': record['seed']},
            '1': {'seed': '987'}}})
        unchanged, reset = m.controls_for_configuration(controls, self.scope, key(123))
        self.assertFalse(reset)
        choices = m.plan(unchanged, self.scope, original, [0, 21], 22, 43, 123, derive_seeds=True)
        self.assertEqual(choices[0]['record_id'], record['record_id'])
        self.assertEqual(choices[1]['seed'], 987)
        fresh, reset = m.controls_for_configuration(controls, self.scope, key(124))
        self.assertTrue(reset)
        choices = m.plan(fresh, self.scope, key(124), [0, 21], 22, 43, 124, derive_seeds=True)
        self.assertEqual(choices, [{'seed': m.window_seed(124, i), 'record_id': ''} for i in range(2)])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.patch = patch.dict("sys.modules", {"folder_paths": SimpleNamespace(
            get_output_directory=lambda: self.temp.name, get_full_path=lambda *a: None)})
        self.patch.start()
        self.scope = m.scope_key("18", {"workflow": {"id": "one"}})
        self.frames = torch.rand(22, 32, 32, 3)
        self.audio = {"sample_rate": 32000, "waveform": torch.randn(1, 2, 29333)}

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def save(self, index=0, previous=()):
        return m.save(self.scope, "config", index, index * 21, 22, 64, 123 + index,
                      previous, self.frames, self.audio)

    def test_saved_window_is_exact_and_survives_module_reload(self):
        record = self.save()
        # Restore through a new module instance, without any in-memory cache.
        again = load("removal_cache")
        frames, audio = again.load(self.scope, record["record_id"], "config")
        self.assertTrue(torch.equal(frames, self.frames))
        self.assertTrue(torch.equal(audio["waveform"], self.audio["waveform"]))
        self.assertEqual(audio["sample_rate"], 32000)
        with self.assertRaisesRegex(ValueError, "different inputs"):
            m.load(self.scope, record["record_id"], "other-config")
        path = m._record_path(self.scope, record["record_id"], ".pt")
        path.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "damaged"):
            m.load(self.scope, record["record_id"], "config")

    def test_changed_video_clears_legacy_locks_and_old_seed_overrides(self):
        record = self.save()
        old = json.dumps({'windows': {'0': {'locked': True, 'record_id': record['record_id']},
                                      '1': {'seed': '987'}}})
        normalized, reset = m.controls_for_configuration(old, self.scope, 'new-video')
        self.assertTrue(reset)
        self.assertEqual(json.loads(normalized), {'config_key': 'new-video', 'windows': {}})
        choices = m.plan(normalized, self.scope, 'new-video', [0, 21], 22, 43, 456)
        self.assertEqual(choices, [{'seed': 456, 'record_id': ''}] * 2)
        # Resetting the current set never deletes prior render artifacts.
        self.assertTrue(torch.equal(m.load(self.scope, record['record_id'], 'config')[0], self.frames))

    def test_same_video_keeps_exact_prefix_and_reroll_seed(self):
        record = self.save()
        old = json.dumps({'config_key': 'config', 'windows': {
            '0': {'locked': True, 'record_id': record['record_id']}, '1': {'seed': '987'}}})
        normalized, reset = m.controls_for_configuration(old, self.scope, 'config')
        self.assertFalse(reset)
        choices = m.plan(normalized, self.scope, 'config', [0, 21, 42], 22, 64, 456)
        self.assertEqual(choices[0]['record_id'], record['record_id'])
        self.assertEqual(choices[1]['seed'], 987)

    def test_bound_unlocked_controls_reset_after_settings_change(self):
        normalized, reset = m.controls_for_configuration(
            '{"config_key":"old-settings","windows":{"0":{"seed":"987"}}}',
            self.scope, 'new-settings')
        self.assertTrue(reset)
        self.assertEqual(json.loads(normalized)['windows'], {})
        normalized, reset = m.controls_for_configuration(
            '{"windows":{"0":{"seed":"987"}}}', self.scope, 'new-video', 'old-video')
        self.assertTrue(reset)
        self.assertEqual(json.loads(normalized)['windows'], {})

    def test_auto_reset_does_not_mask_missing_checkpoints_or_bad_controls(self):
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            m.controls_for_configuration(json.dumps({'windows': {
                '0': {'locked': True, 'record_id': 'a'*32}}}), self.scope, 'new')
        for bad in ('[]', '{"windows":[]}', '{"windows":{"0":null}}'):
            with self.assertRaises(ValueError):
                m.controls_for_configuration(bad, self.scope, 'config')

    def test_prefix_locking_preserves_seed_and_rejects_changed_history(self):
        first = self.save()
        second = self.save(1, [first["record_id"]])
        data = {"windows": {"0": {"locked": True, "record_id": first["record_id"]},
                            "1": {"locked": True, "record_id": second["record_id"]},
                            "2": {"seed": "18446744073709551615"}}}
        choices = m.plan(json.dumps(data), self.scope, "config", [0, 21, 42], 22, 64, 999)
        self.assertEqual([c["seed"] for c in choices], [123, 124, m.MAX_SEED])
        self.assertEqual([c["record_id"] for c in choices], [first["record_id"], second["record_id"], ""])
        with self.assertRaisesRegex(ValueError, "different inputs"):
            m.plan(json.dumps(data), self.scope, "changed", [0, 21, 42], 22, 64, 999)
        data["windows"]["0"]["locked"] = False
        with self.assertRaisesRegex(ValueError, "earlier windows"):
            m.plan(json.dumps(data), self.scope, "config", [0, 21, 42], 22, 64, 999)

    def test_adaptive_checkpoint_sizes_metadata_and_prefix_reroll(self):
        from module_fixture import load
        edit = load("windowed_edit")
        plan = edit.plan_windows(144)
        frames = torch.arange(124).float().reshape(-1, 1, 1, 1)
        key = m.configuration_key(frames, frames[:1], {'policy': edit.WINDOW_POLICY, 'plan': plan}, {}, '18')
        first = m.save(self.scope, key, 0, 0, 124, 144, 123, [], frames, self.audio,
                       window_metadata=plan[0])
        second = m.save(self.scope, key, 1, 123, 22, 144, 124, [first['record_id']],
                        self.frames, self.audio, window_metadata=plan[1])
        controls = {'windows': {'0': {'locked': True, 'record_id': first['record_id']},
                                '1': {'locked': True, 'record_id': second['record_id']}}}
        choices = m.plan(json.dumps(controls), self.scope, key, [0, 123], 124, 144, 123, window_plan=plan)
        self.assertEqual([c['record_id'] for c in choices], [first['record_id'], second['record_id']])
        self.assertEqual(m.metadata(self.scope, second['record_id'])['window_frames'], 22)
        self.assertEqual(m.metadata(self.scope, second['record_id'])['window_metadata'], plan[1])
        controls['windows']['1'] = {'seed': '999'}
        choices = m.plan(json.dumps(controls), self.scope, key, [0, 123], 124, 144, 123, window_plan=plan)
        self.assertEqual(choices[1], {'seed': 999, 'record_id': ''})
        restored, restored_audio = m.load(self.scope, choices[0]['record_id'], key)
        self.assertTrue(torch.equal(restored, frames))
        self.assertTrue(torch.equal(restored_audio['waveform'], self.audio['waveform']))
        changed = [dict(e) for e in plan]; changed[0]['history_frames'] = 1
        with self.assertRaisesRegex(ValueError, 'different inputs'):
            m.plan(json.dumps(controls), self.scope, key, [0, 123], 124, 144, 123, window_plan=changed)
        new_key = m.configuration_key(frames, frames[:1], {'policy': 'next-policy', 'plan': plan}, {}, '18')
        self.assertNotEqual(key, new_key)
        controls['config_key'] = key
        fresh, reset = m.controls_for_configuration(json.dumps(controls), self.scope, new_key)
        self.assertTrue(reset)
        self.assertEqual(json.loads(fresh)['windows'], {})
        self.assertTrue(torch.equal(m.load(self.scope, first['record_id'], key)[0], frames))

    def test_input_pixels_settings_and_model_versions_invalidate_locks(self):
        graph = {"18": {"inputs": {"model": ["1", 0]}},
                 "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "model.safetensors"}}}
        model = self.directory / "model.safetensors";model.write_bytes(b"first")
        import folder_paths
        folder_paths.get_full_path = lambda *a: str(model)
        settings = {"steps": 12, "window_frames": 22}
        initial = m.configuration_key(self.frames, self.frames[:1], settings, graph, "18")
        self.assertEqual(initial, m.configuration_key(self.frames, self.frames[:1], settings, graph, "18"))
        changed = self.frames.clone();changed[5, 0, 0, 0] += .1
        self.assertNotEqual(initial, m.configuration_key(changed, self.frames[:1], settings, graph, "18"))
        self.assertNotEqual(initial, m.configuration_key(self.frames, self.frames[:1], {"steps": 20}, graph, "18"))
        model.write_bytes(b"second model")
        self.assertNotEqual(initial, m.configuration_key(self.frames, self.frames[:1], settings, graph, "18"))

    def test_literal_containers_in_model_ancestry_are_hashed_as_data(self):
        # Third-party model nodes may carry JSON widget data, not connections.
        graph = {"18": {"inputs": {"model": ["2", 0]}},
                 "2": {"class_type": "ModelOptions", "inputs": {"model": ["1", 0]}},
                 "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "model.safetensors"}}}
        def key():
            return m.configuration_key(self.frames, self.frames[:1], {}, graph, "18")
        literals = [
            [{"strength": 1.0}, {"strength": 0.5}],
            [["not", "a-link"], [1, 2]],
            {"nested": [{"enabled": True}, {"enabled": False}]},
            ["1", {"strength": 1.0}], ["1", "literal"], ["1", True],
            ["1", -1], ["missing-node", 0],
        ]
        for literal in literals:
            with self.subTest(literal=literal):
                graph["2"]["inputs"]["options"] = literal
                original = key()
                # JSON round trips preserve the exact cache identity.
                graph["2"]["inputs"]["options"] = json.loads(json.dumps(literal))
                self.assertEqual(original, key())
                graph["2"]["inputs"]["options"] = {"changed": literal}
                self.assertNotEqual(original, key())

    def test_literal_pair_that_looks_like_a_node_id_does_not_traverse(self):
        graph = {"18": {"inputs": {"model": ["1", 0]}},
                 "1": {"class_type": "ModelOptions", "inputs": {
                     "options": ["1", {"value": 2}]}}}
        # The string happens to match this node, but this is data, not a cycle.
        key = m.configuration_key(self.frames, self.frames[:1], {}, graph, "18")
        self.assertEqual(len(key), 64)
        graph["1"]["inputs"]["options"] = ["1", 0]
        with self.assertRaisesRegex(ValueError, "cycle"):
            m.configuration_key(self.frames, self.frames[:1], {}, graph, "18")

    def test_valid_connections_keep_existing_cache_identity(self):
        import hashlib
        graph = {"18": {"inputs": {"model": ["1", 0]}},
                 "1": {"class_type": "ModelOptions", "inputs": {"strength": 0.5}}}
        original_payload = {"version": m.CACHE_VERSION,
            "source": m.tensor_hash(self.frames), "anchor": m.tensor_hash(self.frames[:1]),
            "settings": {}, "models": {
                "model": {"class": "ModelOptions", "inputs": {"strength": 0.5},
                          "files": {}, "output": 0},
                "clip": None, "video_vae": None, "audio_vae": None}}
        original = hashlib.sha256(json.dumps(original_payload, sort_keys=True,
                                             separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(original, m.configuration_key(self.frames, self.frames[:1], {}, graph, "18"))
        graph["18"]["inputs"]["model"][1] = 1
        self.assertNotEqual(original, m.configuration_key(self.frames, self.frames[:1], {}, graph, "18"))

    def test_other_workflows_and_path_inputs_cannot_restore_checkpoint(self):
        record = self.save()
        other = m.scope_key("18", {"workflow": {"id": "two"}})
        with self.assertRaisesRegex(ValueError, "unavailable"):
            m.load(other, record["record_id"], "config")
        for value in ("../outside", "", "x" * 32):
            with self.assertRaises(ValueError):m.metadata(self.scope, value)
        with self.assertRaises(ValueError):m.metadata("../outside", record["record_id"])


if __name__ == "__main__":
    unittest.main()
