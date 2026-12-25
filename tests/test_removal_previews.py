"""Real preview encoding, incremental publication, and workflow isolation."""
from module_fixture import load
import asyncio
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock
from aiohttp import web

import av
import torch

m = load("removal_previews")


class PreviewTests(unittest.TestCase):
    def test_incremental_videos_and_isolated_run_history(self):
        with tempfile.TemporaryDirectory() as temp:
            events = []
            modules = {
                "preview_contract.removal_cache": SimpleNamespace(root=lambda: Path(temp)),
                "server": SimpleNamespace(PromptServer=SimpleNamespace(instance=SimpleNamespace(
                    client_id="browser-a",
                    send_sync=lambda event, data, sid: events.append((event, data, sid))))),
                "comfy_execution.utils": SimpleNamespace(
                    get_executing_context=lambda: SimpleNamespace(prompt_id="job-a")),
            }
            with patch.dict("sys.modules", modules), patch.object(m, "__package__", "preview_contract"):
                run = m.begin_run("70", {"workflow": {"id": "workflow-a"}}, [0, 21], 22, 43, 904234)
                server = modules["server"].PromptServer.instance
                server.client_id = "browser-b"
                frames = torch.zeros(22, 40, 80, 3)
                frames[..., 1] = .8
                m.publish_window(run, 0, frames, 0, 0)
                self.assertEqual([e[2] for e in events], ["browser-a", "browser-a"])
                first = m.latest_run("workflow-a", "70")
                token = events[0][1]["access_token"]
                self.assertNotIn(token, json.dumps(first))
                self.assertNotIn("access_token", events[1][1])
                self.assertNotIn("token_digest", events[0][1])
                self.assertEqual(first["token_digest"], hashlib.sha256(token.encode()).hexdigest())
                self.assertEqual(first["status"], "rendering")
                self.assertEqual(len(first["segments"]), 1)
                self.assertEqual(first["prompt_id"], "job-a")
                self.assertIsNone(m.latest_run("workflow-b", "70"))
                self.assertIsNone(m.latest_run("workflow-b", "70", run))
                self.assertIsNone(m.latest_run("workflow-a", "70", "../../outside"))
                item = first["segments"][0]["video"]
                video = Path(temp) / "previews" / run / item["filename"]
                with av.open(str(video)) as container:
                    stream = container.streams.video[0]
                    self.assertEqual(float(stream.average_rate), 24.)
                    decoded = list(container.decode(video=0))
                    self.assertEqual(len(decoded), 22)
                    self.assertEqual((decoded[0].width, decoded[0].height), (80, 40))
                    self.assertGreater(decoded[0].to_ndarray(format="rgb24")[..., 1].mean(), 195)
                m.publish_window(run, 1, frames, 21, 1)
                final = m.latest_run("workflow-a", "70")
                self.assertEqual(final["status"], "complete")
                self.assertEqual([s["index"] for s in final["segments"]], [0, 1])
                self.assertEqual(len(events[1][1]["segments"]), 1)  # Event snapshots do not mutate later.
                window_plan = [{'source_start': 0, 'window_frames': 124},
                               {'source_start': 123, 'window_frames': 22, 'padded_tail_frames': 1}]
                adaptive_run = m.begin_run("71", {"workflow": {"id": "workflow-a"}}, [0, 123],
                    124, 144, 904234, window_plan=window_plan, window_policy="adaptive-target-v1")
                m.publish_window(adaptive_run, 1, frames[:21], 123, 1)
                self.assertNotIn("window_plan", events[-1][1])
                self.assertNotIn("window_metadata", events[-1][1]["segments"][0])
                adaptive = m.latest_run("workflow-a", "71")
                self.assertEqual(adaptive['window_frames'], 124)  # maximum, not tail size
                self.assertEqual(adaptive['window_plan'], window_plan)
                self.assertEqual(adaptive['segments'][0]['window_frames'], 22)
                self.assertEqual(adaptive['segments'][0]['window_metadata'], window_plan[1])
                self.assertEqual(adaptive['segments'][0]['frames'], 21)
                server.client_id = None
                count = len(events)
                next_run = m.begin_run("70", {"workflow": {"id": "workflow-a"}}, [0], 39, 39, 904235)
                self.assertNotEqual(next_run, run)
                self.assertEqual(m.latest_run("workflow-a", "70")["segments"], [])
                self.assertTrue(video.exists())  # Rerunning doesn't delete prior completed previews.
                self.assertEqual(len(m.latest_run("workflow-a", "70", run)["segments"]), 2)
                with self.assertLogs(m._LOG, level="WARNING"), patch.object(m, "encode_preview", side_effect=RuntimeError("encoder unavailable")):
                    m.publish_window(next_run, 0, frames, 0, 0)
                self.assertIn("error", m.latest_run("workflow-a", "70")["segments"][0])
                self.assertEqual(count, len(events))  # No broadcast for a headless job.

    def test_browser_restores_only_an_explicit_run_and_gets_card_fields(self):
        routes = web.RouteTableDef()
        server = SimpleNamespace(instance=SimpleNamespace(routes=routes))
        run = {"run_id": "a" * 32, "workflow_id": "wf", "node_id": "1", "status": "complete",
               "private": "server only", "segments": [{"index": 0, "record_id": "rec",
               "frames_sha256": "server only", "window_metadata": {"test": "server only"}}]}
        lookup = Mock(return_value=run)
        with patch.dict("sys.modules", {"server": SimpleNamespace(PromptServer=server)}), \
                patch.object(m, "_REGISTERED", False), patch.object(m, "latest_run", lookup):
            m.register_routes()
            handler = routes[0].handler
            query = {"workflow_id": "wf", "node_id": "1"}
            request = SimpleNamespace(query=query, headers={})
            with self.assertRaises(web.HTTPBadRequest):
                asyncio.run(handler(request))
            lookup.assert_not_called()
            query["run_id"] = run["run_id"]
            with self.assertRaises(web.HTTPNotFound):
                asyncio.run(handler(request))  # Pre-upgrade manifests lack a verifier.
            run["token_digest"] = hashlib.sha256(b"owner").hexdigest()
            for value in ("", "different"):
                request.headers["X-H3-Run-Token"] = value
                with self.assertRaises(web.HTTPNotFound):
                    asyncio.run(handler(request))
            lookup.reset_mock()
            request.headers["X-H3-Run-Token"] = "owner"
            response = asyncio.run(handler(request))
            self.assertNotIn("token_digest", response.text)
            lookup.assert_called_once_with("wf", "1", run["run_id"])
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertNotIn("server only", response.text)
            self.assertEqual(json.loads(response.text)["segments"], [{"index": 0, "record_id": "rec"}])


if __name__ == "__main__":
    unittest.main()
