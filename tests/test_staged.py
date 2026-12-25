import asyncio
import importlib.util
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "h3_relay_staged_standalone", ROOT / "h3_relay" / "staged.py"
)
STAGED = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STAGED)


def node(class_type, **inputs):
    return {
        "class_type": class_type,
        "inputs": inputs,
        "_meta": {"title": class_type},
    }


class StagedPlanTest(unittest.TestCase):
    def test_orders_all_h3_before_per_shot_finishing(self):
        prompt = {
            "1": node("H3RelaySequenceStart"),
            "10": node("H3RelayGenerateShot", sequence=["1", 0]),
            "11": node("H3RelayGenerateShot", sequence=["10", 0]),
            "20": node("H3RelayEnhanceShot", sequence=["10", 0]),
            "30": node("H3RelayInterpolateShot", enhanced=["20", 0]),
            "21": node(
                "H3RelayEnhanceShot",
                sequence=["11", 0],
                previous_enhanced=["30", 0],
            ),
            "31": node("H3RelayInterpolateShot", enhanced=["21", 0]),
            "40": node("H3RelayAssemble", enhanced=["31", 0]),
        }
        plan = STAGED.build_stage_plan(prompt, "40")
        self.assertEqual(
            [item["node_id"] for item in plan],
            ["10", "11", "20", "30", "21", "31", "40"],
        )
        self.assertEqual(
            [item["kind"] for item in plan],
            ["h3", "h3", "ltx", "rife", "ltx", "rife", "assemble"],
        )
        self.assertEqual(
            [item["shot_index"] for item in plan],
            ["1", "2", "1", "1", "2", "2", "2"],
        )
        rewritten = STAGED.rewrite_stage_with_disk_restores(
            prompt, plan[4], "restore_contract"
        )
        self.assertEqual(
            rewritten["21"]["inputs"]["sequence"],
            ["h3_relay_restore_raw_0002", 0],
        )
        self.assertEqual(
            rewritten["21"]["inputs"]["previous_enhanced"],
            ["h3_relay_restore_interpolated_0001", 0],
        )
        self.assertEqual(
            rewritten["h3_relay_restore_interpolated_0001"]["inputs"]["delivery_count"],
            1,
        )
        self.assertEqual(
            rewritten["h3_relay_restore_raw_0002"]["class_type"],
            "H3RelayInternalRestoreRawSequence",
        )

    def test_requires_assemble_target(self):
        with self.assertRaisesRegex(ValueError, "Assemble"):
            STAGED.build_stage_plan({"1": node("H3RelayGenerateShot")}, "1")

    def test_ltx_only_chain_restores_zero_deliveries(self):
        prompt = {
            "1": node("H3RelaySequenceStart", run_name="ltx_only"),
            "10": node("H3RelayGenerateShot", sequence=["1", 0]),
            "11": node("H3RelayGenerateShot", sequence=["10", 0]),
            "20": node("H3RelayEnhanceShot", sequence=["10", 0]),
            "21": node(
                "H3RelayEnhanceShot",
                sequence=["11", 0],
                previous_enhanced=["20", 0],
            ),
            "30": node("H3RelayAssemble", enhanced=["21", 0]),
        }
        plan = STAGED.build_stage_plan(prompt, "30")
        self.assertEqual([item["kind"] for item in plan], [
            "h3", "h3", "ltx", "ltx", "assemble",
        ])
        self.assertEqual([item["delivery_count"] for item in plan], [
            "0", "0", "0", "0", "0",
        ])
        rewritten = STAGED.rewrite_stage_with_disk_restores(
            prompt, plan[3], "ltx_only"
        )
        restore = rewritten["h3_relay_restore_ltx_0001"]
        self.assertEqual(restore["inputs"]["delivery_count"], 0)

    def test_ultimate_chain_restores_ultimate_or_interpolated_state(self):
        prompt = {
            "1": node("H3RelaySequenceStart", run_name="ultimate_chain"),
            "10": node("H3RelayGenerateShot", sequence=["1", 0]),
            "11": node("H3RelayGenerateShot", sequence=["10", 0]),
            "20": node("H3RelayUltimateEnhanceShot", sequence=["10", 0]),
            "30": node("H3RelayInterpolateShot", enhanced=["20", 0]),
            "21": node(
                "H3RelayUltimateEnhanceShot",
                sequence=["11", 0],
                previous_enhanced=["30", 0],
            ),
            "31": node("H3RelayInterpolateShot", enhanced=["21", 0]),
            "40": node("H3RelayAssemble", enhanced=["31", 0]),
        }
        plan = STAGED.build_stage_plan(prompt, "40")
        self.assertEqual(
            [item["kind"] for item in plan],
            ["h3", "h3", "ultimate", "rife", "ultimate", "rife", "assemble"],
        )
        self.assertEqual(plan[3]["enhancement_stage"], "ultimate")
        self.assertEqual(plan[4]["previous_stage"], "interpolated")
        rewritten_ultimate = STAGED.rewrite_stage_with_disk_restores(
            prompt, plan[4], "ultimate_chain"
        )
        self.assertEqual(
            rewritten_ultimate["21"]["inputs"]["previous_enhanced"],
            ["h3_relay_restore_interpolated_0001", 0],
        )
        rewritten_rife = STAGED.rewrite_stage_with_disk_restores(
            prompt, plan[5], "ultimate_chain"
        )
        self.assertEqual(
            rewritten_rife["31"]["inputs"]["enhanced"],
            ["h3_relay_restore_ultimate_0002", 0],
        )

    def test_bypassed_rife_ultimate_chain_stays_on_ultimate_stage(self):
        prompt = {
            "1": node("H3RelaySequenceStart", run_name="ultimate_only"),
            "10": node("H3RelayGenerateShot", sequence=["1", 0]),
            "11": node("H3RelayGenerateShot", sequence=["10", 0]),
            "20": node("H3RelayUltimateEnhanceShot", sequence=["10", 0]),
            "21": node(
                "H3RelayUltimateEnhanceShot",
                sequence=["11", 0],
                previous_enhanced=["20", 0],
            ),
            "40": node("H3RelayAssemble", enhanced=["21", 0]),
        }
        plan = STAGED.build_stage_plan(prompt, "40")
        self.assertEqual(
            [item["kind"] for item in plan],
            ["h3", "h3", "ultimate", "ultimate", "assemble"],
        )
        self.assertEqual(plan[3]["previous_stage"], "ultimate")
        self.assertEqual(plan[4]["source_stage"], "ultimate")
        rewritten = STAGED.rewrite_stage_with_disk_restores(
            prompt, plan[4], "ultimate_only"
        )
        self.assertEqual(
            rewritten["40"]["inputs"]["enhanced"],
            ["h3_relay_restore_ultimate_0002", 0],
        )


class StagedResponses(unittest.TestCase):
    def test_staged_access_is_bound_to_the_submission(self):
        prompt = {"1": node("H3RelaySequenceStart", run_name="demo"),
                  "10": node("H3RelayGenerateShot", sequence=["1", 0]),
                  "20": node("H3RelayEnhanceShot", sequence=["10", 0]),
                  "40": node("H3RelayAssemble", enhanced=["20", 0])}
        request = SimpleNamespace(json=AsyncMock(return_value={
            "prompt": prompt, "assemble_node_id": "40"}), headers={})
        with patch.dict(STAGED._RUNS, {}), patch.dict(STAGED._TASKS, {}), patch.object(
                STAGED, "_run_stages", AsyncMock()):
            submitted = asyncio.run(STAGED._submit(request))
            self.assertEqual(submitted.status, 202, submitted.text)
            record = json.loads(submitted.text)
            request.match_info = {"run_id": record["run_id"]}
            token = record["access_token"]
            for handler in (STAGED._status, STAGED._cancel):
                for value in ("", "other", "é"):
                    request.headers["X-H3-Run-Token"] = value
                    self.assertEqual(asyncio.run(handler(request)).status, 404)
                self.assertFalse(STAGED._RUNS[record["run_id"]]["cancel_requested"])
                request.headers["X-H3-Run-Token"] = token
                response = asyncio.run(handler(request))
                self.assertEqual(response.status, 200)
                self.assertNotIn(token, response.text)
            self.assertTrue(json.loads(response.text)["cancel_requested"])

    def test_validation_does_not_echo_private_values(self):
        request = SimpleNamespace(json=AsyncMock(side_effect=ValueError("private detail")))
        with self.assertLogs(STAGED._LOG, level="WARNING"):
            response = asyncio.run(STAGED._submit(request))
        self.assertEqual(response.status, 400)
        self.assertNotIn("private detail", response.text)

    def test_progress_excludes_graph_fields_and_raw_errors(self):
        stage = {"kind": "h3", "title": "private title", "node_id": "1"}
        run = dict(run_id="run", access_token="private", stages=[stage], prompt={"private": 1}, workflow="private",
                   run_name="private", client_id="private", cancel_requested=False,
                   current_prompt_id=None, jobs=[], error=None, future_field="private")
        with patch.dict(STAGED._RUNS, {"run": run}), self.assertLogs(STAGED._LOG, level="ERROR"), \
                patch.object(STAGED, "_queue_partial", AsyncMock(side_effect=RuntimeError("private path"))):
            asyncio.run(STAGED._run_stages("run"))
            for field in ("prompt", "workflow", "client_id", "run_name"):
                self.assertNotIn(field, STAGED._RUNS["run"])
        response = STAGED._progress_response(run)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertNotIn("private", response.text)
        data = json.loads(response.text)
        self.assertEqual(data["status"], "error")
        self.assertEqual(data["stage"]["title"], "H3")
        self.assertIn("console", data["error"])


if __name__ == "__main__":
    unittest.main()
