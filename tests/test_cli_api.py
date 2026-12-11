"""Unit and lightweight smoke tests for cbn_press_reduce CLI and HTTP API."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from cbn_press_reduce.anvil_fuzz import AnvilFuzzService, SyntheticChamberConfig
from cbn_press_reduce.cli import main as cli_main
from cbn_press_reduce.http_api import PressApiApplication, create_server


class TestCliAndHttpApi(unittest.TestCase):
    """Verify CLI subcommands, direct HTTP API dispatch, and ephemeral-port server smoke test."""

    def setUp(self) -> None:
        self.app = PressApiApplication(":memory:")
        self.fuzz = AnvilFuzzService()

    def tearDown(self) -> None:
        self.app.close()

    def test_healthz_routes_and_recipes_endpoints(self) -> None:
        code_h, health = self.app.dispatch("GET", "/healthz")
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")

        code_r, routes = self.app.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {r["path"] for r in routes["routes"]}
        self.assertTrue(
            {
                "/healthz", "/routes", "/api/press/cycles", "/api/press/recipes",
                "/api/press/rollback", "/api/press/verify", "/api/press/predict",
                "/api/press/eligibility", "/api/press/commits",
            }
            <= paths
        )

        code_rec, recipes = self.app.dispatch("GET", "/api/press/recipes")
        self.assertEqual(code_rec, 200)
        self.assertEqual(recipes["count"], 1)

    def test_predict_eligibility_and_valid_commit_routes(self) -> None:
        readings = self.fuzz.generate_synthetic_readings(
            SyntheticChamberConfig(sample_count=24, seed=910, blank_ratio=0.1, fault_ratio=0.15)
        )
        payload = [r.to_dict() for r in readings]
        code_p, prediction = self.app.dispatch("POST", "/api/press/predict", {"readings": payload})
        self.assertEqual(code_p, 200)
        self.assertEqual(prediction["recipe_version"], 1)
        self.assertGreater(prediction["contributing_count"], 0)

        code_e, eligibility = self.app.dispatch(
            "POST", "/api/press/eligibility", {"readings": payload}
        )
        self.assertEqual(code_e, 200)
        self.assertEqual(
            eligibility["emittable_count"] + eligibility["rejected_count"],
            len(eligibility["decisions"]),
        )

        code_c, commits = self.app.dispatch("GET", "/api/press/commits?limit=10")
        self.assertEqual(code_c, 200)
        self.assertEqual(commits["count"], 0)

        code_bad, bad = self.app.dispatch("POST", "/api/press/predict", {"readings": []})
        self.assertEqual(code_bad, 400)
        self.assertIn("error", bad)

    def test_post_cycles_verify_and_rollback_workflow(self) -> None:
        readings = self.fuzz.generate_synthetic_readings(
            SyntheticChamberConfig(sample_count=24, seed=901, blank_ratio=0.1)
        )
        payload = {
            "batch_key": "api-batch-001",
            "micro_batch_size": 6,
            "readings": [r.to_dict() for r in readings],
        }
        code_c, committed = self.app.dispatch("POST", "/api/press/cycles", payload)
        self.assertEqual(code_c, 200)
        self.assertEqual(committed["status"], "COMMITTED")
        self.assertEqual(committed["parity"]["max_abs_diff"], 0.0)

        code_v, summary = self.app.dispatch("GET", "/api/press/verify")
        self.assertEqual(code_v, 200)
        self.assertEqual(summary["committed_count"], 1)
        self.assertTrue(summary["latest_checksum_valid"])

        code_rb, rb_res = self.app.dispatch(
            "POST", "/api/press/rollback", {"batch_key": "api-batch-001", "reason": "api_retract"}
        )
        self.assertEqual(code_rb, 200)
        self.assertEqual(rb_res["action"], "retract_late_shard")
        self.assertEqual(rb_res["restored_checkpoint"]["step_index"], 0)

        # Replaying the now-invalidated batch key must be a 409, not a silent replay.
        code_replay, replay_body = self.app.dispatch(
            "POST", "/api/press/cycles",
            {"batch_key": "api-batch-001", "micro_batch_size": 6, "readings": [r.to_dict() for r in readings]},
        )
        self.assertEqual(code_replay, 409)
        self.assertIn("RETRACTED", replay_body["error"])

        # Checklist and predictions resolve only to the restored recipe/checkpoint.
        code_commits, commits = self.app.dispatch("GET", "/api/press/commits")
        self.assertEqual(code_commits, 200)
        self.assertEqual(commits["count"], 0)
        code_pred, pred = self.app.dispatch(
            "POST", "/api/press/predict", {"readings": [r.to_dict() for r in readings]}
        )
        self.assertEqual(code_pred, 200)
        self.assertEqual(pred["recipe_version"], 1)
        self.assertEqual(pred["ckpt_id"], self.app.ledger.get_latest_checkpoint().ckpt_id)

    def test_bad_requests_and_unknown_routes_return_clean_errors(self) -> None:
        code_404, body_404 = self.app.dispatch("GET", "/api/press/missing")
        self.assertEqual(code_404, 404)
        self.assertEqual(body_404["error"], "route_not_found")

        code_400, _ = self.app.dispatch("POST", "/api/press/cycles", {"batch_key": "", "readings": []})
        self.assertEqual(code_400, 400)

        code_rb404, _ = self.app.dispatch("POST", "/api/press/rollback", {"batch_key": "does-not-exist"})
        self.assertEqual(code_rb404, 404)

    def test_cli_demo_and_fault_replay_return_zero_json(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_json = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_json["five_way_parity"]["equivalent"])

        buf_replay = io.StringIO()
        with redirect_stdout(buf_replay):
            rc_replay = cli_main(["fault-replay"])
        self.assertEqual(rc_replay, 0)
        replay_json = json.loads(buf_replay.getvalue())
        self.assertTrue(replay_json["replay"]["all_passed"])

    def test_cli_bench_outputs_tracemalloc_metrics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "60", "--batches", "5"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["benchmark"]["items"], 60)
        self.assertGreater(data["benchmark"]["peak_mem_kib"], 0.0)

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server, srv_app = create_server(host="127.0.0.1", port=0, db_path=":memory:")
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            srv_app.close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
