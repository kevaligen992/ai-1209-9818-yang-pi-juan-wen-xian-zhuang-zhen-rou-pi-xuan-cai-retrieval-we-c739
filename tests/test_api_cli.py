"""Tests for HTTP REST routing, pipeline rollback isolation, localhost smoke, and CLI."""

from __future__ import annotations

import json
import threading
import unittest
from pathlib import Path
from urllib.request import urlopen

from vellum_leather_rank.acid_skin_guard import StaleShardVersionError
from vellum_leather_rank.binding_rank_acc import StaleRankerVersionError
from vellum_leather_rank.cli import run_cli
from vellum_leather_rank.http_api import VellumHttpApp, create_http_server
from vellum_leather_rank.pipeline import VellumLeatherRankPipeline

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


def _sample_payload(batch_key: str, filename: str = "codex_binding_pool_a.json") -> dict[str, object]:
    raw = json.loads((SAMPLE_DIR / filename).read_text(encoding="utf-8"))
    raw["batch_key"] = batch_key
    return raw


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = VellumLeatherRankPipeline(":memory:")
        self.app = VellumHttpApp(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_routes_and_versions_endpoints(self) -> None:
        st_h, body_h = self.app.handle_request("GET", "/healthz")
        self.assertEqual(st_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["active_version"], 1)

        st_r, body_r = self.app.handle_request("GET", "/routes")
        self.assertEqual(st_r, 200)
        paths = {r["path"] for r in body_r["routes"]}
        self.assertIn("/api/v1/vellum/rank-commit", paths)
        self.assertIn("/api/v1/vellum/rollback", paths)
        self.assertIn("/api/v1/vellum/retract", paths)

        st_v, body_v = self.app.handle_request("GET", "/api/v1/vellum/versions")
        self.assertEqual(st_v, 200)
        self.assertEqual(len(body_v["versions"]), 1)

    def test_rank_commit_retract_rollback_and_cross_module_isolation(self) -> None:
        payload_b = _sample_payload("api-batch-01", "codex_binding_pool_b.json")
        st_c, res_c = self.app.handle_request(
            "POST",
            "/api/v1/vellum/rank-commit",
            json.dumps(payload_b).encode("utf-8"),
        )
        self.assertEqual(st_c, 200)
        self.assertEqual(res_c["guard_decisions"]["depot-outlier-vault"]["status"], "quarantine")
        self.assertEqual(res_c["commit"]["holds_recorded"], 1)

        # Capture a gradient packet under v2/g1 before retracting & rolling back.
        stale_pkt = self.pipeline.ranker.compute_micro_grad("stale-worker-pkt", ())

        st_ret, res_ret = self.app.handle_request(
            "POST",
            "/api/v1/vellum/retract",
            json.dumps({"batch_key": "api-batch-01", "depot_id": "depot-milan"}).encode("utf-8"),
        )
        self.assertEqual(st_ret, 200)
        self.assertEqual(res_ret["retraction"]["new_checkpoint"]["generation"], 2)

        st_rb, res_rb = self.app.handle_request(
            "POST",
            "/api/v1/vellum/rollback",
            json.dumps({"target_version_id": 1}).encode("utf-8"),
        )
        self.assertEqual(st_rb, 200)
        self.assertEqual(res_rb["rollback"]["new_generation"], 3)

        # Verify rollback isolates stale accumulators across both binding_rank_acc and acid_skin_guard.
        with self.assertRaises(StaleRankerVersionError):
            self.pipeline.ranker.stage_packet(stale_pkt)
        with self.assertRaises(StaleShardVersionError):
            self.pipeline.guard.verify_ranker_version(stale_pkt.ranker_version, stale_pkt.generation)

    def test_http_conflict_and_bad_request_error_mapping(self) -> None:
        payload = _sample_payload("api-bad-ver")
        payload["expected_version"] = 999
        st_conf, body_conf = self.app.handle_request(
            "POST", "/api/v1/vellum/rank-commit", json.dumps(payload).encode("utf-8")
        )
        self.assertEqual(st_conf, 409)
        self.assertEqual(body_conf["error"], "version_conflict")

        st_bad, _ = self.app.handle_request("POST", "/api/v1/vellum/rollback", b"{bad json")
        self.assertEqual(st_bad, 400)

        st_nf, _ = self.app.handle_request("GET", "/api/v1/unknown")
        self.assertEqual(st_nf, 404)

    def test_ephemeral_port_localhost_http_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_cli_demo_and_bench_subcommands(self) -> None:
        code_d, out_d = run_cli(["demo", "--sample-dir", str(SAMPLE_DIR)])
        self.assertEqual(code_d, 0)
        self.assertEqual(out_d["status"], "ok")
        self.assertEqual(len(out_d["commits"]), 2)

        code_b, out_b = run_cli(["bench", "--items", "32", "--batches", "3"])
        self.assertEqual(code_b, 0)
        self.assertGreater(out_b["bench"]["throughput_items_per_sec"], 0.0)
        self.assertGreater(out_b["bench"]["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_subcommand(self) -> None:
        code, out = run_cli(["fault-replay"])
        self.assertEqual(code, 0)
        self.assertTrue(out["parity"]["all_modes_match"])
        self.assertTrue(out["memory_probe"]["is_linear_bounded"])
        self.assertTrue(out["fault_checks"]["stale_ranker_blocked"])
        self.assertTrue(out["fault_checks"]["stale_guard_blocked"])
        self.assertTrue(out["fault_checks"]["stale_commit_blocked"])


if __name__ == "__main__":
    unittest.main()
