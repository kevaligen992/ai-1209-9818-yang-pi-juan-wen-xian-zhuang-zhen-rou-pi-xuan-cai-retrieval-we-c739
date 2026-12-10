"""Command-line entry point for demo, bench, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .folio_parity_bench.service import FolioParityBenchService
from .http_api import create_http_server
from .pipeline import VellumLeatherRankPipeline


def _default_sample_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_data"


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with demo, bench, fault-replay, and serve."""
    parser = argparse.ArgumentParser(
        prog="vellum-leather-rank",
        description="Archival vellum codex leather binding selection & shard-invariant ranker",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end sample codex binding diagnostics")
    demo_p.add_argument(
        "--sample-dir",
        type=Path,
        default=_default_sample_dir(),
        help="Directory containing sample JSON candidate pools",
    )
    demo_p.add_argument(
        "--db-path",
        type=str,
        default=":memory:",
        help="SQLite checkpoint store path (defaults to :memory:)",
    )

    bench_p = sub.add_parser("bench", help="Run throughput, p95 latency, and peak memory bench")
    bench_p.add_argument("--items", type=int, default=64, help="Candidates per batch")
    bench_p.add_argument("--batches", type=int, default=6, help="Number of batches")
    bench_p.add_argument("--seed", type=int, default=9818, help="Deterministic pool seed")

    sub.add_parser(
        "fault-replay",
        help="Run 6-mode parity checks plus stale-version, rollback, and retraction replay",
    )

    serve_p = sub.add_parser("serve", help="Start the stdlib ThreadingHTTPServer API")
    serve_p.add_argument("--host", type=str, default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind port")
    serve_p.add_argument(
        "--db-path",
        type=str,
        default=":memory:",
        help="SQLite checkpoint store path",
    )
    return parser


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, object]]:
    """Execute a CLI subcommand and return (exit_code, json_payload)."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        pipeline = VellumLeatherRankPipeline(db_path=args.db_path)
        try:
            payload = pipeline.run_demo_diagnostics(sample_dir=args.sample_dir)
            return (0, payload)
        finally:
            pipeline.close()

    if args.command == "bench":
        bench_svc = FolioParityBenchService()
        metrics = bench_svc.run_throughput_bench(
            items_per_batch=args.items,
            batch_count=args.batches,
            seed=args.seed,
        )
        return (0, {"status": "ok", "bench": metrics.to_dict()})

    if args.command == "fault-replay":
        pipeline = VellumLeatherRankPipeline(":memory:")
        try:
            payload = pipeline.run_fault_replay()
            acid_consistency = payload.get("acid_consistency", {})
            all_ok = (
                bool(payload["parity"]["all_modes_match"])
                and bool(payload["acid_parity"]["all_modes_match"])
                and bool(acid_consistency.get("consistent"))
                and all(
                    payload["fault_checks"][k]
                    for k in ("stale_ranker_blocked", "stale_guard_blocked", "stale_commit_blocked")
                )
            )
            return (0 if all_ok else 1, payload)
        finally:
            pipeline.close()

    if args.command == "serve":
        pipeline = VellumLeatherRankPipeline(db_path=args.db_path)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            print(
                json.dumps(
                    {
                        "status": "listening",
                        "host": args.host,
                        "port": args.port,
                        "db_path": args.db_path,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return (0, {"status": "stopped"})

    return (2, {"error": f"Unknown command: {args.command}"})


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint printing structured JSON output to stdout."""
    code, payload = run_cli(argv)
    if payload.get("status") != "stopped":
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    sys.exit(code)


if __name__ == "__main__":
    main()
