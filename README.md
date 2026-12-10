> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Vellum Leather Rank (`vellum_leather_rank`)

Archival vellum manuscript binding requires matching restoration hides across distributed European conservation depots based on hide pH, collagen shrinkage temperature, grain thickness, and ambient humidity compatibility. `vellum_leather_rank` provides a Python 3.11 standard-library-only ranking, shard aggregation, acidity quarantine, and SQLite WAL checkpoint service whose reduced totals, reranked candidate orderings, and learning-to-rank weight updates remain invariant across single-item, micro-slice, full-pool, shuffled, multi-depot, and padded execution regimes.

## Local Verification & CLI

Run the full unit test suite directly with Python 3.11 (zero third-party packages required):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

Run the built-in diagnostic, benchmark, and fault-replay subcommands:

```bash
PYTHONPATH=src python3 -m vellum_leather_rank.cli demo
PYTHONPATH=src python3 -m vellum_leather_rank.cli bench --items 64 --batches 8
PYTHONPATH=src python3 -m vellum_leather_rank.cli fault-replay
PYTHONPATH=src python3 -m vellum_leather_rank.cli serve --host 127.0.0.1 --port 8080
```

## Domain Architecture & Modules

The package enforces a strict directed acyclic dependency graph across seven physically separated business subpackages under `src/vellum_leather_rank/`:

1. `folio_query_batch`: Causal acquisition-timestamp cutoff, out-of-stock/conservation-hold/padding zero-weight mask isolation, canonical archive-lot ordering, and deterministic depot sharding.
2. `tannage_feat_norm`: Anchor-shifted high-precision centered feature moments for pH, collagen shrinkage temperature, thickness, and humidity compatibility with zero-variance/empty-cohort guards and bounded extreme-mismatch confidence scaling.
3. `archive_shard_sum`: `fractions.Fraction`-backed fixed-scale quantized shard reducer guaranteeing bit-exact associativity, commutativity, canonical reranking order, and exact late-depot shard retraction.
4. `binding_rank_acc`: Quantized micro-batch learning-to-rank gradient accumulator with L2 norm clipping, exponential epoch learning-rate decay, and `(ranker_version, generation)` fencing.
5. `acid_skin_guard`: Red-rot acidity and shrinkage-temperature outlier shard attenuation/quarantine arbiter, stale version rejection, and peak-shifted log-domain ranking probability normalization. Quarantined red-rot depots are hard-stripped from **both** the recommendation board and the good-hide feature-moment baseline (audit rows in `acid_holds` are retained), and per-depot attenuation is applied independently of shard scheduling so drift-depot order stays invariant.
6. `curate_ckpt_store`: SQLite WAL checkpoint ledger (`curate_versions`, `folio_commits`, `acid_holds`) using `BEGIN IMMEDIATE` optimistic concurrency, idempotent `batch_key` deduplication, late-depot retraction, and generation-bumping rollback.
7. `folio_parity_bench`: Six-mode parity verifier (`full`, `single`, `micro`, `shuffled`, `multi_depot`, `padded`) for the numerical and acid-guarded pipelines (`verify_parity` / `verify_acid_parity`) and `tracemalloc` linear-memory baseline probe.

Top-level orchestration lives in `pipeline.py`, HTTP routing in `http_api.py`, and command dispatch in `cli.py`.

## HTTP API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/healthz` | Active version, generation, and SQLite journal mode |
| `GET` | `/routes` | Structured route catalog |
| `GET` | `/api/v1/vellum/versions` | Active checkpoint, version history, and recorded acid holds |
| `POST` | `/api/v1/vellum/rank-commit` | Execute causal batching, guarding, exact shard reduction, weight update, and commit |
| `POST` | `/api/v1/vellum/retract` | Subtract a late or defective depot shard and bump generation |
| `POST` | `/api/v1/vellum/rollback` | Restore a historical checkpoint and isolate stale downstream accumulators |

## Phase-2 Roadmap

Natural extension points deferred for future releases:

- **Persistent Shard Partial Archival**: Store serialized per-depot quantized partials inside SQLite so late-depot retractions can execute across process restarts without warm in-memory shard maps.
- **Pairwise Listwise Margin Objectives**: Extend `binding_rank_acc` with configurable pairwise NDCG-weighted loss terms alongside the current squared-error calibration objective.
- **Multi-Era Target Profile Presets**: Add curated conservation presets by manuscript century and regional humidity zone with automated drift alerting on depot deliveries.

## Optional Docker Deployment

Containerized serving is optional and exposes port `18437` mapped to container port `8080`:

```bash
docker compose up -d --build
docker compose down
```
