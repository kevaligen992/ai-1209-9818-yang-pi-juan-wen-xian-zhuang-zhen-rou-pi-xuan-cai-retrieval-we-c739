# Data & Interface Specification: `vellum_leather_rank`

## 1. Domain Entities

### 1.1 `TargetProfile`

| Field | Type | Constraints | Description |
| --- | --- | --- | --- |
| `ph` | `float` | finite | Target leather pH compatible with vellum leaves |
| `shrinkage_c` | `float` | finite | Target collagen shrinkage temperature in Celsius |
| `thickness_mm` | `float` | finite | Target shaved hide grain thickness in millimeters |
| `humidity_compat` | `float` | finite | Target relative-humidity stability index `[0, 1]` |

### 1.2 `HideCandidate`

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `lot_id` | `str` | Yes | Unique archival leather lot identifier |
| `depot_id` | `str` | Yes | Conservation depot shard identifier |
| `tannage` | `str` | No | Tannage process label (default `unknown-tannage`) |
| `ph` | `float` | Yes | Measured hide pH |
| `shrinkage_c` | `float` | Yes | Measured shrinkage temperature (C) |
| `thickness_mm` | `float` | Yes | Measured grain thickness (mm) |
| `humidity_compat` | `float` | Yes | Humidity compatibility score |
| `relevance_label` | `float` | No | Conservator relevance label for ranker updates |
| `acquisition_ts` | `int` | Yes | Acquisition epoch timestamp (seconds) |
| `in_stock` | `bool` | No | False masks lot with zero weight (default `true`) |
| `conservation_hold` | `bool` | No | True masks lot with zero weight (default `false`) |
| `is_padding` | `bool` | No | True marks synthetic padding slot (default `false`) |

## 2. SQLite Schema (`curate_ckpt_store`)

- `curate_versions(version_id PK, generation, epoch, weights_json, bias, score_sum_num, score_sum_den, active_count, digest_hex, is_active, created_at, note)`
- `folio_commits(batch_key PK, query_id, version_id, generation, status, shards_json, retracted_shards_json, created_at)`
- `acid_holds(hold_id PK AUTOINCREMENT, batch_key, depot_id, status, attenuation_factor, min_ph, reason, ranker_version, generation, created_at)`

## 3. HTTP REST Contract

### `GET /healthz`
Returns `200 OK`:
```json
{
  "status": "ok",
  "service": "vellum-leather-rank",
  "active_version": 1,
  "active_generation": 1,
  "journal_mode": "memory"
}
```

### `GET /routes`
Returns `200 OK` with `{"routes": [...]}` listing all supported methods and paths.

### `GET /api/v1/vellum/versions`
Returns `200 OK` with `active`, `versions`, and `acid_holds`.

### `POST /api/v1/vellum/rank-commit`
Request body:
```json
{
  "batch_key": "commit-2026-01",
  "query_id": "codex-folio-1482-a",
  "window_cutoff_ts": 1735689600,
  "micro_batch_size": 4,
  "expected_version": 1,
  "expected_generation": 1,
  "target_profile": {"ph": 5.4, "shrinkage_c": 74.0, "thickness_mm": 1.15, "humidity_compat": 0.86},
  "candidates": []
}
```
Responses:
- `200 OK`: commit receipt, reduced summary, probability distribution, guard decisions, and updated ranker state.
  The response additionally carries the system-adjudicated quarantine policy and exclusion ledger:
  - `quarantine_policy`: `"hard_exclude"` — lots of a `quarantine` depot are removed from `summary.ranked_lot_ids`, `distribution.lot_ids`, the cohort moments, and the gradient update; they are not emitted as zero-score board rows.
  - `quarantined_depot_ids`: canonically sorted depot ids under hard quarantine.
  - `excluded_lot_ids` / `excluded_candidates`: the stripped red-rot lots with their depot, measurements, verdict, and reason.
  - `cohort_active` / `cohort_stats`: counts and shift-anchored moments fitted strictly on the non-quarantined clean cohort (masked/causal-excluded rows remain excluded as before).
  - `guard_decisions` and `acid_holds` still record every `quarantine`/`attenuate` verdict for audit; borderline `attenuate` depots (`attenuation_factor = 0.35`) remain on the board.
- `400 Bad Request`: invalid schema, non-finite numbers, or missing required fields.
- `409 Conflict`: stale `(expected_version, expected_generation)` conflict.

### `POST /api/v1/vellum/retract`
Request body: `{"batch_key": "...", "depot_id": "..."}`.
Returns `200 OK` with exact subtracted `revised_summary` and new generation checkpoint, or `400`/`409` on validation or concurrency errors.

### `POST /api/v1/vellum/rollback`
Request body: `{"target_version_id": 1, "expected_version": 2}` (`expected_version` optional).
Returns `200 OK` with `rollback`, `active_ranker`, and `guard_fence`.

## 4. CLI Contract

- `python3 -m vellum_leather_rank.cli demo [--sample-dir DIR] [--db-path PATH]`
- `python3 -m vellum_leather_rank.cli bench [--items N] [--batches B] [--seed S]`
- `python3 -m vellum_leather_rank.cli fault-replay`
- `python3 -m vellum_leather_rank.cli serve [--host HOST] [--port PORT] [--db-path PATH]`

## 5. Planned Phase-2 Schema Additions

- Optional `depot_partials` table for durable cross-restart retraction.
- Optional `batch_metrics` table for recording historical throughput and drift snapshots.
