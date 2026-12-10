# Engineering Design: `vellum_leather_rank`

## 1. Architectural Overview

`vellum_leather_rank` models the end-to-end retrieval, feature alignment, multi-depot aggregation, ranker weight updating, conservation safety guarding, and checkpoint persistence workflow for archival vellum codex leather selection.

All components rely strictly on the Python 3.11 standard library (`sqlite3`, `fractions`, `decimal`, `math`, `statistics`, `http.server`, `argparse`, `tracemalloc`, `hashlib`, `json`, `threading`).

### Subpackage Dependency Graph

```text
folio_query_batch
        |
        v
tannage_feat_norm
        |
        v
archive_shard_sum
     /      \
    v        v
binding_rank_acc   acid_skin_guard
     \      /
      v    v
  curate_ckpt_store
        |
        v
folio_parity_bench
```

Every cross-module import crosses only public module facades (`__init__`, `contracts`, `service`), keeping each business subpackage independently testable and free of cyclic dependencies.

## 2. Numerical Stability & Partition Invariance

### 2.1 Causal Window Fencing & Mask Isolation

Historical codex restoration evaluations must not observe leather lots acquired after the query's `window_cutoff_ts`. `folio_query_batch` rejects candidates with `acquisition_ts > window_cutoff_ts` prior to normalization and aggregation.

Out-of-stock lots, conservation-held lots, sentinel IDs (`PAD_*`, `SENTINEL_*`, `VOID_*`), and explicit padding entries receive `mask_weight = 0.0` and `active = False`. Downstream modules (`tannage_feat_norm`, `archive_shard_sum`, `binding_rank_acc`, `acid_skin_guard`) skip inactive entries completely so arbitrary padding never perturbs means, variances, score sums, or gradients.

### 2.2 Shift-Anchored Centered Moments & Bounded Mismatch Scaling

Archival measurement streams with large shared offsets can lose precision under naive squared-sum variance formulas. `tannage_feat_norm` sorts active values per feature, anchors them to the minimum observed value, and computes shifted means and squared deviations in high-precision `Decimal` arithmetic. When cohort variance falls below `variance_floor` (or the active cohort is empty), standardized features safely fall back to `0.0`.

Mismatch distances between candidate hides and the folio `TargetProfile` are converted to `(0.0, 1.0]` confidence values via a branch-safe negative-exponential ratio that avoids overflow even for extreme deviations.

### 2.3 Exact Rational Quantized Reduction & Late Retraction

Floating-point addition depends on grouping and traversal order. `archive_shard_sum` converts finite inputs into fixed-scale `fractions.Fraction` values (`10^9` denominator). Because rational addition and subtraction are strictly associative and commutative:

- Single-item streaming, micro-slice accumulation, full-pool evaluation, random permutations, depot sharding, and padded streams yield identical `score_sum`, `feature_sums`, `digest_hex`, and canonical reranked `lot_id` orderings.
- Retracting a late or defective depot shard subtracts its exact `ShardPartial` from the merged `ReducedPoolSummary`, reproducing the exact state as if that depot had never participated.

### 2.4 Extreme Logit Normalization & Red-Rot Quarantine

`acid_skin_guard` inspects each depot's hide pH and collagen shrinkage temperature alongside cross-depot robust median/MAD dispersion. Severely acidic or degraded shards (`ph < 3.5` or shrinkage below `58.0 C`, or red-rot hit ratio `>= 0.5`) are quarantined (`status="quarantine"`, `attenuation_factor = 0.0`) and logged to `acid_holds`, while borderline drift (`ph < 4.3` or a robust MAD outlier) is soft-attenuated (`0.35`) and remains selectable.

The system adjudicates the zero-score listing trade-off with a **hard-exclusion policy** (`QUARANTINE_POLICY_HARD_EXCLUDE`): the guard verdict is computed first from the canonical depot shards, and every lot of a quarantined depot is then removed simultaneously from (a) the cohort fed to the shift-anchored feature moments, so red-rot extremes can no longer pull the good-hide pH/shrinkage/thickness/humidity baseline, (b) the exact reducer's `ranked_candidates` and the peak-shifted probability distribution (no misleading `0.0` board rows), and (c) the micro-batch gradient packet. The quarantine verdict and its `acid_holds` audit row are preserved, and the commit checkpoint records the reduced clean pool. An all-quarantined pool yields an empty board and empty-cohort moments without error.

Acid attenuation is a per-depot property, not a per-partition one. `ArchiveShardSumService.build_shard_partial` accepts an `attenuation_by_depot` map and resolves each feature's factor from its own `depot_id`; therefore a micro-slice that mixes several depots applies the same rational-scaled factors as the canonical depot-shard reduction. Combined with `Fraction` associativity and the `(-score, lot_id, depot_id)` tie-break, the guarded board is bit-exact across `full`, `single`, `micro`, `shuffled`, `multi_depot`, and `padded` schedules. `FolioParityBenchService.verify_acid_parity` verifies this six-mode invariant on a deterministic red-rot/drift pool, and `pipeline.run_fault_replay` additionally commits the same acid pool under canonical, shuffled + micro-size-1, and post-rollback + micro-size-3 schedules, asserting identical order and digest against the parity baseline.

Candidate ranking probabilities are computed in peak-shifted log-domain so logits spanning `[-1e6, +1e6]` produce finite log-partition values and normalized probabilities summing to `1.0`.

## 3. Transactional Concurrency & Cross-Module Rollback Isolation

`curate_ckpt_store` persists state in SQLite WAL mode across three tables:

- `curate_versions`: immutable ranker weights, exact rational score sums (`score_sum_num`, `score_sum_den`), active counts, digests, and `(version_id, generation)` markers.
- `folio_commits`: idempotent commit ledger keyed by unique `batch_key` with recorded shard lists and retracted shard lists.
- `acid_holds`: audit trail of attenuated and quarantined archival depots.

All mutating operations run inside `BEGIN IMMEDIATE` transactions. Commits verify `(expected_version, expected_generation)` against the live active row before advancing, while duplicate `batch_key` submissions replay the committed checkpoint idempotently.

Rolling back to a prior version or retracting a shard increments `generation = max_generation + 1`. The pipeline synchronizes both `binding_rank_acc` and `acid_skin_guard` to the restored `(version_id, generation)`, ensuring in-flight gradient packets or shard evaluations generated under the abandoned branch are immediately rejected.

## 4. Phase-2 Extension Points

1. **Durable Partial Checkpoints**: Persist per-depot rational partials in a dedicated SQLite table so late retractions work across server restarts.
2. **Asynchronous Depot Ingestion Queue**: Add bounded background ingestion workers with backpressure while keeping `BEGIN IMMEDIATE` fencing intact.
3. **Conservation Audit Exports**: Add CSV/JSONL export endpoints for historical `acid_holds` and version diffs.
