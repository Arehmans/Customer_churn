# Test report: `kkbox_churn_official_benchmark.ipynb`

**Status: tested on synthetic fixtures only.** The notebook has **not** been run on the real Kaggle KKBox data, in either smoke or full mode. No real results exist yet.

## What was run
The notebook was executed top to bottom with `jupyter nbconvert --execute`, using its built-in fixture generator (`DATA_SOURCE="fixture"`, about 6,000 synthetic customers and about 100k transactions in the official schema).

| Fixture | What it exercises | Modes run | Self-tests |
|---|---|---|---|
| A | `.7z` archives extracted with py7zr; `transactions.csv` covers through 2017-02-28; `transactions_v2.csv` has March rows plus 200 rows that duplicate February rows exactly | full, smoke (50% hash sample) | 22/22 full, 23/23 smoke |
| B | Extracted CSVs; `transactions.csv` ends on 2017-02-14; `transactions_v2.csv` starts on 2017-02-01, so the overlap is exact duplicates | full, smoke | 22/22 full, 23/23 smoke |
| A, second run on the same files | Extraction manifest and Parquet bucket reuse | full | passed; log shows "reusing extraction … manifest matches" |

Library versions:
- Python 3.13, Polars 2.2.0, scikit-learn 1.9.1, LightGBM 4.7.0, pyarrow 26.
- Fixture A full and fixture B smoke were run again with **Polars 1.12.0, scikit-learn 1.5.2, pandas 2.2.3 and pyarrow 18.1**, as a stand-in for an older Kaggle image. That rerun caught an `is_in` API difference, which is now fixed.

## What the self-tests check (fixture runs)
- **File discovery:**
  - A decoy *Music Recommendation* dataset (`song_id`/`target`, `songs.csv`) is rejected.
  - A stale `train.csv` without `is_churn` in the working directory is never read.
  - A stale extraction folder without a manifest is not reused.
  - Label validation rejects a file with no `is_churn`, duplicated `msno` values, or a non-binary label.
- **Deciding on `transactions_v2.csv`:**
  - Fixture A: v1 covers both cutoffs, so v2 is **not** combined, and its duplicate overlap is still reported.
  - Fixture B: v1 is too short, so v2 is combined with exact duplicates removed (anti-join on all columns), after a contiguity check.
- **Feature cutoffs:**
  - Both snapshots match an independent pandas reference on every customer for n_txn, n_txn_30d, n_cancel, paid_sum, days_since_last_txn, auto_renew_rate, last_list_price, last_is_auto_renew and days_to_last_recorded_expiry.
  - Sentinel list prices on post-cutoff rows (5555 in February, 7777 after Feb 28) never appear in the matching snapshot.
- **Left join:** cohort IDs with no transaction history are kept: 142 in February and 127 in March.
- **Splits and freezing:**
  - The four February subsets are disjoint and complete.
  - The early-stopping split lies inside dev.
  - All choices are written to `frozen_choices.json` and hash-checked before March is scored.
- **Smoke mode:** the same hash sample is applied to the labels and the transactions.

## Not tested
- The real Kaggle files: archive names and layout, the real date ranges, and the real v1/v2 overlap.
- Runtime and peak memory at full scale (about 21.5M transaction rows). The pipeline is built to stay memory-bounded: 64 MB CSV blocks, 32 hash buckets and eager Polars per bucket, with no streaming engine. Its memory use has not been measured on that volume.
- Whether the Kaggle image has a `7z` binary. If it doesn't, the notebook falls back to py7zr and installs it with pip, which needs internet turned on.

Metric values from the fixture runs are synthetic and mean nothing as results.
