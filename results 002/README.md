# results

These are the raw outputs of `scripts/run_experiments.py` and `scripts/mechanism.py`. Column definitions are in the main README under "Output columns".

| File pattern | Contents |
|---|---|
| `<grid>.partXofN_attacks.csv` | One row per game × output rule × attack, as written by each parallel shard |
| `<grid>.partXofN_diagnostics.csv` | One row per game × output rule (owner-exclusion rate, probability shifts, ECE) |
| `<grid>_attacks_merged.csv`, `<grid>_diagnostics_merged.csv` | Shards merged by `analyze.py` |
| `all_attacks_combined.csv` | `main` and `arch` grids together (all six non-DP architectures) |
| `mechanism_owner_hits.csv` | Owner-exclusion rate per dataset × seed × rule × typical/atypical |
| `mechanism_lira_hits.csv` | LiRA hits at 1% FPR by typicality (seed 0) |
| `scores/*.npz` | Record-level scores for every rule × attack, main grid, seed 0 only. These are large files and can be left out of the GitHub upload. |
| `logs/` | stdout and stderr of each shard run, including per-game timing |

Grids: `main` (90 games), `arch` (45), `dp` (150), `size` (45), `ensemble` (45), for a total of 375.