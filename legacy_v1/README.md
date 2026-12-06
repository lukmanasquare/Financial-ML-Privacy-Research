# legacy_v1

| File | Contents |
|---|---|
| `run_v1.py` | The version-1 benchmark script, unchanged. Covers 3 datasets × seeds 11/22/33 × {RF, LR} × 6 rules × 3 attacks = 324 rows. |
| `results_v1_original.csv` | The original version-1 `results.csv` |
| `results_v1_reproduced.csv` | Output of re-running `run_v1.py` on the same raw files in the version-2 environment |

To reproduce, run `python legacy_v1/run_v1.py <raw data folder>`. Back up `results.csv` first, because the script writes beside itself.

The comparison is in `notebooks/01_reproduce_v1.ipynb` and `tables/T2_v1_reproduction`. Predictive metrics are identical, and attack AUC is within 5.9e-5. Version 1's known problems are listed in `docs/audit_report.md`.