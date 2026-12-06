# notebooks

These notebooks are generated and executed by `python scripts/make_notebooks.py`. They read the saved CSVs in `results/` and `tables/`. Notebook 02 also re-runs one game live, which needs `data/processed/`.

| Notebook | Contents |
|---|---|
| `01_reproduce_v1.ipynb` | Version-1 reproduction check, and HCE = MCE in 27 of 27 v1 RF rows |
| `02_main_results.ipynb` | Main attack and utility results. Live re-run of Card / seed 0 / RF, matching stored values exactly. |
| `03_robustness_dp.ipynb` | Training-size, ensemble-size and DP ε sweeps |
| `04_statistics_mechanism.ipynb` | Paired tests with multiplicity correction; owner-exclusion rates by typicality |

To open them, run `python -m pip install notebook`, then `jupyter notebook` from the repository root.