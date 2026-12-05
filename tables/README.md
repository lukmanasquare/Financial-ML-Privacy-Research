# tables

These tables are written by `scripts/analyze.py`. Each one is saved as `.csv` and as a Markdown `.md`.

| Table | Contents |
|---|---|
| T1 | Datasets: rows, features, positive rate |
| T2 | Version-1 reproduction: maximum difference and share identical, per metric |
| T3 | Mean attack AUC by architecture × rule × attack |
| T4a / T4b / T4c | TPR at 1% FPR, TPR at 0.1% FPR, and advantage |
| T5 | Predictive AUC (per dataset), accuracy and Brier score |
| T6 | Paired tests against Mean. `T6_paired_tests_full.csv` has all 153 tests per architecture; `_key` is a subset. |
| T7 | Redistribution: how many attacks each rule makes better or worse |
| T8 | DP sweep: attack AUC, TPR and utility by ε |
| T9 | Robustness to constituent size m and ensemble size E |
| T10 | Overhead: fitting, shadow training and rule application time |
| T11 | Owner-exclusion rates by typicality |
| T12 | LiRA hits by typicality |

The manuscript uses compact versions of these tables (`manuscript/T_*.csv`), built by `scripts/make_manuscript_tables.py`.