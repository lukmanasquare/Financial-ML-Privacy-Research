# Evaluating Membership Inference Risks and Privacy-Preserving Defenses in Machine Learning Models for Financial Operations

Code, results and manuscript for the revised (version 2, December 2026) study.

> **Status.** This is a working paper. It has **not** been peer reviewed or published. The "internal reviews" in `docs/` are simulated reviews written by an AI system, not real peer review. Authorship and contribution statements must be completed and approved by the named author(s) before release.

## Overview

This repository measures how much a binary financial prediction ensemble reveals about whether a given person's record was in its training data (membership inference). It extends the collaborative [CIS545 Improve MCE project](https://github.com/megbry/CIS545-ImproveMCE), which studied image classification, to three public tabular financial datasets.

Each ensemble has E constituent models trained on disjoint partitions. The study compares output rules that decide what the ensemble releases:
- the plain average;
- the CIS545 exclusion rules MCE, HCE, CDE and KLD;
- TME, a trimmed-mean rule added in this study;
- rounding, label-only release and an oracle reference.

These rules are compared with two differentially private (DP) learners, under eight attacks that include the likelihood-ratio attack (LiRA).

Version 1 of this study (the `run.py` package, kept in `legacy_v1/`) was reproduced exactly before any change was made. Version 2 then corrected the problems listed in `docs/audit_report.md`:
- data leakage between roles;
- weak attacks;
- only three seeds;
- no formal-privacy comparator.

## Repository contents

| Path | Purpose |
|---|---|
| `src/fmlpriv/` | The library. All experimental logic lives here (see the code guide below). |
| `scripts/` | Command-line programs that prepare data, run experiment grids, analyse results and build the manuscript |
| `notebooks/` | Four executed Jupyter notebooks that reproduce the key results from the saved CSVs |
| `results/` | Raw per-game outputs (CSV shards), merged CSVs, run logs, seed-0 score arrays and mechanism outputs |
| `tables/` | Analysis tables T1–T12 (`.csv` and `.md`) written by `scripts/analyze.py` |
| `figures/` | Figures F2–F7 (`.png` and `.pdf`) written by `scripts/analyze.py` |
| `data/` | `README.md` with download links, file names, checksums and preprocessing. Raw data are not included. |
| `references/` | Candidate reference list, verification output and formatted reference entries |
| `manuscript/` | Manuscript source (`part1.md`, `part2.md`), embedded tables and the built `Manuscript_v2.docx` / `.pdf` |
| `legacy_v1/` | Version-1 script, its original `results.csv`, and the independent re-run |
| `docs/` | Technical supplement, audit report, simulated reviews with responses, list of experiments not completed, research summary |
| `requirements.txt` | Pinned Python dependencies |
| `LICENSE` | MIT License for new code (see Licence below) |

Each folder also has its own short `README.md`.

## Data acquisition

Download these three files from their original sources and put them in one folder outside the repository, keeping the file names. Check each source's terms before redistributing data.

| Source | Local file name | Outcome (1) |
|---|---|---|
| [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) | `bank+marketing.zip` | Subscribed to term deposit |
| [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | `default+of+credit+card+clients.zip` (or `...clients(1).zip`) | Default next month |
| [Lending Club accepted loans 2007–2018Q4](https://www.kaggle.com/datasets/wordsforthewise/lending-club) | `accepted_2007_to_2018Q4.csv.gz` | Charged Off (Fully Paid = 0) |

The preprocessing follows version 1 exactly:
- **Bank** uses `bank-full.csv` (45,211 records) and drops call `duration`, which is only known after the call.
- **Card** reads the XLS with header row 1 and drops `ID` (30,000 records).
- **Lending Club** reads 100,000-row chunks and keeps only Fully Paid and Charged Off loans. It takes a 4% sample per chunk (seed 42), then draws 30,000 records (seed 42). `issue_d` is dropped.

SHA-256 checksums of the raw and processed files are in [`data/README.md`](data/README.md). Unlike version 1, one-hot encoding is fitted only on a public reference partition (see Experimental design).

## Installation

Tested on Windows 11 with:
- Python 3.15.2;
- numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2;
- python-docx 1.2.0, xlrd 2.0.2, nbformat 5.11.1, nbclient 0.11.0, ipykernel 7.4.0.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

`diffprivlib` is not used, because it failed to import with scikit-learn 1.9. The two DP learners are implemented from their papers in `src/fmlpriv/models.py`.

## Running the experiments

All commands run from the repository root.

```bash
# 1. Prepare data (writes data/processed/*.csv.gz and manifest.json with checksums)
python scripts/prepare_data.py --raw <folder with the three raw files>

# 2. Quick check: one game, Card, seed 0, RF, 4 shadows (quick check)
python scripts/run_experiments.py --grid smoke

# 3. Full grids. --part i/n splits a grid into n shards that can run in parallel.
python scripts/run_experiments.py --grid main --save-scores --part 0/4   # also 1/4, 2/4, 3/4
python scripts/run_experiments.py --grid arch --part 0/3                 # also 1/3, 2/3
python scripts/run_experiments.py --grid dp --part 0/2                   # also 1/2
python scripts/run_experiments.py --grid size --part 0/2                 # also 1/2
python scripts/run_experiments.py --grid ensemble --part 0/2             # also 1/2

# 4. Mechanism test, then all tables and figures
python scripts/mechanism.py
python scripts/analyze.py
```

Runs are resumable, because each finished game is appended to the CSV and skipped on restart. On one CPU core, one game takes about:
- 45–60 s for RF and HGB;
- about 90 s for MLP;
- about 6 s for DP-RDT.

The full set of 375 games was run on an AMD Ryzen 7 5825U laptop processor using parallel shards. Logs are in `results/logs/`.

| Grid | Games | What varies |
|---|---|---|
| `main` | 90 | 3 datasets × 10 seeds × {RF, LR, HGB}; all 10 output rules |
| `arch` | 45 | 3 datasets × 5 seeds × {ET, RF-L25, MLP}; all 10 output rules |
| `dp` | 150 | 3 datasets × 5 seeds × DP-LR (ε = 0.5, 1, 2, 4, 8, 16) and DP-RDT (ε = 1, 4, 16, 64); rules Mean, MCE, KLD |
| `size` | 45 | RF, constituent size m ∈ {250, 500, 2000}, 5 seeds; six rules |
| `ensemble` | 45 | RF, ensemble size E ∈ {3, 7, 10}, 5 seeds; six rules |

## Experimental design (one "game")

A game is one combination of dataset, seed, architecture, ensemble size E (default 5), constituent size m (default 1,000) and number of shadow ensembles K (default 16). The dataset is randomly permuted, with seed `10000 × dataset index + seed`, and split into disjoint blocks:

| Block | Size | Use |
|---|---|---|
| Candidate pool | 2 × E × m (10,000 by default) | Half are target members, split into E partitions of m. The other half are non-members. |
| Public reference | 2,000 | One-hot vocabulary and DP scaling bounds only |
| Defender calibration | 2,000 | Expected calibration error (ECE) for HCE on the target |
| Attacker calibration | 2,000 | ECE for HCE on the attacker's shadows |
| Test | up to 5,000 | Predictive utility only; never seen by attacks |

The attacker trains K = 16 shadow ensembles, each on a fresh random half of the candidate pool. Every candidate is therefore "in" about 8 shadows and "out" of about 8 (the LiRA online setting). Every shadow-based attack applies the same output rule to its shadows as the target does (defense-adaptive). `LiRA-naive` deliberately does not, to show how much adaptivity matters.

## Code guide

### `src/fmlpriv/data.py`: loading and encoding

| Function or class | Role |
|---|---|
| `load_bank(raw)` | Opens `bank+marketing.zip` → `bank.zip` → `bank-full.csv`, sets `y` = subscribed, drops `duration` |
| `load_card(raw)` | Opens the card zip (either file name), reads the XLS with header row 1, drops `ID` |
| `load_lendingclub(raw)` | Chunked read of the selected Lending Club columns, keeps resolved loans, does the 4% + 30,000 seeded sample, sets `y` = Charged Off, drops `issue_d` |
| `prepare_all(raw, out)` | Runs the three loaders and writes deterministic gzip CSVs (`mtime 0`, so the checksums are stable) |
| `load_processed(proc, name)` | Reads a processed CSV and returns features, labels, and the categorical and numeric column lists |
| `Encoder` | One-hot encoder whose vocabulary is fitted **only** on the public reference block. Numeric NaNs are kept and imputed inside each model. |

### `src/fmlpriv/models.py`: constituent models and DP learners

| Function or class | Role |
|---|---|
| `make_model(name, seed, scaler)` | Builds one constituent:<br>• `RF`: 50 trees, min leaf 1<br>• `RF-L25`: min leaf 25<br>• `ET`: extra trees<br>• `HGB`: histogram gradient boosting, 100 iterations<br>• `LR`: standardised logistic regression<br>• `MLP`: 64-64 network<br>• `DP-LR-<ε>` and `DP-RDT-<ε>` |
| `PublicScaler` | Median-imputes, standardises and clips to ±3 SD using public-reference statistics. `unit()` also scales rows to L2 norm ≤ 1, as objective perturbation requires. |
| `DPLogisticRegression` | Objective perturbation for L2-regularised logistic regression (Chaudhuri, Monteleoni & Sarwate, 2011, Algorithm 2), with λ = 0.01. It adds a random linear term with Gamma-distributed norm, then solves with L-BFGS. |
| `DPRandomDecisionTrees` | Random decision trees (Jagannathan et al.): 10 trees of depth 5 with data-independent splits. Leaf class counts get Laplace(T/ε) noise. |

Constituents train on disjoint partitions, so an ensemble of ε-DP constituents is ε-DP for any one record (parallel composition). The DP code follows the papers and was checked against their noise scales, but it has **not** been independently audited (`docs/incomplete_experiments.md`).

### `src/fmlpriv/defenses.py`: output rules

`P` is an (n × E) matrix of positive-class probabilities. `apply(P, method, ece_vec, owner)` returns the released probability and the index of the excluded constituent (−1 if none). For MCE, CDE, HCE and TME, confidence is measured toward the majority-vote class (`majority_conf`).

| Rule | What is released |
|---|---|
| Mean | Average of all E probabilities |
| MCE | Average after removing the constituent with the highest majority-class confidence |
| HCE | As MCE, but confidence is multiplied by (1 + ECE) of that constituent |
| CDE | Average after removing the constituent furthest from the mean majority-class confidence |
| KLD | Average after removing the constituent with the largest Bernoulli KL divergence from the ensemble mean |
| TME | **New in this study.** Removes both the most and the least confident constituent, then averages the rest (a trimmed mean). |
| Rounded | Mean rounded to 1 decimal place |
| Label | Hard label only (0 or 1) |
| Oracle | Removes the constituent that actually trained the record. This needs membership knowledge, so it is an unattainable reference. |
| OracleR2 | Oracle rounded to 2 decimals, which closes the averaging-granularity side channel described in Section 4.4 |

Other functions:
- `ece(p, y, bins=10)` computes the confidence-based expected calibration error.
- `_drop(P, idx)` averages without one column.

### `src/fmlpriv/attacks.py`: membership-inference attacks

All scores are oriented so that a larger value means "member". The attacker knows each candidate's true label.

| Attack | Score |
|---|---|
| Confidence | max(p, 1 − p) |
| Loss | Probability assigned to the true label |
| Gap | 1 if the prediction is correct, else 0 (label-only) |
| Shadow-LR | Logistic regression trained on 4 shadows' released outputs. It uses 7 features (`features()`): probability, confidence, true-label probability, log loss, correctness, label, and logit. |
| Shadow-GBM | Same features, with a gradient-boosting attack model |
| LiRA-offline | One-sided z-score of the target's logit against the shadows where the record was **out** |
| LiRA-online | Gaussian likelihood ratio, in-shadows vs out-shadows. It uses per-record means and globally pooled variances (Carlini et al., 2022). |
| LiRA-naive | LiRA-online computed on **undefended** shadows (non-adaptive baseline) |

Helper functions:
- `phi()` is the clipped logit of the true-label probability.
- `lira()` runs the likelihood-ratio test.
- `run_attacks()` runs all eight attacks.
- `attack_metrics()` returns AUC, advantage, TPR at 1% FPR and TPR at 0.1% FPR.

### `src/fmlpriv/stats.py`: statistics

| Function | Role |
|---|---|
| `paired_summary(d)` | For paired differences across games, returns:<br>• the mean;<br>• t-interval and 10,000-sample bootstrap interval;<br>• paired t-test and Wilcoxon signed-rank p-values;<br>• the number of positive and negative games. |
| `holm(p)` / `bh(p)` | Holm family-wise and Benjamini–Hochberg false-discovery-rate adjustment |
| `delong_paired(y, s1, s2)` | Paired DeLong test for two AUCs on the same records. Reported only as a descriptive within-game count. |

### `src/fmlpriv/experiment.py`: one game

| Function | Role |
|---|---|
| `run_game(...)` | Runs one game:<br>1. Builds the partitions and fits the encoder and scaler on the reference block.<br>2. Trains the target ensemble and computes per-constituent ECE.<br>3. Trains K shadow ensembles.<br>4. For every output rule, computes released outputs and runs all attacks.<br>5. Computes utility (predictive AUC, accuracy, Brier score), timing, DeLong vs Mean, and mechanism diagnostics such as how often the excluded constituent is the record's owner.<br>Returns attack rows and diagnostic rows. With `save_scores`, it saves every record-level score to `.npz`. |
| `_fit_ensemble(...)` | Trains E constituents on their partitions and predicts on the requested blocks |

### `scripts/`: command-line programs

| Script | Role | Writes |
|---|---|---|
| `prepare_data.py` | Runs `prepare_all` and records SHA-256 of raw and processed files | `data/processed/*.csv.gz`, `manifest.json` |
| `run_experiments.py` | Defines the grids (`smoke`, `main`, `arch`, `dp`, `size`, `ensemble`) and runs them with `--part i/n` sharding and resume | `results/<grid>[.partXofN]_attacks.csv`, `_diagnostics.csv`, `results/scores/*.npz` |
| `mechanism.py` | Rebuilds the 30 main RF target ensembles with the same random stream. It labels each member typical or atypical (whether its label agrees with the E − 1 constituents that did not train on it) and measures how often each rule excludes the record's owner. It also measures LiRA hits by typicality from the seed-0 scores. | `results/mechanism_owner_hits.csv`, `mechanism_lira_hits.csv` |
| `analyze.py` | Merges shards. Builds tables T1–T12, including the paired tests: 153 per architecture, with Holm and BH. Draws figures F2–F7. | `results/*_merged.csv`, `tables/`, `figures/` |
| `verify_references.py` | Checks each candidate reference against Crossref (DOIs), DataCite/arXiv, or the official page. Needs network access; no personal data is sent. | `references/verified_references.csv` |
| `format_references.py` | Formats APA entries using only the metadata returned by the verifying source, and applies documented corrections | `references/references.csv` |
| `check_citations.py` | Cross-checks in-text citations against the verified list | `manuscript/cited_keys.txt` |
| `make_manuscript_tables.py` | Derives the compact manuscript tables from `tables/` | `manuscript/T_*.csv` |
| `build_manuscript.py` | Assembles the manuscript text, tables, figures and references into Word, numbering tables and figures automatically | `manuscript/Manuscript_v2.docx` |
| `make_notebooks.py` | Generates and executes the four notebooks (about 2 minutes) | `notebooks/*.ipynb` |
| `build_docs.py` | Builds the technical supplement from `docs/appendix_src.md` and converts the docs to Word | `docs/*.md`, `docs/*.docx` |

The manuscript PDF was exported from the `.docx` with Microsoft Word.

### `notebooks/`

| Notebook | What it shows |
|---|---|
| `01_reproduce_v1.ipynb` | Compares the version-1 `results.csv` with the re-run. Predictive metrics match exactly; attack AUC matches within 5.9e-5. HCE equals MCE in 27 of 27 RF rows. |
| `02_main_results.ipynb` | Main attack and utility tables. Re-runs Card / seed 0 / RF live and confirms the stored numbers (maximum difference 0.0). |
| `03_robustness_dp.ipynb` | Training-size, ensemble-size and DP ε sweeps |
| `04_statistics_mechanism.ipynb` | Paired tests with multiplicity control; owner-exclusion rates by typicality |

### `legacy_v1/run_v1.py`: version-1 benchmark (unchanged)

Kept for reproduction only:
- `datasets()` loads data;
- `ece()`, `defend()`, `features()` and `metrics()` are the v1 helpers;
- the main loops cover 3 datasets × 3 seeds × {RF, LR} × 6 rules × 3 attacks = 324 rows.

Run it with `python legacy_v1/run_v1.py <raw data folder>`.

## Output columns

`results/*_attacks.csv` has one row per game × output rule × attack:

| Column | Meaning |
|---|---|
| dataset, seed, arch, E, m, K | Game configuration |
| n_members, n_nonmembers, n_test | Block sizes |
| defense, attack | Output rule and attack |
| attack_auc | Membership ROC-AUC (0.5 = chance) |
| advantage | Maximum TPR − FPR (optimistic: threshold chosen on the evaluation data) |
| tpr_at_1pct, tpr_at_01pct | Highest TPR at FPR ≤ 1% and ≤ 0.1% (also optimistic) |
| predictive_auc, accuracy, brier, test_prevalence | Utility on the held-out test block |
| fit_seconds, shadow_seconds, attack_seconds, defense_ms_per_1k | Timing: target training, attacker shadow training, attacks, and output rule per 1,000 queries |
| delong_diff, delong_p | Within-game DeLong comparison with Mean (descriptive only) |

`results/*_diagnostics.csv` has one row per game × output rule:
- `owner_hit_rate`, with `chance_rate` = 1/E;
- the mean shift in true-label probability for members and non-members;
- the overlap of LiRA top-1% sets with Mean;
- the Spearman rank correlation with Mean;
- the mean and SD of constituent ECE.

To summarise without re-running:

```python
import pandas as pd
r = pd.read_csv('results/main_attacks_merged.csv')
print(r[r.arch == 'RF'].pivot_table(index='defense', columns='attack', values='attack_auc').round(4))
```

## Main results (RF, 3 datasets × 10 seeds, from `tables/T3` and `T4a`)

| Rule | LiRA-online AUC | LiRA-online TPR @ 1% FPR | Strongest attack AUC |
|---|---:|---:|---:|
| Mean | 0.691 | 0.069 | 0.693 |
| MCE | 0.664 | 0.075 | 0.666 |
| HCE | 0.664 | 0.075 | 0.666 |
| CDE | 0.569 | 0.019 | 0.604 |
| KLD | 0.544 | 0.018 | 0.578 |
| TME | 0.611 | 0.020 | 0.641 |
| Rounded | 0.618 | 0.017 | 0.647 |
| Label | 0.517 | 0.025 | 0.521 |
| Oracle | 0.521 | 0.016 | 0.966 (Shadow-GBM) |
| OracleR2 | 0.523 | 0.017 | 0.544 |

These results support three conclusions:
1. MCE lowers average-case AUC but **raises** low-FPR exposure compared with Mean, in 30 of 30 RF games.
2. Exact oracle exclusion leaks through output granularity unless it is rounded.
3. AUC near 0.5 does not by itself establish privacy.

Paired tests, DP results and utility costs are in the manuscript and in `tables/`.

## Reproducibility status and limitations

- Version 1 was re-run from the original files. Predictive metrics matched exactly and attack AUC matched within 5.9e-5. The small differences are consistent with library-version effects; their cause was not isolated.
- Version 2 is deterministic for a given seed in the stated environment. Other library versions may change numbers slightly (`docs/technical_appendix.md`, S1).
- Advantage and TPR thresholds are optimistic. Statistical inference uses AUC.
- LiRA uses 16 shadows with pooled variance, so its results are lower bounds on leakage. RMIA, per-example variances, DP-SGD, temporal and subgroup analyses, and an independent DP audit were **not** run. See `docs/incomplete_experiments.md`.
- These are small public datasets and models, so the numbers are not production estimates.

## Attribution and licence

This work builds on the 2025 CIS545 collaborative project [CIS545-ImproveMCE](https://github.com/megbry/CIS545-ImproveMCE), whose authors are listed in the manuscript. MCE originates in MIAShield (Jarin & Eshete, 2023). The MCE, HCE, CDE and KLD rules here are re-implemented for the binary tabular case from that project's definitions.

New code is released under the MIT License (`LICENSE`); the copyright holder is to be confirmed by the author. The licence of the original CIS545 repository could not be determined. Confirm its terms with its authors before reusing derived code. The datasets keep their own terms.

The version-2 code, analyses and drafts were produced with an AI system (Claude, Anthropic) at the author's direction. This is disclosed in the manuscript. No raw financial data, private documents or model weights are included.

Cite the manuscript by its actual status (unpublished working paper, December 2026). Do not add a DOI or publication date until one exists.

## Before making this repository public (author's checklist)

1. Create the repository under your own GitHub account and keep it private while you review it.
2. Upload this folder. `.gitignore` already excludes raw and processed data.
3. Check in a clean environment that `pip install -r requirements.txt` and `--grid smoke` run.
4. Complete the author-contribution statement in the manuscript and in `docs/`, and fill in the copyright holder in `LICENSE`.
5. Consider leaving `docs/RFE_section_1_7_research_summary.*` out of a public repository; it is a personal document.
6. Switch to public only after explicit approval, and record the actual release date.
