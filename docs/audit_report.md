# Audit report: version-1 manuscript, code and results

Prepared 2 December 2026 as part of the version-2 revision. It was produced with an AI system (Claude, Anthropic) at the author's direction. The author should review it before relying on it.

## 1. Materials audited

| Item | Description |
|---|---|
| `Lukman_Expanded_Journal_Manuscript.docx` | The version-1 manuscript |
| `results.csv` | 324 rows |
| `Lukman_Reproducibility_Package (7).zip` | `run.py`, README, `requirements.txt`, `experiment.ipynb`. All copies of the package supplied were byte-identical by SHA-256. |
| `CIS545-ImproveMCE-main.zip` | The 2025 course-project repository, CIFAR-10/AlexNet |
| 2025 course report PDF | "Improving Model Confidence Based Exclusion (MCE)" |
| Raw data | The three raw data files; checksums are in `data/README.md` |

## 2. Reproduction of version 1

`legacy_v1/run_v1.py` (the unmodified v1 `run.py`) was re-run on the same raw files. All 324 rows were matched on (dataset, seed, model, defense, attack). Notebook 01 regenerates the comparison.

| Metric | Max abs. difference | Share identical |
|---|---|---|
| Predictive AUC | 0 | 100% |
| Accuracy | 0 | 100% |
| Attack AUC | 5.9e-5 | 86.1% |
| Advantage | 0.0026 | 95.7% |
| TPR (v1 column `tpr01`) | 0.0032 | 96.6% |

**Conclusion.** The version-1 numbers are genuine outputs of the version-1 code. The small attack-metric differences are consistent with library-version effects in the shadow attack classifier; their exact cause was not isolated.

## 3. Findings

Table A3 in the manuscript appendix lists the findings in compact form. They are expanded here. Severity is the reviewer's judgement: **High** = can change conclusions; **Medium** = biases magnitudes or interpretation; **Low** = documentation or hygiene.

| ID | Severity | Finding | Evidence | Correction in v2 |
|---|---|---|---|---|
| A1 | High | Only population-level attacks: confidence, loss, and a logistic shadow classifier on the released score | `run.py` attack functions | Eight attacks, including offline/online LiRA (K = 16), a GBM shadow and a label-only gap attack. All shadow attacks are defense-adaptive. |
| A2 | Medium | Advantage and TPR thresholds selected on the evaluation ROC (optimistic) | `run.py` | Retained for comparability and labelled optimistic; AUC used for inference |
| A3 | Low | `pd.get_dummies` on the full dataset before splitting (transductive vocabulary) | `run.py` preprocessing | Vocabulary fitted on a disjoint public reference partition |
| A4 | Medium | Utility measured on the same non-members used as attack negatives | `run.py` | Separate held-out test set |
| A5 | High | Three seeds, descriptive statistics only, no multiplicity control | `results.csv`; manuscript tables | 10 seeds (main grid); paired t, bootstrap and Wilcoxon tests; BH and Holm over 153 tests per architecture; within-game DeLong |
| A6 | High | No formal-privacy comparator and no ideal-exclusion reference | Manuscript | DP-LR and DP-RDT ε sweeps; Oracle and OracleR2 |
| A7 | Medium | HCE identical to MCE in all 27 RF rows | `results.csv` (verified in notebook 01: 27 of 27) | Reported; explained by majority-class anchoring and similar ECEs (Section 4.2) |
| A8 | Low | The 2025 report describes KLD against member/non-member reference distributions; the code compares each constituent with the consensus | Report vs. repository | Code behaviour adopted and documented |
| A9 | Low | A 2025 code comment says MCE excludes the *lowest*-confidence model; the code excludes the highest | Repository | Behaviour (argmax) adopted and documented |
| A10 | Medium | 2025 HCE calibration used the same non-member loader as evaluation | Repository | Separate defender calibration set |
| A11 | Medium | v1 manuscript gave mechanism explanations without measuring which constituent is excluded | Manuscript | Owner identity recorded; owner-exclusion rates measured |
| A12 | Low | Timing combined fitting and prediction | `run.py` | Rule application, fitting and attacker shadow cost timed separately |

## 4. Claims in the version-1 manuscript that do not survive

These claims were removed or reversed in version 2.

- **Claim: confidence-based exclusion reduces membership risk.** Under LiRA, MCE lowers mean AUC by 0.027 but **raises** TPR at 1% FPR by 0.006, in 30 of 30 RF games. The average-case reduction coexists with greater exposure of atypical records.
- **Claim: the defenses form a ranking that holds across attacks.** Rankings change with the attack. For example, KLD and CDE raise the confidence attack's AUC while sharply reducing LiRA (manuscript Table A5 and Figure A2).
- **Impact language.** Statements implying effects on institutions or national-level importance are not supported by a benchmark on three public datasets. They were replaced by the bounded discussion in Sections 7–8.

## 5. Residual risks not removed by the revision

These items are listed in `docs/incomplete_experiments.md` and in Section 9 of the manuscript:
- optimistic thresholds;
- pooled-variance LiRA, not per-example;
- DP implementations not independently audited;
- no temporal or subgroup analysis;
- seeds are replications within one benchmark, not independent datasets.
