# Experiments not completed, and why

The revision brief asked for these experiments, or a careful reviewer would expect them, but they were **not** run. No results are reported for them anywhere in the manuscript or the repository.

| Experiment | Status | Reason | Expected effect on conclusions |
|---|---|---|---|
| DP-SGD neural networks and DP gradient-boosted trees | Not run | No DP library compatible with the pinned environment was available (diffprivlib failed to import with scikit-learn 1.9; Opacus/PyTorch not installed). Only two DP learners were implemented from their papers within the session. | DP comparisons cover only two simple DP learners. Stronger DP learners might narrow the utility gap further, but this is untested. |
| RMIA (Zarifzadeh et al., 2024) | Not run | Time and compute budget; LiRA was prioritised | Measured leakage is a lower bound. RMIA is often stronger at low FPR with few shadows. |
| LiRA with per-example variances; more than 16 shadows | Not run | Compute; pooled variance is the recommended setting for few shadows | As above: a lower bound |
| Two-decimal (or coarser) rounding applied to MCE/CDE/KLD/TME | Not run | Only Mean and Oracle were rounded (Rounded = Mean to 1 decimal; OracleR2 = Oracle to 2 decimals) | Combined defenses are untested; no claim is made about them |
| Temporal holdout (e.g. train on earlier Lending Club vintages) | Not run | `issue_d` was dropped in v1 and kept out for comparability | External validity under drift is unknown |
| Subgroup or fairness analysis of who is exposed | Not run | Demographic attributes were not analysed. "Atypical" is defined relative to the model, not to people. | No claim is made that any demographic group is more exposed |
| Independent empirical DP audit (e.g. canary or one-run auditing) | Not run | Out of scope for the session | DP implementations follow the papers and pass noise-scale checks, but they are not formally verified |
| Larger, production-scale models and proprietary data | Not possible | No access; only public datasets were used | Magnitudes should not be read as production estimates (manuscript Section 9) |
| Attribute inference, reconstruction, model extraction | Not run | Outside the membership-inference scope | — |
| Confirmatory, preregistered test of the anchoring account | Not possible in this revision | The account was formulated after interim results | The mechanism evidence is post hoc plus a targeted follow-up test, not confirmatory |
| Real peer review | Not done | The five "reviews" in `internal_reviews.md` are simulated by an AI system | They are not evidence of external review |

The following were run in **reduced** form, as stated in the manuscript:

| Experiment | Reduced to | Main grid |
|---|---|---|
| Architecture grid | 5 seeds | 10 seeds |
| DP sweep | 5 seeds | 10 seeds |
| Training-size and ensemble-size grids | 5 seeds; RF only; six rules | — |

Record-level score arrays were saved for seed 0 only (`results/scores`). Record-level mechanism results for LiRA (manuscript Table 7, right-hand columns) are therefore based on seed 0, while owner-exclusion rates use all 30 games.
