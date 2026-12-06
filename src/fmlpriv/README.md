# fmlpriv: the experiment library

All experimental logic lives here. The scripts in `../../scripts/` only call these modules. The full function-by-function guide is in the main README under "Code guide".

| File | Contents |
|---|---|
| `data.py` | Raw-data loaders for Bank, Card and Lending Club. Processed-data reader. `Encoder` (one-hot vocabulary fitted on the public reference block only). |
| `models.py` | `make_model` (RF, RF-L25, ET, HGB, LR, MLP, DP-LR-ε, DP-RDT-ε), `PublicScaler`, `DPLogisticRegression` (objective perturbation), `DPRandomDecisionTrees` (Laplace leaf counts) |
| `defenses.py` | `apply()` for the 10 output rules: Mean, MCE, HCE, CDE, KLD, TME, Rounded, Label, Oracle, OracleR2. Also `ece()` and `majority_conf()`. |
| `attacks.py` | Eight membership-inference attacks (`run_attacks`), LiRA (`lira`), and metrics (`attack_metrics`: AUC, advantage, TPR at 1% and 0.1% FPR) |
| `stats.py` | `paired_summary` (t and bootstrap intervals, t-test, Wilcoxon), `holm`, `bh`, `delong_paired` |
| `experiment.py` | `run_game()`: one complete game, covering partitions, target ensemble, 16 shadow ensembles, every rule × every attack, utility, timing and diagnostics |