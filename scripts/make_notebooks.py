"""Generate and execute the four notebooks in notebooks/ (nbformat + nbclient).

Usage:  python scripts/make_notebooks.py          # build + execute
        python scripts/make_notebooks.py --no-exec
"""
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / 'notebooks'

SETUP = """import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, display, Markdown
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT / 'src'))
R, T, F = ROOT / 'results', ROOT / 'tables', ROOT / 'figures'
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
pd.set_option('display.float_format', lambda v: f'{v:.4f}')
warnings.filterwarnings('ignore')"""


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith('md:') else nbf.v4.new_code_cell(c) for c in cells]
    return n


N01 = [
    """md:# 01 - Reproducing the version-1 benchmark

The v1 package (`legacy_v1/run_v1.py`) produced 324 rows: 3 datasets x 3 seeds x 3 models x 4 defenses x 3 attacks. We re-ran it unchanged on the same raw files (`python legacy_v1/run_v1.py <raw folder>`) and compare the result with the original `results.csv`. The re-run itself takes several minutes and is not repeated here; this notebook compares the two saved files.""",
    SETUP,
    """o = pd.read_csv(ROOT/'legacy_v1/results_v1_original.csv'); r = pd.read_csv(ROOT/'legacy_v1/results_v1_reproduced.csv')
key = ['dataset','seed','model','defense','attack']
m = o.merge(r, on=key, suffixes=('_orig','_rep'))
print(len(o), len(r), len(m))
rows = []
for c in ['attack_auc','advantage','tpr01','predictive_auc','accuracy']:
    d = (m[c+'_orig'] - m[c+'_rep']).abs()
    rows.append(dict(metric=c, rows=len(d), max_abs_diff=d.max(), share_identical=(d < 1e-12).mean()))
pd.DataFrame(rows)""",
    """md:Predictive metrics match exactly. Attack AUCs differ by at most 6e-5. The source of these tiny differences was not isolated; plausible causes are library-version differences in the attack models. They do not affect any conclusion.

The v1 table below shows the issue that motivated version 2: HCE is numerically identical to MCE in every RF row (audit finding A7).""",
    """p = o.pivot_table(index=['dataset','model','attack'], columns='defense', values='attack_auc')
p""",
    """rf = o[o.model=='RF'].pivot_table(index=['dataset','seed','attack'], columns='defense', values='attack_auc')
print('RF rows where HCE == MCE:', int((rf['HCE'] - rf['MCE']).abs().lt(1e-12).sum()), 'of', len(rf))""",
]

N02 = [
    """md:# 02 - Main results (RF, LR, HGB; 3 datasets x 10 seeds)

Loads the merged per-game results written by `scripts/run_experiments.py --grid main`. The last section re-runs one game live (Card, seed 0, RF) and checks that it reproduces the stored rows.""",
    SETUP,
    """a = pd.read_csv(R/'main_attacks_merged.csv')
print(a.shape); a.groupby('arch').size()""",
    """md:## Attack ROC-AUC by output rule (RF, mean over 30 games)""",
    """order = ['Mean','MCE','HCE','CDE','KLD','TME','Rounded','Label','Oracle','OracleR2']
atk = ['Confidence','Loss','Gap','Shadow-LR','Shadow-GBM','LiRA-naive','LiRA-offline','LiRA-online']
rf = a[a.arch=='RF']
rf.pivot_table(index='defense', columns='attack', values='attack_auc').reindex(index=order, columns=[c for c in atk if c in rf.attack.unique()])""",
    """md:## TPR at 1% FPR (RF)""",
    """rf.pivot_table(index='defense', columns='attack', values='tpr_at_1pct').reindex(index=order, columns=[c for c in atk if c in rf.attack.unique()])""",
    """md:## Utility: predictive AUC on the held-out test set""",
    """u = a.drop_duplicates(['dataset','seed','arch','defense'])
u.pivot_table(index=['arch','defense'], columns='dataset', values='predictive_auc')""",
    """display(Image(filename=str(F/'F2_rf_attack_auc_heatmap.png'), width=900))
for d in ['Bank','Card','LendingClub']:
    display(Image(filename=str(F/f'F3_roc_lira_{d}.png'), width=700))""",
    """md:## Live reproduction check (one game, about one minute)""",
    """import time
from fmlpriv.data import load_processed
from fmlpriv.experiment import run_game
df, y, cat, num = load_processed(ROOT/'data/processed', 'Card')
t0 = time.perf_counter()
rows, diag = run_game(df, y, cat, num, dataset='Card', seed=0, arch='RF',
                      defenses=['Mean','MCE','HCE','CDE','KLD','TME','Rounded','Label','Oracle','OracleR2'])
print(f'{time.perf_counter()-t0:.1f}s')
live = pd.DataFrame(rows)
stored = a[(a.dataset=='Card') & (a.seed==0) & (a.arch=='RF')]
mm = live.merge(stored, on=['defense','attack'], suffixes=('_live','_stored'))
print('rows compared:', len(mm))
for c in ['attack_auc','tpr_at_1pct','predictive_auc']:
    print(c, 'max |live - stored| =', (mm[c+'_live'] - mm[c+'_stored']).abs().max())""",
]

N03 = [
    """md:# 03 - Robustness and differentially private learners

Architecture grid (ET, RF-L25, MLP; 5 seeds), training size m, ensemble size E, and the DP-LR / DP-RDT epsilon sweep.""",
    SETUP,
    """allr = pd.read_csv(R/'all_attacks_combined.csv')
arch = allr[allr.arch.isin(['RF','HGB','LR','ET','RF-L25','MLP']) & (allr.E==5) & (allr.m==1000)]
arch[arch.attack.isin(['LiRA-offline','LiRA-online'])].pivot_table(index=['arch','defense'], columns='attack', values=['attack_auc','tpr_at_1pct'])""",
    """md:## Training size and ensemble size (RF, LiRA-online)""",
    """s = pd.read_csv(R/'size_attacks_merged.csv'); e = pd.read_csv(R/'ensemble_attacks_merged.csv')
main_rf = pd.read_csv(R/'main_attacks_merged.csv').query("arch=='RF' and seed < 5")
rb = pd.concat([s, e, main_rf])
rb = rb[(rb.attack=='LiRA-online') & rb.defense.isin(['Mean','MCE','KLD','TME'])]
display(rb.pivot_table(index='m', columns='defense', values=['attack_auc','tpr_at_1pct']).loc[:, (slice(None), ['Mean','MCE','KLD','TME'])])
rb.query('m==1000').pivot_table(index='E', columns='defense', values=['attack_auc','tpr_at_1pct'])""",
    """display(Image(filename=str(F/'F5_robustness.png'), width=900))""",
    """md:## DP sweep (Mean release)""",
    """dp = pd.read_csv(R/'dp_attacks_merged.csv')
dp['family'] = dp.arch.str.rsplit('-', n=1).str[0]; dp['epsilon'] = dp.arch.str.rsplit('-', n=1).str[1].astype(float)
dpm = dp[dp.defense=='Mean']
x = dpm[dpm.attack.isin(['Shadow-GBM','LiRA-offline','LiRA-online'])].pivot_table(index=['family','epsilon'], columns='attack', values='attack_auc')
x.join(dpm.drop_duplicates(['dataset','seed','arch']).pivot_table(index=['family','epsilon'], columns='dataset', values='predictive_auc'))""",
    """display(Image(filename=str(F/'F4_privacy_utility.png'), width=1000))""",
    """md:The epsilon values are per-constituent guarantees for record-level membership in one disjoint partition (parallel composition). They are not audited empirically beyond the attacks shown; see the appendix, section A5.""",
]

N04 = [
    """md:# 04 - Statistics and the majority-class anchoring mechanism

Recomputes key paired comparisons against Mean (30 RF games), applies Holm and Benjamini-Hochberg corrections within the reported family, and reproduces the mechanism tables. The full 153-test family per architecture is in `tables/T6_paired_tests_full.csv` (written by `scripts/analyze.py`).""",
    SETUP,
    """from fmlpriv.stats import paired_summary, holm, bh
a = pd.read_csv(R/'main_attacks_merged.csv'); rf = a[a.arch=='RF']
out = []
for d in ['MCE','CDE','KLD','TME','Rounded']:
    for atk_ in ['LiRA-online','LiRA-offline','Shadow-GBM','Confidence']:
        for met in ['attack_auc','tpr_at_1pct']:
            p = rf[rf.attack==atk_].pivot_table(index=['dataset','seed'], columns='defense', values=met)
            out.append(dict(defense=d, attack=atk_, metric=met, **paired_summary((p[d]-p['Mean']).values)))
s = pd.DataFrame(out)
s['p_holm_local'] = holm(s.p_wilcoxon); s['q_bh_local'] = bh(s.p_wilcoxon)
s[['defense','attack','metric','mean_diff','ci_lo','ci_hi','boot_lo','boot_hi','n_pos','n_neg','p_wilcoxon','p_holm_local','q_bh_local']]""",
    """md:Note: the "local" corrections above cover only the 40 tests in this cell. The manuscript reports corrections over the full family of 153 tests per architecture (`T6_paired_tests_full.csv`), which is more conservative.""",
    """full = pd.read_csv(T/'T6_paired_tests_full.csv')
full[(full.arch=='RF') & (full.attack=='LiRA-online')][['defense','metric','mean_diff','ci_lo','ci_hi','p_wilcoxon','q_bh','p_holm','delong_sig_runs']]""",
    """md:## Mechanism: owner-exclusion by member typicality

A member is *atypical* when its label differs from the majority vote of the four non-owner constituents. MCE excludes the constituent whose confidence in the majority class is highest, so for atypical members it almost never excludes the owner.""",
    """oh = pd.read_csv(R/'mechanism_owner_hits.csv')
# unweighted mean over the 30 games (as in Table 11); member-weighted means differ by < 0.01
display(oh.pivot_table(index='rule', columns='group', values='owner_hit_rate'))
print('mean atypical share of members per game:', round(oh[(oh.rule=='MCE') & (oh.group=='atypical')].share.mean(), 4))
lh = pd.read_csv(R/'mechanism_lira_hits.csv')
lh[lh.attack=='LiRA-online'].groupby('rule')[['n_hits','atypical_hits']].sum().assign(atypical_share=lambda t: t.atypical_hits/t.n_hits)""",
    """display(Image(filename=str(F/'F6_mechanism.png'), width=900))
display(Image(filename=str(F/'F7_redistribution.png'), width=900))""",
]


def main():
    NB.mkdir(exist_ok=True)
    books = {'01_reproduce_v1.ipynb': N01, '02_main_results.ipynb': N02,
             '03_robustness_dp.ipynb': N03, '04_statistics_mechanism.ipynb': N04}
    for name, cells in books.items():
        n = nb(cells)
        if '--no-exec' not in sys.argv:
            NotebookClient(n, timeout=1200, kernel_name='python3', resources={'metadata': {'path': str(NB)}}).execute()
        nbf.write(n, NB / name)
        print('wrote', name, flush=True)


if __name__ == '__main__':
    main()
