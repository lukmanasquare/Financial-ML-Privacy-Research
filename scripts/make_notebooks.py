"""
Computational Notebook Generation and Execution

Generates and executes four Jupyter notebooks supporting the
experimental analysis, statistical evaluation, and reproducibility
of the financial machine learning privacy research.

Research:
    Evaluating Membership Inference Risks and Privacy-Preserving
    Defenses in Machine Learning Models for Financial Operations

Author:
    Lukman Adefowope Adeyemi

Associated Publication:
    https://ijbds.com/index.php/journal/article/view/144

Article DOI:
    https://doi.org/10.63084/algora.v3i1.144

Usage:
    python scripts/make_notebooks.py
    python scripts/make_notebooks.py --no-exec
"""

import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient


# Project directory configuration
ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / 'notebooks'


# Common computational environment
SETUP = """import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, display, Markdown

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()

sys.path.insert(0, str(ROOT / 'src'))

R, T, F = ROOT / 'results', ROOT / 'tables', ROOT / 'figures'

pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 30)
pd.set_option('display.float_format', lambda v: f'{v:.4f}')

warnings.filterwarnings('ignore')"""


def nb(cells):
    """
    Construct a Jupyter notebook from Markdown and Python code cells.
    """

    n = nbf.v4.new_notebook()

    n.metadata['kernelspec'] = {
        'name': 'python3',
        'display_name': 'Python 3',
        'language': 'python'
    }

    n.cells = [
        nbf.v4.new_markdown_cell(c[3:])
        if c.startswith('md:')
        else nbf.v4.new_code_cell(c)
        for c in cells
    ]

    return n


# ============================================================
# NOTEBOOK 01
# Reproduction of the Preliminary Research Benchmark
# ============================================================

N01 = [

    """md:# 01 - Reproduction of the Preliminary Research Benchmark

This notebook evaluates the reproducibility of the preliminary
financial machine learning investigation.

The original experimental implementation
(`legacy_v1/run_v1.py`) produced 324 experimental result rows.
The experiments were repeated using the original implementation
and the same source datasets.

This notebook compares the original and reproduced experimental
outputs to assess consistency across membership inference metrics
and predictive performance.

The complete experimental reproduction can be performed using:

`python legacy_v1/run_v1.py <raw folder>`

The analysis presented here uses the saved experimental results.
""",

    SETUP,

    """o = pd.read_csv(ROOT / 'legacy_v1/results_v1_original.csv')
r = pd.read_csv(ROOT / 'legacy_v1/results_v1_reproduced.csv')

key = ['dataset', 'seed', 'model', 'defense', 'attack']

m = o.merge(r, on=key, suffixes=('_orig', '_rep'))

print(len(o), len(r), len(m))

rows = []

for c in [
    'attack_auc',
    'advantage',
    'tpr01',
    'predictive_auc',
    'accuracy'
]:
    d = (m[c + '_orig'] - m[c + '_rep']).abs()

    rows.append(
        dict(
            metric=c,
            rows=len(d),
            max_abs_diff=d.max(),
            share_identical=(d < 1e-12).mean()
        )
    )

pd.DataFrame(rows)""",

    """md:## Experimental Reproduction Results

Predictive performance metrics match exactly, while membership
inference attack AUC values differ by no more than 6e-5.

These minor numerical differences may be associated with
software dependency versions, although their precise cause
was not established.

The preliminary results also demonstrate numerical equivalence
between HCE and MCE across all evaluated random forest
configurations.

This observation provided motivation for the expanded
methodological investigation and comparative evaluation
presented in the subsequent study.
""",

    """p = o.pivot_table(
    index=['dataset', 'model', 'attack'],
    columns='defense',
    values='attack_auc'
)

p""",

    """rf = o[o.model == 'RF'].pivot_table(
    index=['dataset', 'seed', 'attack'],
    columns='defense',
    values='attack_auc'
)

print(
    'RF rows where HCE == MCE:',
    int((rf['HCE'] - rf['MCE']).abs().lt(1e-12).sum()),
    'of',
    len(rf)
)""",

]


# ============================================================
# NOTEBOOK 02
# Membership Inference and Predictive Utility Analysis
# ============================================================

N02 = [

    """md:# 02 - Membership Inference and Predictive Utility Analysis

This notebook presents the principal experimental findings
across Random Forest, Logistic Regression, and Histogram
Gradient Boosting architectures.

The analysis covers three publicly available financial
datasets and ten random seeds, examining the effectiveness
of privacy-preserving output mechanisms against membership
inference attacks.

The experimental results are obtained from the merged
outputs generated by:

`python scripts/run_experiments.py --grid main`

A selected Random Forest experiment using the Default of
Credit Card Clients dataset and seed 0 is repeated to
evaluate the consistency of the stored experimental results.
""",

    SETUP,

    """a = pd.read_csv(R / 'main_attacks_merged.csv')

print(a.shape)

a.groupby('arch').size()""",

    """md:## Membership Inference ROC-AUC Across Privacy Defenses

Random Forest results averaged across 30 experimental
configurations.
""",

    """order = [
    'Mean',
    'MCE',
    'HCE',
    'CDE',
    'KLD',
    'TME',
    'Rounded',
    'Label',
    'Oracle',
    'OracleR2'
]

atk = [
    'Confidence',
    'Loss',
    'Gap',
    'Shadow-LR',
    'Shadow-GBM',
    'LiRA-naive',
    'LiRA-offline',
    'LiRA-online'
]

rf = a[a.arch == 'RF']

rf.pivot_table(
    index='defense',
    columns='attack',
    values='attack_auc'
).reindex(
    index=order,
    columns=[c for c in atk if c in rf.attack.unique()]
)""",

    """md:## Membership Inference Exposure at Low False-Positive Rates

True-positive rate at a 1% false-positive rate for the
evaluated Random Forest configurations.
""",

    """rf.pivot_table(
    index='defense',
    columns='attack',
    values='tpr_at_1pct'
).reindex(
    index=order,
    columns=[c for c in atk if c in rf.attack.unique()]
)""",

    """md:## Predictive Utility on Independent Test Data

Predictive ROC-AUC across model architectures, financial
datasets, and privacy-preserving output mechanisms.
""",

    """u = a.drop_duplicates(
    ['dataset', 'seed', 'arch', 'defense']
)

u.pivot_table(
    index=['arch', 'defense'],
    columns='dataset',
    values='predictive_auc'
)""",

    """display(
    Image(
        filename=str(F / 'F2_rf_attack_auc_heatmap.png'),
        width=900
    )
)

for d in ['Bank', 'Card', 'LendingClub']:
    display(
        Image(
            filename=str(F / f'F3_roc_lira_{d}.png'),
            width=700
        )
    )""",

    """md:## Experimental Reproducibility Verification

A selected experimental configuration is repeated and
compared with the previously recorded results to assess
numerical consistency.

The reproduction uses the Default of Credit Card Clients
dataset, Random Forest architecture, and random seed 0.
""",

    """import time

from fmlpriv.data import load_processed
from fmlpriv.experiment import run_game

df, y, cat, num = load_processed(
    ROOT / 'data/processed',
    'Card'
)

t0 = time.perf_counter()

rows, diag = run_game(
    df,
    y,
    cat,
    num,
    dataset='Card',
    seed=0,
    arch='RF',
    defenses=[
        'Mean',
        'MCE',
        'HCE',
        'CDE',
        'KLD',
        'TME',
        'Rounded',
        'Label',
        'Oracle',
        'OracleR2'
    ]
)

print(f'{time.perf_counter() - t0:.1f}s')

live = pd.DataFrame(rows)

stored = a[
    (a.dataset == 'Card')
    & (a.seed == 0)
    & (a.arch == 'RF')
]

mm = live.merge(
    stored,
    on=['defense', 'attack'],
    suffixes=('_live', '_stored')
)

print('Rows compared:', len(mm))

for c in [
    'attack_auc',
    'tpr_at_1pct',
    'predictive_auc'
]:
    print(
        c,
        'maximum absolute difference:',
        (mm[c + '_live'] - mm[c + '_stored']).abs().max()
    )""",

]


# ============================================================
# NOTEBOOK 03
# Robustness Analysis and Differential Privacy
# ============================================================

N03 = [

    """md:# 03 - Robustness Analysis and Differential Privacy

This notebook examines the robustness of the evaluated
privacy-preserving mechanisms across different machine
learning architectures and experimental configurations.

The analysis investigates the influence of:

- Machine learning architecture.
- Constituent training partition size.
- Ensemble size.
- Differential privacy parameter epsilon.
- Predictive utility and membership inference exposure.

The differential privacy evaluation includes Differentially
Private Logistic Regression (DP-LR) and Differentially
Private Random Decision Trees (DP-RDT).
""",

    SETUP,

    """allr = pd.read_csv(R / 'all_attacks_combined.csv')

arch = allr[
    allr.arch.isin([
        'RF',
        'HGB',
        'LR',
        'ET',
        'RF-L25',
        'MLP'
    ])
    & (allr.E == 5)
    & (allr.m == 1000)
]

arch[
    arch.attack.isin([
        'LiRA-offline',
        'LiRA-online'
    ])
].pivot_table(
    index=['arch', 'defense'],
    columns='attack',
    values=['attack_auc', 'tpr_at_1pct']
)""",

    """md:## Sensitivity Analysis of Training and Ensemble Sizes

Evaluation of membership inference exposure across
different constituent training sizes and ensemble
configurations using Random Forest and LiRA Online.
""",

    """s = pd.read_csv(R / 'size_attacks_merged.csv')

e = pd.read_csv(R / 'ensemble_attacks_merged.csv')

main_rf = pd.read_csv(
    R / 'main_attacks_merged.csv'
).query("arch == 'RF' and seed < 5")

rb = pd.concat([s, e, main_rf])

rb = rb[
    (rb.attack == 'LiRA-online')
    & rb.defense.isin([
        'Mean',
        'MCE',
        'KLD',
        'TME'
    ])
]

display(
    rb.pivot_table(
        index='m',
        columns='defense',
        values=['attack_auc', 'tpr_at_1pct']
    ).loc[
        :,
        (
            slice(None),
            ['Mean', 'MCE', 'KLD', 'TME']
        )
    ]
)

rb.query('m == 1000').pivot_table(
    index='E',
    columns='defense',
    values=['attack_auc', 'tpr_at_1pct']
)""",

    """display(
    Image(
        filename=str(F / 'F5_robustness.png'),
        width=900
    )
)""",

    """md:## Differential Privacy and Predictive Utility

Comparative evaluation of privacy exposure and predictive
performance across different privacy budgets under
standard ensemble probability averaging.
""",

    """dp = pd.read_csv(R / 'dp_attacks_merged.csv')

dp['family'] = dp.arch.str.rsplit('-', n=1).str[0]

dp['epsilon'] = (
    dp.arch.str.rsplit('-', n=1).str[1].astype(float)
)

dpm = dp[dp.defense == 'Mean']

x = dpm[
    dpm.attack.isin([
        'Shadow-GBM',
        'LiRA-offline',
        'LiRA-online'
    ])
].pivot_table(
    index=['family', 'epsilon'],
    columns='attack',
    values='attack_auc'
)

x.join(
    dpm.drop_duplicates(
        ['dataset', 'seed', 'arch']
    ).pivot_table(
        index=['family', 'epsilon'],
        columns='dataset',
        values='predictive_auc'
    )
)""",

    """display(
    Image(
        filename=str(F / 'F4_privacy_utility.png'),
        width=1000
    )
)""",

    """md:## Interpretation of Differential Privacy Results

The reported epsilon values represent per-constituent
privacy parameters under the disjoint training partition
design.

Under the assumptions of parallel composition, and provided
that each constituent satisfies its stated differential
privacy guarantee, the corresponding record-level privacy
guarantee applies to an individual record within one
training partition.

The empirical evaluation examines membership inference
exposure under the selected attack configurations.

The differential privacy implementations have not undergone
independent verification. Additional implementation-level
validation would strengthen the assessment of their
formal privacy guarantees.

Further methodological details are provided in the
technical appendix, Section A5.
""",

]


# ============================================================
# NOTEBOOK 04
# Statistical Analysis and Majority-Class Anchoring
# ============================================================

N04 = [

    """md:# 04 - Statistical Analysis and Majority-Class Anchoring

This notebook presents the statistical evaluation of
membership inference exposure and the mechanisms underlying
the performance of ensemble exclusion defenses.

Paired experimental comparisons are conducted against
standard ensemble averaging across 30 Random Forest
experimental configurations.

The statistical evaluation includes:

- Paired differences in membership inference metrics.
- Confidence intervals.
- Bootstrap confidence intervals.
- Wilcoxon signed-rank tests.
- Holm multiple-testing corrections.
- Benjamini-Hochberg false-discovery-rate adjustments.

The analysis also examines the relationship between
record typicality, constituent exclusion behavior, and
membership inference exposure.

The complete family of 153 statistical comparisons per
architecture is available in:

`tables/T6_paired_tests_full.csv`

The statistical tables are generated by:

`python scripts/analyze.py`
""",

    SETUP,

    """from fmlpriv.stats import paired_summary, holm, bh

a = pd.read_csv(R / 'main_attacks_merged.csv')

rf = a[a.arch == 'RF']

out = []

for d in [
    'MCE',
    'CDE',
    'KLD',
    'TME',
    'Rounded'
]:
    for atk_ in [
        'LiRA-online',
        'LiRA-offline',
        'Shadow-GBM',
        'Confidence'
    ]:
        for met in [
            'attack_auc',
            'tpr_at_1pct'
        ]:
            p = rf[
                rf.attack == atk_
            ].pivot_table(
                index=['dataset', 'seed'],
                columns='defense',
                values=met
            )

            out.append(
                dict(
                    defense=d,
                    attack=atk_,
                    metric=met,
                    **paired_summary(
                        (p[d] - p['Mean']).values
                    )
                )
            )

s = pd.DataFrame(out)

s['p_holm_local'] = holm(s.p_wilcoxon)

s['q_bh_local'] = bh(s.p_wilcoxon)

s[[
    'defense',
    'attack',
    'metric',
    'mean_diff',
    'ci_lo',
    'ci_hi',
    'boot_lo',
    'boot_hi',
    'n_pos',
    'n_neg',
    'p_wilcoxon',
    'p_holm_local',
    'q_bh_local'
]]""",

    """md:## Multiple-Testing Considerations

The statistical adjustments presented in this section
apply to the 40 comparisons evaluated within the
corresponding computational cell.

The published manuscript reports multiple-testing
adjustments across the complete family of 153 comparisons
per architecture.

The complete comparison family provides the basis for
interpreting the reported statistical significance of
the experimental findings.
""",

    """full = pd.read_csv(T / 'T6_paired_tests_full.csv')

full[
    (full.arch == 'RF')
    & (full.attack == 'LiRA-online')
][[
    'defense',
    'metric',
    'mean_diff',
    'ci_lo',
    'ci_hi',
    'p_wilcoxon',
    'q_bh',
    'p_holm',
    'delong_sig_runs'
]]""",

    """md:## Majority-Class Anchoring and Constituent Exclusion

A training record is classified as atypical when its
observed label differs from the majority prediction of
the four constituent models that were not trained on
that record.

Model Confidence-Based Exclusion (MCE) removes the
constituent with the highest confidence in the ensemble's
majority class.

For atypical training records, this mechanism may result
in the exclusion of a constituent other than the model
that was trained on the record.

The following analysis examines this relationship through
constituent exclusion rates, record typicality, and
membership inference attack outcomes.
""",

    """oh = pd.read_csv(R / 'mechanism_owner_hits.csv')

# Unweighted mean across the 30 experimental configurations,
# corresponding to the aggregation reported in Table 11.
# Member-weighted means differ by less than 0.01.

display(
    oh.pivot_table(
        index='rule',
        columns='group',
        values='owner_hit_rate'
    )
)

print(
    'Mean proportion of atypical members per configuration:',
    round(
        oh[
            (oh.rule == 'MCE')
            & (oh.group == 'atypical')
        ].share.mean(),
        4
    )
)

lh = pd.read_csv(R / 'mechanism_lira_hits.csv')

lh[
    lh.attack == 'LiRA-online'
].groupby('rule')[
    ['n_hits', 'atypical_hits']
].sum().assign(
    atypical_share=lambda t: t.atypical_hits / t.n_hits
)""",

    """display(
    Image(
        filename=str(F / 'F6_mechanism.png'),
        width=900
    )
)

display(
    Image(
        filename=str(F / 'F7_redistribution.png'),
        width=900
    )
)""",

]


# ============================================================
# NOTEBOOK GENERATION AND EXECUTION
# ============================================================

def main():
    """
    Generate the computational notebooks and execute their
    analytical cells unless execution is explicitly disabled.

    The resulting notebooks are saved in the notebooks/
    directory of the research repository.
    """

    NB.mkdir(exist_ok=True)

    books = {
        '01_reproduce_v1.ipynb': N01,
        '02_main_results.ipynb': N02,
        '03_robustness_dp.ipynb': N03,
        '04_statistics_mechanism.ipynb': N04
    }

    for name, cells in books.items():

        n = nb(cells)

        if '--no-exec' not in sys.argv:

            NotebookClient(
                n,
                timeout=1200,
                kernel_name='python3',
                resources={
                    'metadata': {
                        'path': str(NB)
                    }
                }
            ).execute()

        nbf.write(n, NB / name)

        print(
            'Notebook saved:',
            name,
            flush=True
        )


if __name__ == '__main__':
    main()
