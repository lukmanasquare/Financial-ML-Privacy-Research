"""Merge shards, compute summary tables, paired statistics with multiplicity correction,
and publication figures. Writes results/*.csv (merged), tables/*.csv|.md, figures/*.png|.pdf.

Unit of analysis for inference: one game (dataset x seed). Paired differences versus
'Mean' are computed within game, then summarised across the 30 main-grid games per
architecture (3 datasets x 10 seeds) with t-intervals, percentile-bootstrap intervals,
Wilcoxon signed-rank tests, and Benjamini-Hochberg (FDR) and Holm (FWER) adjustment
over the full family of defense x attack x metric comparisons within an architecture.
Games share records across seeds (re-randomised splits of one dataset), so seed-level
tests treat seeds as exchangeable replications; they are not independent samples from a
population of datasets (Section 3.7).
"""
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from fmlpriv.stats import bh, holm, paired_summary  # noqa: E402

R, T, F = ROOT / 'results', ROOT / 'tables', ROOT / 'figures'
T.mkdir(exist_ok=True)
F.mkdir(exist_ok=True)

# validated default categorical palette (dataviz skill reference instance), fixed order
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': .6, 'legend.frameon': False,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight'})

ATT = ['Confidence', 'Loss', 'Gap', 'Shadow-LR', 'Shadow-GBM', 'LiRA-naive', 'LiRA-offline', 'LiRA-online']
DEF = ['Mean', 'MCE', 'HCE', 'CDE', 'KLD', 'TME', 'Rounded', 'Label', 'Oracle', 'OracleR2']


def merge(grid):
    out = {}
    for kind in ['attacks', 'diagnostics']:
        fs = sorted(glob.glob(str(R / f'{grid}.part*_{kind}.csv'))) or sorted(glob.glob(str(R / f'{grid}_{kind}.csv')))
        if not fs:
            continue
        d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        d = d.drop_duplicates(subset=[c for c in ['dataset', 'seed', 'arch', 'E', 'm', 'defense', 'attack'] if c in d])
        d.to_csv(R / f'{grid}_{kind}_merged.csv', index=False)
        out[kind] = d
    return out


def md(df, path, floatfmt=4):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: '' if pd.isna(v) else f'{v:.{floatfmt}f}')
    lines = ['| ' + ' | '.join(map(str, df.columns)) + ' |', '|' + '---|' * len(df.columns)]
    lines += ['| ' + ' | '.join(map(str, r)) + ' |' for r in df.values]
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    df.to_csv(str(path).replace('.md', '.csv'), index=False)


def main():
    G = {g: merge(g) for g in ['main', 'arch', 'dp', 'size', 'ensemble']}
    main_a = G['main']['attacks']
    allarch = pd.concat([main_a, G['arch']['attacks']], ignore_index=True) if 'attacks' in G['arch'] else main_a
    allarch.to_csv(R / 'all_attacks_combined.csv', index=False)

    # ---------- Table 2: v1 reproduction
    v1o = pd.read_csv(ROOT / 'legacy_v1' / 'results_v1_original.csv')
    v1r = pd.read_csv(ROOT / 'legacy_v1' / 'results_v1_reproduced.csv')
    k = ['dataset', 'seed', 'model', 'defense', 'attack']
    mm = v1o.merge(v1r, on=k, suffixes=('_orig', '_rep'))
    rep = pd.DataFrame([dict(metric=c, rows=len(mm), max_abs_diff=(mm[c + '_orig'] - mm[c + '_rep']).abs().max(),
                             share_identical=((mm[c + '_orig'] - mm[c + '_rep']).abs() < 1e-9).mean())
                        for c in ['attack_auc', 'advantage', 'tpr01', 'predictive_auc', 'accuracy']])
    md(rep, T / 'T2_v1_reproduction.md', 6)

    # ---------- Table 3: mean attack AUC per arch x defense x attack (main + arch grids)
    t3 = allarch.pivot_table(index=['arch', 'defense'], columns='attack', values='attack_auc', aggfunc='mean')[ATT]
    t3['max_over_attacks'] = allarch.groupby(['arch', 'defense', 'dataset', 'seed']).attack_auc.max().groupby(['arch', 'defense']).mean()
    t3 = t3.reset_index()
    t3['defense'] = pd.Categorical(t3.defense, DEF)
    t3 = t3.sort_values(['arch', 'defense'])
    md(t3, T / 'T3_attack_auc_by_arch.md')

    for metric, name in [('tpr_at_1pct', 'T4a_tpr1pct_by_arch'), ('tpr_at_01pct', 'T4b_tpr01pct_by_arch'),
                         ('advantage', 'T4c_advantage_by_arch')]:
        t = allarch.pivot_table(index=['arch', 'defense'], columns='attack', values=metric, aggfunc='mean')[ATT].reset_index()
        t['defense'] = pd.Categorical(t.defense, DEF)
        md(t.sort_values(['arch', 'defense']), T / f'{name}.md')

    # ---------- Table 5: utility (one row per game)
    u = allarch[allarch.attack == 'Loss']
    t5 = u.pivot_table(index=['arch', 'defense'], columns='dataset', values='predictive_auc', aggfunc='mean')
    t5['accuracy_mean'] = u.groupby(['arch', 'defense']).accuracy.mean()
    t5['brier_mean'] = u.groupby(['arch', 'defense']).brier.mean()
    t5 = t5.reset_index()
    t5['defense'] = pd.Categorical(t5.defense, DEF)
    md(t5.sort_values(['arch', 'defense']), T / 'T5_utility.md')

    # ---------- Table 6: paired statistics vs Mean (main grid, per arch)
    stats_rows = []
    for arch, d in main_a.groupby('arch'):
        base = d[d.defense == 'Mean'].set_index(['dataset', 'seed', 'attack'])
        for (de, at), g in d[d.defense != 'Mean'].groupby(['defense', 'attack']):
            g = g.set_index(['dataset', 'seed', 'attack'])
            for metric in ['attack_auc', 'tpr_at_1pct']:
                diff = (g[metric] - base.loc[g.index, metric]).values
                s = paired_summary(diff)
                stats_rows.append(dict(arch=arch, defense=de, attack=at, metric=metric, **s,
                                       delong_sig_runs=int((g.delong_p < .05).sum()) if metric == 'attack_auc' else np.nan))
            ug = g.xs('Loss', level='attack') if 'Loss' in g.index.get_level_values(2) else None
        # utility differences
        bu = d[(d.defense == 'Mean') & (d.attack == 'Loss')].set_index(['dataset', 'seed'])
        for de, g in d[(d.defense != 'Mean') & (d.attack == 'Loss')].groupby('defense'):
            g = g.set_index(['dataset', 'seed'])
            s = paired_summary((g.predictive_auc - bu.loc[g.index, 'predictive_auc']).values)
            stats_rows.append(dict(arch=arch, defense=de, attack='(utility)', metric='predictive_auc', **s))
    st = pd.DataFrame(stats_rows)
    st['q_bh'] = np.nan
    st['p_holm'] = np.nan
    for arch, idx in st.groupby('arch').groups.items():
        st.loc[idx, 'q_bh'] = bh(st.loc[idx, 'p_wilcoxon'].values)
        st.loc[idx, 'p_holm'] = holm(st.loc[idx, 'p_wilcoxon'].values)
    st.to_csv(T / 'T6_paired_tests_full.csv', index=False)
    key = st[(st.attack.isin(['Loss', 'Shadow-GBM', 'LiRA-offline', 'LiRA-online', '(utility)'])) &
             (st.defense.isin(['MCE', 'CDE', 'KLD', 'TME', 'Rounded', 'OracleR2']))]
    md(key[['arch', 'defense', 'attack', 'metric', 'n', 'mean_diff', 'ci_lo', 'ci_hi', 'n_pos', 'n_neg',
            'p_wilcoxon', 'q_bh', 'p_holm', 'delong_sig_runs']], T / 'T6_paired_tests_key.md')

    # ---------- Table 7: redistribution - per defense, attacks that got better/worse (RF)
    red = []
    for arch in sorted(allarch.arch.unique()):
        d = allarch[allarch.arch == arch]
        mean_auc = d.groupby(['defense', 'attack']).attack_auc.mean().unstack()
        mean_tpr = d.groupby(['defense', 'attack']).tpr_at_1pct.mean().unstack()
        for de in [x for x in DEF if x in mean_auc.index and x != 'Mean']:
            da = mean_auc.loc[de] - mean_auc.loc['Mean']
            dt = mean_tpr.loc[de] - mean_tpr.loc['Mean']
            red.append(dict(arch=arch, defense=de, auc_down=int((da < -.005).sum()), auc_up=int((da > .005).sum()),
                            tpr1_down=int((dt < -.002).sum()), tpr1_up=int((dt > .002).sum()),
                            strongest_attack_mean=mean_auc.loc['Mean'].idxmax(), strongest_attack_def=mean_auc.loc[de].idxmax(),
                            max_auc_mean=mean_auc.loc['Mean'].max(), max_auc_def=mean_auc.loc[de].max(),
                            max_tpr1_mean=mean_tpr.loc['Mean'].max(), max_tpr1_def=mean_tpr.loc[de].max()))
    md(pd.DataFrame(red), T / 'T7_redistribution.md')

    # ---------- Table 8: DP sweep
    if 'attacks' in G['dp']:
        dp = G['dp']['attacks']
        dp['family'] = dp.arch.str.rsplit('-', n=1).str[0]
        dp['epsilon'] = dp.arch.str.rsplit('-', n=1).str[1].astype(float)
        t8 = dp[dp.defense == 'Mean'].pivot_table(index=['family', 'epsilon'], columns='attack', values='attack_auc')[
            ['Loss', 'Shadow-GBM', 'LiRA-offline', 'LiRA-online']]
        t8['tpr1_lira_offline'] = dp[(dp.defense == 'Mean') & (dp.attack == 'LiRA-offline')].groupby(['family', 'epsilon']).tpr_at_1pct.mean()
        t8['tpr1_lira_online'] = dp[(dp.defense == 'Mean') & (dp.attack == 'LiRA-online')].groupby(['family', 'epsilon']).tpr_at_1pct.mean()
        for ds in ['Bank', 'Card', 'LendingClub']:
            t8[f'AUC_{ds}'] = dp[(dp.defense == 'Mean') & (dp.attack == 'Loss') & (dp.dataset == ds)].groupby(['family', 'epsilon']).predictive_auc.mean()
        t8['fit_seconds'] = dp[dp.defense == 'Mean'].groupby(['family', 'epsilon']).fit_seconds.mean()
        md(t8.reset_index(), T / 'T8_dp_sweep.md')

    # ---------- Table 9: robustness (size, ensemble size, architectures)
    rob = []
    for grid, col in [('size', 'm'), ('ensemble', 'E')]:
        if 'attacks' not in G[grid]:
            continue
        d = pd.concat([G[grid]['attacks'], main_a[(main_a.arch == 'RF') & (main_a.seed < 5)]], ignore_index=True)
        d = d[d.defense.isin(['Mean', 'MCE', 'CDE', 'KLD', 'TME', 'Oracle'])]
        for (v, de), g in d.groupby([col, 'defense']):
            lo = g[g.attack == 'LiRA-offline']
            on = g[g.attack == 'LiRA-online']
            rob.append(dict(factor=col, value=v, defense=de, lira_offline_auc=lo.attack_auc.mean(),
                            lira_online_auc=on.attack_auc.mean(), lira_online_tpr1=on.tpr_at_1pct.mean(),
                            max_auc=g.groupby(['dataset', 'seed']).attack_auc.max().mean(),
                            predictive_auc=g[g.attack == 'Loss'].predictive_auc.mean(), n_games=g[['dataset', 'seed']].drop_duplicates().shape[0]))
    rob = pd.DataFrame(rob)
    md(rob, T / 'T9_robustness.md')

    # ---------- Table 10: overhead
    t10 = allarch[allarch.attack == 'Loss'].groupby(['arch', 'defense'])[['fit_seconds', 'defense_ms_per_1k', 'shadow_seconds']].mean().reset_index()
    md(t10, T / 'T10_overhead.md')

    # ---------- Table 11: mechanism
    mo = pd.read_csv(R / 'mechanism_owner_hits.csv')
    t11 = mo.pivot_table(index='rule', columns='group', values='owner_hit_rate').reset_index()
    t11['atypical_share'] = mo[mo.group == 'atypical'].share.mean()
    md(t11, T / 'T11_owner_hit_rates.md')
    mh = pd.read_csv(R / 'mechanism_lira_hits.csv')
    md(mh.groupby(['attack', 'rule'])[['tpr', 'tpr_atypical', 'tpr_typical', 'atypical_share_of_hits', 'atypical_share_of_members']].mean().reset_index(),
       T / 'T12_lira_hits_by_typicality.md')

    # ---------- Table 1: datasets
    import json
    man = json.loads((ROOT / 'data' / 'processed' / 'manifest.json').read_text())
    md(pd.DataFrame([dict(dataset=k, rows=v['rows'], features=v['columns'], positive_rate=v['prevalence'])
                     for k, v in man.items() if isinstance(v, dict) and 'rows' in v]), T / 'T1_datasets.md')

    figures(allarch, G, rob, mo, mh)
    print('analysis complete')


def save(fig, name):
    fig.savefig(F / f'{name}.png')
    fig.savefig(F / f'{name}.pdf')
    plt.close(fig)


def figures(allarch, G, rob, mo, mh):
    # Fig 2: heatmap RF attack AUC
    d = allarch[allarch.arch == 'RF'].pivot_table(index='defense', columns='attack', values='attack_auc')[ATT].reindex(DEF)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    im = ax.imshow(d.values, cmap='Blues', vmin=.5, vmax=.75, aspect='auto')
    ax.set_xticks(range(len(ATT)), ATT, rotation=35, ha='right')
    ax.set_yticks(range(len(DEF)), DEF)
    ax.grid(False)
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            v = d.values[i, j]
            ax.text(j, i, f'{v:.3f}', ha='center', va='center', fontsize=7, color='#ffffff' if v > .64 else INK)
    cb = fig.colorbar(im, ax=ax, shrink=.8)
    cb.set_label('Attack ROC-AUC (values above 0.75 shown at max colour)')
    ax.set_title('Random-forest ensembles: mean attack AUC (3 datasets x 10 seeds)', loc='left', fontsize=10)
    save(fig, 'F2_rf_attack_auc_heatmap')

    # Fig 3: log-log ROC LiRA-online, Card seed 0
    from sklearn.metrics import roc_curve
    for ds in ['Card', 'Bank', 'LendingClub']:
        f = R / 'scores' / f'main_{ds}_RF_E5_m1000.npz'
        if not f.exists():
            continue
        z = np.load(f)
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        for i, (de, ls) in enumerate([('Mean', '-'), ('MCE', '--'), ('KLD', '-.'), ('TME', ':'), ('OracleR2', (0, (5, 1)))]):
            fp, tp, _ = roc_curve(z['member'], z[f'{de}__LiRA-online'])
            ax.plot(np.maximum(fp, 1e-4), np.maximum(tp, 1e-4), ls=ls, lw=2, color=C[i], label=de)
        ax.plot([1e-4, 1], [1e-4, 1], color=INK2, lw=1)
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlim(1e-3, 1); ax.set_ylim(1e-3, 1)
        ax.set_xlabel('False-positive rate'); ax.set_ylabel('True-positive rate')
        ax.set_title(f'LiRA-online ROC, RF ensemble, {ds} (seed 0)', loc='left', fontsize=10)
        ax.legend(loc='lower right')
        save(fig, f'F3_roc_lira_{ds}')

    # Fig 4: privacy-utility (pred AUC vs LiRA-offline TPR@1%) per dataset
    dp = G['dp'].get('attacks')
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=False)
    for ax, ds in zip(axes, ['Bank', 'Card', 'LendingClub']):
        def pts(frame, att='LiRA-offline'):
            a = frame[(frame.attack == att) & (frame.dataset == ds)]
            return a.groupby(['arch', 'defense'])[['predictive_auc', 'attack_auc', 'tpr_at_1pct']].mean().reset_index()
        rf = pts(allarch[allarch.arch == 'RF'])
        for i, de in enumerate(['Mean', 'MCE', 'CDE', 'KLD', 'TME', 'Rounded']):
            r = rf[rf.defense == de]
            ax.scatter(r.attack_auc, r.predictive_auc, s=46, color=C[i], marker='osD^v<'[i], zorder=3,
                       edgecolor='white', linewidth=1.5, label=f'RF {de}')
        lr = pts(allarch[(allarch.arch == 'LR') & (allarch.defense == 'Mean')])
        ax.scatter(lr.attack_auc, lr.predictive_auc, s=46, color=C[6], marker='P', edgecolor='white', linewidth=1.5, zorder=3, label='LR Mean')
        if dp is not None:
            for fam, col, mk in [('DP-LR', C[7], 'x'), ('DP-RDT', INK2, '+')]:
                dd = pts(dp[(dp.defense == 'Mean') & dp.arch.str.startswith(fam + '-')])
                dd['eps'] = dd.arch.str.rsplit('-', n=1).str[1].astype(float)
                dd = dd.sort_values('eps')
                ax.plot(dd.attack_auc, dd.predictive_auc, color=col, lw=1.2, marker=mk, ms=7, label=f'{fam} (eps sweep)')
                r = dd.iloc[0]
                ax.annotate(f"eps={r.eps:g}", (r.attack_auc, r.predictive_auc), fontsize=6.5, color=INK2,
                            xytext=(6, 0), textcoords='offset points', va='center')
        ax.set_title(ds, loc='left', fontsize=10)
    fig.supxlabel('LiRA-offline attack AUC (lower = more private); DP curves run from smallest epsilon (labelled) to largest', fontsize=9)
    axes[0].set_ylabel('Predictive AUC on held-out test set')
    axes[-1].legend(fontsize=7, loc='center left', bbox_to_anchor=(1.02, .5))
    fig.suptitle('Privacy-utility positions of output defenses and DP learners', x=.01, ha='left', fontsize=11)
    save(fig, 'F4_privacy_utility')

    # Fig 5: robustness
    if len(rob):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        for ax, fac, lab in [(axes[0], 'm', 'Records per constituent (m)'), (axes[1], 'E', 'Ensemble size (E)')]:
            d = rob[rob.factor == fac]
            for i, de in enumerate(['Mean', 'MCE', 'CDE', 'KLD', 'TME', 'Oracle']):
                r = d[d.defense == de].sort_values('value')
                ax.plot(r.value, r.lira_online_tpr1, marker='osD^v<'[i], ms=7, lw=2, color=C[i], label=de,
                        markeredgecolor='white', markeredgewidth=1.2)
            ax.set_xlabel(lab)
            if fac == 'm':
                ax.set_xscale('log')
                ax.set_xticks([250, 500, 1000, 2000], ['250', '500', '1000', '2000'])
        axes[0].set_ylabel('LiRA-online TPR at 1% FPR')
        axes[1].legend(fontsize=7.5, loc='center left', bbox_to_anchor=(1.02, .5))
        fig.suptitle('Robustness of low-FPR leakage to training size and ensemble size (RF, 5 seeds x 3 datasets)',
                     x=.01, ha='left', fontsize=10)
        save(fig, 'F5_robustness')

    # Fig 6: mechanism
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    t = mo.pivot_table(index='rule', columns='group', values='owner_hit_rate').reindex(['MCE', 'HCE', 'CDE', 'KLD', 'TME'])
    x = np.arange(len(t))
    axes[0].bar(x - .19, t['typical'], .36, color=C[0], label='typical members')
    axes[0].bar(x + .19, t['atypical'], .36, color=C[1], label='atypical members')
    axes[0].axhline(.2, color=INK2, lw=1, ls='--')
    axes[0].text(1.5, .215, 'chance (1/E)', fontsize=7, color=INK2, ha='center')
    axes[0].set_xticks(x, t.index)
    axes[0].set_ylabel('Share of members whose owner is excluded')
    axes[0].legend(fontsize=7.5, loc='upper left')
    axes[0].set_title('(a) Owner exclusion rate', loc='left', fontsize=10)
    h = mh[mh.attack == 'LiRA-online'].groupby('rule')[['tpr_typical', 'tpr_atypical']].mean().reindex(['Mean', 'MCE', 'HCE', 'CDE', 'KLD', 'TME'])
    x = np.arange(len(h))
    axes[1].bar(x - .19, h.tpr_typical, .36, color=C[0], label='typical members')
    axes[1].bar(x + .19, h.tpr_atypical, .36, color=C[1], label='atypical members')
    axes[1].set_xticks(x, h.index)
    axes[1].set_ylabel('LiRA-online TPR at 1% FPR')
    axes[1].set_title('(b) Who is exposed (seed 0, 3 datasets)', loc='left', fontsize=10)
    for ax in axes:
        ax.grid(axis='x', visible=False)
    save(fig, 'F6_mechanism')

    # Fig 7: redistribution dot plot: delta AUC vs Mean by attack (RF)
    d = allarch[allarch.arch == 'RF']
    b = d[d.defense == 'Mean'].set_index(['dataset', 'seed', 'attack']).attack_auc
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    defs = ['MCE', 'CDE', 'KLD', 'TME', 'Rounded', 'OracleR2']
    for i, de in enumerate(defs):
        g = d[d.defense == de].set_index(['dataset', 'seed', 'attack']).attack_auc
        delta = (g - b.loc[g.index]).groupby(level='attack').mean().reindex(ATT)
        ax.scatter(np.arange(len(ATT)) + (i - 2.5) * .11, delta.values, s=42, color=C[i], marker='osD^v<'[i],
                   edgecolor='white', linewidth=1.2, label=de, zorder=3)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(len(ATT)), ATT, rotation=30, ha='right')
    ax.set_ylabel('Change in attack AUC vs. Mean')
    ax.set_title('Defenses move attacks in different directions (RF; positive = more leakage)', loc='left', fontsize=10)
    ax.legend(fontsize=7.5, ncol=3, loc='lower left')
    save(fig, 'F7_redistribution')


if __name__ == '__main__':
    main()
