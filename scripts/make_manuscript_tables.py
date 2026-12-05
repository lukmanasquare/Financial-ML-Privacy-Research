"""Derive the compact tables embedded in the manuscript from the full analysis tables."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T, M = ROOT / 'tables', ROOT / 'manuscript'
f3 = lambda v: f'{v:.3f}'
f4 = lambda v: f'{v:.4f}'
DEF = ['Mean', 'MCE', 'HCE', 'CDE', 'KLD', 'TME', 'Rounded', 'Label', 'Oracle', 'OracleR2']


def fmt(df, cols, f):
    df = df.copy()
    for c in cols:
        df[c] = df[c].map(f)
    return df


a = pd.read_csv(T / 'T3_attack_auc_by_arch.csv')
for c in a.columns[2:]:
    a[c] = a[c].astype(float)
sel = a[a.arch.isin(['RF', 'HGB', 'LR', 'RF-L25', 'ET', 'MLP'])]
sel = sel[(sel.arch.isin(['RF'])) | (sel.defense.isin(['Mean', 'MCE', 'KLD', 'TME']))]
cols = ['Confidence', 'Loss', 'Shadow-LR', 'Shadow-GBM', 'LiRA-offline', 'LiRA-online', 'max_over_attacks']
out = fmt(sel[['arch', 'defense'] + cols], cols, f3).rename(columns={'max_over_attacks': 'Max', 'arch': 'Arch', 'defense': 'Rule'})
order = {k: i for i, k in enumerate(['RF', 'ET', 'HGB', 'MLP', 'RF-L25', 'LR'])}
out = out.assign(o=out.Arch.map(order), d=out.Rule.map({k: i for i, k in enumerate(DEF)})).sort_values(['o', 'd']).drop(columns=['o', 'd'])
out.to_csv(M / 'T_main_auc.csv', index=False)

t = pd.read_csv(T / 'T4a_tpr1pct_by_arch.csv')
t0 = pd.read_csv(T / 'T4b_tpr01pct_by_arch.csv')
t = t[t.arch.isin(['RF', 'HGB', 'ET'])]
t0 = t0.set_index(['arch', 'defense'])
rows = []
for _, r in t.iterrows():
    rows.append(dict(Arch=r.arch, Rule=r.defense, **{f'{k} @1%': f4(r[k]) for k in ['Loss', 'Shadow-GBM', 'LiRA-offline', 'LiRA-online']},
                     **{'LiRA-online @0.1%': f4(t0.loc[(r.arch, r.defense), 'LiRA-online'])}))
tt = pd.DataFrame(rows)
tt = tt[(tt.Arch == 'RF') | tt.Rule.isin(['Mean', 'MCE', 'KLD', 'TME'])]
tt.to_csv(M / 'T_main_tpr.csv', index=False)

u = pd.read_csv(T / 'T5_utility.csv')
o = pd.read_csv(T / 'T10_overhead.csv')
u = u.merge(o, on=['arch', 'defense'])
u = u[u.arch.isin(['RF', 'LR', 'RF-L25', 'HGB'])]
u = u[(u.arch == 'RF') | u.defense.isin(['Mean', 'MCE', 'KLD', 'TME'])]
uu = pd.DataFrame(dict(Arch=u.arch, Rule=u.defense, Bank=u.Bank.map(f4), Card=u.Card.map(f4), LendingClub=u.LendingClub.map(f4),
                       Accuracy=u.accuracy_mean.map(f4), Brier=u.brier_mean.map(f4),
                       **{'Rule ms/1k queries': u.defense_ms_per_1k.map(lambda v: f'{v:.2f}')}))
uu.to_csv(M / 'T_utility.csv', index=False)

s = pd.read_csv(T / 'T6_paired_tests_full.csv')
s = s[(s.arch == 'RF') & s.defense.isin(['MCE', 'CDE', 'KLD', 'TME', 'Rounded']) &
      s.attack.isin(['Confidence', 'Shadow-GBM', 'LiRA-offline', 'LiRA-online', '(utility)'])]
p = lambda v: '<0.0001' if v < 1e-4 else f'{v:.4f}'
ss = pd.DataFrame(dict(Rule=s.defense, Attack=s.attack, Metric=s.metric.replace({'attack_auc': 'AUC', 'tpr_at_1pct': 'TPR@1%', 'predictive_auc': 'pred. AUC'}),
                       **{'Mean diff': s.mean_diff.map(lambda v: f'{v:+.4f}'),
                          '95% CI': [f'[{a:+.4f}, {b:+.4f}]' for a, b in zip(s.ci_lo, s.ci_hi)],
                          '+/-': [f'{a}/{b}' for a, b in zip(s.n_pos, s.n_neg)],
                          'Wilcoxon p': s.p_wilcoxon.map(p), 'BH q': s.q_bh.map(p), 'Holm p': s.p_holm.map(p),
                          'DeLong p<.05': s.delong_sig_runs.map(lambda v: '' if pd.isna(v) else f'{int(v)}/30')}))
ss.to_csv(M / 'T_stats.csv', index=False)

d = pd.read_csv(T / 'T8_dp_sweep.csv')
dd = pd.DataFrame(dict(Learner=d.family, epsilon=d.epsilon.map(lambda v: f'{v:g}'), **{'Shadow-GBM AUC': d['Shadow-GBM'].map(f3),
                       'LiRA-off AUC': d['LiRA-offline'].map(f3), 'LiRA-on AUC': d['LiRA-online'].map(f3),
                       'LiRA-off TPR@1%': d.tpr1_lira_offline.map(f4), 'Bank AUC': d.AUC_Bank.map(f3),
                       'Card AUC': d.AUC_Card.map(f3), 'LC AUC': d.AUC_LendingClub.map(f3)}))
dd.to_csv(M / 'T_dp.csv', index=False)

r = pd.read_csv(T / 'T9_robustness.csv')
r = r[r.defense.isin(['Mean', 'MCE', 'KLD', 'TME'])]
rr = r.pivot_table(index=['factor', 'value'], columns='defense', values='lira_online_tpr1').reset_index()
ra = r.pivot_table(index=['factor', 'value'], columns='defense', values='lira_online_auc').reset_index()
out = pd.DataFrame(dict(Factor=rr.factor, Value=rr.value.astype(int),
                        **{f'{k} AUC': ra[k].map(f3) for k in ['Mean', 'MCE', 'KLD', 'TME']},
                        **{f'{k} TPR@1%': rr[k].map(f4) for k in ['Mean', 'MCE', 'KLD', 'TME']}))
out.to_csv(M / 'T_robust.csv', index=False)

mo = pd.read_csv(T / 'T11_owner_hit_rates.csv')
mh = pd.read_csv(T / 'T12_lira_hits_by_typicality.csv')
mh = mh[mh.attack == 'LiRA-online'].set_index('rule')
rows = [dict(Rule='Mean', **{'Owner excl. (typical)': '-', 'Owner excl. (atypical)': '-'},
             **{'TPR@1% typical': f4(mh.loc['Mean', 'tpr_typical']), 'TPR@1% atypical': f4(mh.loc['Mean', 'tpr_atypical']),
                'Atypical share of hits': f3(mh.loc['Mean', 'atypical_share_of_hits'])})]
for _, x in mo.set_index('rule').reindex(['MCE', 'HCE', 'CDE', 'KLD', 'TME']).reset_index().iterrows():
    rows.append({'Rule': x.rule, 'Owner excl. (typical)': f3(x.typical), 'Owner excl. (atypical)': f3(x.atypical),
                 'TPR@1% typical': f4(mh.loc[x.rule, 'tpr_typical']), 'TPR@1% atypical': f4(mh.loc[x.rule, 'tpr_atypical']),
                 'Atypical share of hits': f3(mh.loc[x.rule, 'atypical_share_of_hits'])})
pd.DataFrame(rows).to_csv(M / 'T_mech.csv', index=False)

rd = pd.read_csv(T / 'T7_redistribution.csv')
rd = rd[rd.arch.isin(['RF', 'HGB'])]
pd.DataFrame(dict(Arch=rd.arch, Rule=rd.defense, **{'AUC down': rd.auc_down, 'AUC up': rd.auc_up, 'TPR@1% down': rd.tpr1_down,
                                                    'TPR@1% up': rd.tpr1_up, 'Strongest attack': rd.strongest_attack_def,
                                                    'Max AUC': rd.max_auc_def.map(f3), 'Max TPR@1%': rd.max_tpr1_def.map(f4)})).to_csv(M / 'T_redis.csv', index=False)
print('manuscript tables written')
