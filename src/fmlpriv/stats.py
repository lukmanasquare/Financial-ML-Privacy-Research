"""Statistical utilities: fast paired DeLong test (DeLong et al. 1988; Sun & Xu 2014),
seed-level paired comparisons, bootstrap intervals and multiplicity corrections."""
from __future__ import annotations

import numpy as np
from scipy import stats


def _midrank(x):
    return stats.rankdata(x, method='average')


def delong_paired(y, s1, s2):
    """Two-sided paired DeLong test for AUC(s1) - AUC(s2) evaluated on the same records."""
    y = np.asarray(y).astype(bool)
    pos, neg = np.where(y)[0], np.where(~y)[0]
    m, n = len(pos), len(neg)
    aucs, v01, v10 = [], [], []
    for s in (s1, s2):
        tx, ty, tz = _midrank(s[pos]), _midrank(s[neg]), _midrank(np.r_[s[pos], s[neg]])
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        v10.append((tz[:m] - tx) / n)
        v01.append(1 - (tz[m:] - ty) / m)
    v10, v01 = np.array(v10), np.array(v01)
    cov = np.cov(v10) / m + np.cov(v01) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = aucs[0] - aucs[1]
    if var <= 0:
        return diff, 1.0
    z = diff / np.sqrt(var)
    return diff, float(2 * stats.norm.sf(abs(z)))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def bh(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 1.0
    for r in range(m - 1, -1, -1):
        i = order[r]
        prev = min(prev, p[i] * m / (r + 1))
        adj[i] = prev
    return adj


def paired_summary(d, n_boot=10000, seed=0):
    """Mean paired difference with t-interval, percentile bootstrap interval,
    paired t-test and Wilcoxon signed-rank p-values."""
    d = np.asarray(d, float)
    n = len(d)
    mean = d.mean()
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    tcrit = stats.t.ppf(.975, n - 1) if n > 1 else np.nan
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, n, (n_boot, n))].mean(1)
    p_t = stats.ttest_1samp(d, 0).pvalue if n > 1 and d.std() > 0 else 1.0
    try:
        p_w = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    except ValueError:
        p_w = 1.0
    return dict(n=n, mean_diff=mean, ci_lo=mean - tcrit * se, ci_hi=mean + tcrit * se,
                boot_lo=np.percentile(boots, 2.5), boot_hi=np.percentile(boots, 97.5),
                p_t=p_t, p_wilcoxon=p_w, n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()))
