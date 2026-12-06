"""One membership-inference 'game' = (dataset, seed, architecture, ensemble size E,
constituent size m, number of shadow ensembles K).

Partition of a random permutation of the dataset (all disjoint):
  pool   2N records (N = E*m); target members = random half, split into E partitions
  ref    2,000  public reference: one-hot vocabulary and DP scaling bounds
  caldef 2,000  defender calibration set (HCE expected calibration error)
  calatt 2,000  attacker calibration set (HCE simulation on shadows)
  test   up to 5,000  utility evaluation (never used by attacks)
Shadow ensembles: K independent random halves of the pool, each split into E partitions,
so each candidate is IN for ~K/2 shadows (Carlini et al. 2022 online setting).
"""
from __future__ import annotations

import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from scipy.stats import spearmanr

from . import defenses as D
from .attacks import ATTACKS, attack_metrics, run_attacks, true_label_prob
from .data import Encoder
from .models import PublicScaler, make_model
from .stats import delong_paired

warnings.filterwarnings('ignore', category=ConvergenceWarning)
warnings.filterwarnings('ignore', category=UserWarning)

DS_INDEX = {'Bank': 0, 'Card': 1, 'LendingClub': 2}


def _fit_ensemble(arch, X, y, parts, pred_sets, seed, scaler):
    preds = {k: [] for k in pred_sets}
    t0 = time.perf_counter()
    for j, idx in enumerate(parts):
        model = make_model(arch, seed * 100 + j, scaler)
        model.fit(X[idx], y[idx])
        for k, rows in pred_sets.items():
            pp = model.predict_proba(X[rows])
            preds[k].append(pp[:, 1] if pp.shape[1] == 2 else np.full(len(rows), float(y[idx].mean())))
    return {k: np.column_stack(v) for k, v in preds.items()}, time.perf_counter() - t0


def run_game(df, y, cat, num, dataset, seed, arch='RF', E=5, m=1000, K=16,
             defenses=None, save_scores=None):
    defenses = defenses or D.ALL_DEFENSES
    rng = np.random.default_rng(10_000 * DS_INDEX[dataset] + seed)
    N = E * m
    perm = rng.permutation(len(y))
    pool = perm[:2 * N]
    rest = perm[2 * N:]
    ref, caldef, calatt = rest[:2000], rest[2000:4000], rest[4000:6000]
    test = rest[6000:6000 + 5000]
    if len(test) < 1000:
        raise ValueError('dataset too small for this configuration')
    enc = Encoder(cat, num).fit(df.iloc[ref])
    X = enc.transform(df)
    scaler = PublicScaler(X[ref])
    yp = y[pool]
    n = len(pool)

    # ---- target ensemble
    order = rng.permutation(n)
    mem_local = order[:N]
    member = np.zeros(n, bool)
    member[mem_local] = True
    owner = np.full(n, -1)
    parts = []
    for j, ch in enumerate(np.array_split(mem_local, E)):
        owner[ch] = j
        parts.append(pool[ch])
    tp, fit_sec = _fit_ensemble(arch, X, y, parts, {'pool': pool, 'cal': caldef, 'test': test}, seed, scaler)
    ece_t = np.array([D.ece(tp['cal'][:, j], y[caldef]) for j in range(E)])

    # ---- shadow ensembles (attacker)
    t0 = time.perf_counter()
    sh = []
    for k in range(K):
        o = rng.permutation(n)[:N]
        inn = np.zeros(n, bool)
        inn[o] = True
        own = np.full(n, -1)
        sp = []
        for j, ch in enumerate(np.array_split(o, E)):
            own[ch] = j
            sp.append(pool[ch])
        pr, _ = _fit_ensemble(arch, X, y, sp, {'pool': pool, 'cal': calatt}, 1000 + seed * 50 + k, scaler)
        e = np.array([D.ece(pr['cal'][:, j], y[calatt]) for j in range(E)])
        sh.append((pr['pool'], inn, own, e))
    shadow_sec = time.perf_counter() - t0
    shadow_in = np.array([s[1] for s in sh])
    shadow_mean = np.array([s[0].mean(1) for s in sh])

    base = dict(dataset=dataset, seed=seed, arch=arch, E=E, m=m, K=K, n_members=int(member.sum()),
                n_nonmembers=int((~member).sum()), n_test=len(test))
    rows, diag = [], []
    scores_by_def = {}
    for dname in defenses:
        a_t, excl = D.apply(tp['pool'], dname, ece_t, owner)
        t1 = time.perf_counter()
        for _ in range(5):
            D.apply(tp['pool'], dname, ece_t, owner)
        def_ms = (time.perf_counter() - t1) / 5 / n * 1000 * 1000  # ms per 1,000 queries
        a_test, _ = D.apply(tp['test'], dname, ece_t, np.full(len(test), -1))
        sr = np.array([D.apply(s[0], dname, s[3], s[2])[0] for s in sh])
        t2 = time.perf_counter()
        sc = run_attacks(a_t, yp, sr, shadow_in, shadow_mean, seed=seed)
        atk_sec = time.perf_counter() - t2
        scores_by_def[dname] = sc
        util = dict(predictive_auc=roc_auc_score(y[test], a_test) if len(np.unique(a_test)) > 1 else .5,
                    accuracy=accuracy_score(y[test], a_test >= .5),
                    brier=brier_score_loss(y[test], np.clip(a_test, 0, 1)),
                    test_prevalence=float(y[test].mean()))
        for aname, s in sc.items():
            r = dict(base, defense=dname, attack=aname, **attack_metrics(member, s), **util,
                     fit_seconds=fit_sec, shadow_seconds=shadow_sec, attack_seconds=atk_sec,
                     defense_ms_per_1k=def_ms)
            if dname != 'Mean':
                r['delong_diff'], r['delong_p'] = delong_paired(member, s, scores_by_def['Mean'][aname])
            rows.append(r)
        # mechanism diagnostics
        tl_def = true_label_prob(a_t, yp)
        tl_mean = true_label_prob(tp['pool'].mean(1), yp)
        lir, lir0 = sc['LiRA-online'], scores_by_def['Mean']['LiRA-online']
        top = max(int(0.01 * n), 10)
        A, B = set(np.argsort(-lir)[:top]), set(np.argsort(-lir0)[:top])
        diag.append(dict(base, defense=dname,
                         owner_hit_rate=float(np.mean(excl[member] == owner[member])) if (excl >= 0).any() else np.nan,
                         chance_rate=1 / E,
                         shift_members=float(np.mean(tl_def[member] - tl_mean[member])),
                         shift_nonmembers=float(np.mean(tl_def[~member] - tl_mean[~member])),
                         tl_members=float(tl_def[member].mean()), tl_nonmembers=float(tl_def[~member].mean()),
                         top1pct_jaccard_vs_mean=len(A & B) / len(A | B),
                         spearman_lira_vs_mean=float(spearmanr(lir, lir0).statistic),
                         ece_mean=float(ece_t.mean()), ece_sd=float(ece_t.std())))
    if save_scores is not None:
        np.savez_compressed(save_scores, member=member, y=yp, owner=owner, P=tp['pool'],
                            **{f'{d}__{a}': v for d, sc in scores_by_def.items() for a, v in sc.items()})
    return rows, diag
