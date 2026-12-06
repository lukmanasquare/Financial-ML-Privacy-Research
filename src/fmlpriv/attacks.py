"""Membership-inference attacks against a released positive-class probability.

Threat model (Section 3.4): black-box access to the released score; the attacker knows
the true label of each candidate, the data distribution, the candidate pool, the model
specification and the output defense (Kerckhoffs' principle). Attacks that use shadow
ensembles simulate the defense on their shadows and are therefore *defense-adaptive*;
'LiRA-naive' deliberately ignores the defense to quantify the value of adaptivity.

Scores are oriented so that larger => 'member'.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

ATTACKS = ['Confidence', 'Loss', 'Gap', 'Shadow-LR', 'Shadow-GBM',
           'LiRA-offline', 'LiRA-online', 'LiRA-naive']


def true_label_prob(a, y):
    return np.where(y == 1, a, 1 - a)


def phi(a, y, eps=1e-4):
    t = np.clip(true_label_prob(a, y), eps, 1 - eps)
    return np.log(t) - np.log(1 - t)


def features(a, y):
    t = true_label_prob(a, y)
    return np.column_stack([a, np.maximum(a, 1 - a), t, -np.log(np.clip(t, 1e-8, 1)),
                            (a >= .5) == y, y, phi(a, y)])


def _gauss_ll(x, mu, sd):
    return -0.5 * ((x - mu) / sd) ** 2 - np.log(sd)


def lira(phi_t, phi_s, in_s, online=True):
    """phi_t: (n,) target statistic; phi_s: (K, n) shadow statistics; in_s: (K, n) bool.
    Uses per-record means with globally pooled variances (recommended by Carlini et al.
    2022 when the number of shadow models is small)."""
    out = ~in_s
    cnt_in, cnt_out = in_s.sum(0), out.sum(0)
    mu_out = np.where(cnt_out > 0, (phi_s * out).sum(0) / np.maximum(cnt_out, 1),
                      phi_s[out].mean())
    sd_out = max(np.sqrt(((phi_s - mu_out) ** 2)[out].mean()), 1e-3)
    if not online:
        return (phi_t - mu_out) / sd_out
    mu_in = np.where(cnt_in > 0, (phi_s * in_s).sum(0) / np.maximum(cnt_in, 1),
                     phi_s[in_s].mean())
    sd_in = max(np.sqrt(((phi_s - mu_in) ** 2)[in_s].mean()), 1e-3)
    return _gauss_ll(phi_t, mu_in, sd_in) - _gauss_ll(phi_t, mu_out, sd_out)


def run_attacks(a_t, y, shadow_released, shadow_in, shadow_mean=None, n_train_shadows=4, seed=0):
    """a_t: released target outputs on the candidate pool; shadow_released: (K, n) released
    outputs of shadow ensembles with the same defense; shadow_in: (K, n) membership masks;
    shadow_mean: (K, n) undefended (Mean) shadow outputs for the non-adaptive LiRA."""
    s = {}
    s['Confidence'] = np.maximum(a_t, 1 - a_t)
    s['Loss'] = true_label_prob(a_t, y)
    s['Gap'] = ((a_t >= .5) == y).astype(float)
    k = min(n_train_shadows, len(shadow_released))
    Xs = np.vstack([features(shadow_released[i], y) for i in range(k)])
    ms = np.concatenate([shadow_in[i] for i in range(k)]).astype(int)
    Xt = features(a_t, y)
    lr = LogisticRegression(max_iter=1000).fit(Xs, ms)
    s['Shadow-LR'] = lr.predict_proba(Xt)[:, 1]
    gb = HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(Xs, ms)
    s['Shadow-GBM'] = gb.predict_proba(Xt)[:, 1]
    pt = phi(a_t, y)
    ps = np.vstack([phi(r, y) for r in shadow_released])
    s['LiRA-offline'] = lira(pt, ps, shadow_in, online=False)
    s['LiRA-online'] = lira(pt, ps, shadow_in, online=True)
    if shadow_mean is not None:
        pm = np.vstack([phi(r, y) for r in shadow_mean])
        s['LiRA-naive'] = lira(pt, pm, shadow_in, online=True)
    return s


def tpr_at(fpr, tpr, level):
    ok = fpr <= level
    return float(tpr[ok].max()) if ok.any() else 0.0


def attack_metrics(member, score):
    f, t, _ = roc_curve(member, score)
    return dict(attack_auc=roc_auc_score(member, score), advantage=float(np.max(t - f)),
                tpr_at_1pct=tpr_at(f, t, .01), tpr_at_01pct=tpr_at(f, t, .001))
