"""Output-side ensemble defenses.

``P`` is an (n, E) matrix of positive-class probabilities from E constituents trained on
disjoint partitions. Every function returns (released_probability, excluded_index) where
excluded_index is -1 when no single constituent is excluded.

Rules adapted from the CIS545 'Improve MCE' repository (binary case):
  MCE  exclude argmax q_i, q_i = probability assigned to the majority-vote class
  CDE  exclude argmax |q_i - mean(q)|
  HCE  exclude argmax q_i * (1 + ECE_i), ECE on a separate calibration set
  KLD  exclude argmax KL(Bern(p_i) || Bern(mean p))   (code version; the 2025 report's
       description of member/non-member reference distributions was not implemented)
New in this study (formulated from the order-statistic analysis in Section 4):
  TME  symmetric trimmed mean: exclude argmax q_i and argmin q_i
Reference / baselines:
  Mean, Rounded (1 d.p.), Label (hard label only),
  Oracle: MIAShield-style ideal exclusion of the constituent that trained the record
          (requires knowledge of membership; an unattainable upper reference).
"""
from __future__ import annotations

import numpy as np

EXCLUSION_RULES = ['MCE', 'CDE', 'HCE', 'KLD', 'TME']
ALL_DEFENSES = ['Mean', 'MCE', 'CDE', 'HCE', 'KLD', 'TME', 'Rounded', 'Label', 'Oracle', 'OracleR2']


def ece(p, y, bins=10):
    c = np.maximum(p, 1 - p)
    a = (p >= .5) == y
    out = 0.0
    for i in range(bins):
        m = (c > i / bins) & (c <= (i + 1) / bins)
        if m.any():
            out += m.mean() * abs(c[m].mean() - a[m].mean())
    return out


def majority_conf(P):
    E = P.shape[1]
    votes = (P >= .5).sum(1, keepdims=True)
    pos = (2 * votes > E) | ((2 * votes == E) & (P.mean(1, keepdims=True) >= .5))
    return np.where(pos, P, 1 - P)


def _drop(P, idx):
    n, E = P.shape
    return (P.sum(1) - P[np.arange(n), idx]) / (E - 1)


def apply(P, method, ece_vec=None, owner=None):
    n, E = P.shape
    avg = P.mean(1)
    none = np.full(n, -1)
    if method == 'Mean':
        return avg, none
    if method == 'Rounded':
        return np.round(avg, 1), none
    if method == 'Label':
        return (avg >= .5).astype(float), none
    if method in ('Oracle', 'OracleR2'):
        # owner[i] = index of constituent that trained record i, or -1 for non-members
        out = avg.copy()
        m = owner >= 0
        out[m] = _drop(P[m], owner[m])
        if method == 'OracleR2':  # rounding closes the averaging-granularity side channel
            out = np.round(out, 2)
        return out, np.where(m, owner, -1)
    q = majority_conf(P)
    if method == 'MCE':
        s = q
    elif method == 'CDE':
        s = np.abs(q - q.mean(1, keepdims=True))
    elif method == 'HCE':
        s = q * (1 + np.asarray(ece_vec)[None, :])
    elif method == 'KLD':
        a = np.clip(P, 1e-8, 1 - 1e-8)
        b = np.clip(avg[:, None], 1e-8, 1 - 1e-8)
        s = a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))
    elif method == 'TME':
        hi = q.argmax(1)
        qq = q.copy()
        qq[np.arange(n), hi] = np.inf
        lo = qq.argmin(1)
        keep = np.ones_like(P, dtype=bool)
        keep[np.arange(n), hi] = False
        keep[np.arange(n), lo] = False
        return (P * keep).sum(1) / (E - 2), hi
    else:
        raise ValueError(method)
    idx = s.argmax(1)
    return _drop(P, idx), idx
