"""Mechanism test for the 'majority-class anchoring' account (Section 4.3).

Reconstructs exactly the same target ensembles as the main grid (same RNG stream) and,
for every member record, classifies it as
  typical  : its true label equals the majority vote of the E-1 constituents that did NOT train on it
  atypical : otherwise (long-tail / minority-pattern records; Feldman 2020)
and records which constituent each exclusion rule removes.

Prediction formulated before this script was run (after inspecting interim aggregate
results, i.e. post hoc with respect to the v2 aggregate data, NOT preregistered):
  P1 MCE/HCE remove the owner far less often for atypical members than for typical ones,
     because the owner is the *least* confident constituent in the majority class.
  P2 CDE/KLD remove the owner more often than MCE for atypical members.
  P3 Under Mean, atypical members are over-represented among LiRA hits at 1% FPR, and MCE
     increases the share of atypical members among hits.

Outputs results/mechanism_owner_hits.csv and results/mechanism_lira_hits.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from fmlpriv import defenses as D  # noqa: E402
from fmlpriv.data import Encoder, load_processed  # noqa: E402
from fmlpriv.experiment import DS_INDEX, _fit_ensemble  # noqa: E402
from fmlpriv.models import PublicScaler  # noqa: E402

RULES = ['MCE', 'HCE', 'CDE', 'KLD', 'TME']


def target(df, y, cat, num, dataset, seed, arch='RF', E=5, m=1000):
    rng = np.random.default_rng(10_000 * DS_INDEX[dataset] + seed)
    N = E * m
    perm = rng.permutation(len(y))
    pool, rest = perm[:2 * N], perm[2 * N:]
    ref, caldef = rest[:2000], rest[2000:4000]
    enc = Encoder(cat, num).fit(df.iloc[ref])
    X = enc.transform(df)
    scaler = PublicScaler(X[ref])
    order = rng.permutation(len(pool))
    mem = order[:N]
    owner = np.full(len(pool), -1)
    parts = []
    for j, ch in enumerate(np.array_split(mem, E)):
        owner[ch] = j
        parts.append(pool[ch])
    tp, _ = _fit_ensemble(arch, X, y, parts, {'pool': pool, 'cal': caldef}, seed, scaler)
    e = np.array([D.ece(tp['cal'][:, j], y[caldef]) for j in range(E)])
    return tp['pool'], owner, y[pool], e


def typicality(P, owner, yp):
    m = owner >= 0
    Pm, om = P[m], owner[m]
    mask = np.ones_like(Pm, bool)
    mask[np.arange(len(om)), om] = False
    others = Pm[mask].reshape(len(om), -1)
    vote = (others >= .5).mean(1)
    maj = np.where(vote == .5, others.mean(1) >= .5, vote > .5).astype(int)
    return m, maj != yp[m]


def main():
    out = ROOT / 'results'
    rows = []
    for ds in ['Bank', 'Card', 'LendingClub']:
        df, y, cat, num = load_processed(ROOT / 'data' / 'processed', ds)
        for seed in range(10):
            P, owner, yp, e = target(df, y, cat, num, ds, seed)
            m, atyp = typicality(P, owner, yp)
            for r in RULES:
                _, ex = D.apply(P, r, e, owner)
                hit = ex[m] == owner[m]
                if r == 'TME':  # TME removes both the max- and min-confidence constituents
                    q = D.majority_conf(P)
                    qq = q.copy()
                    qq[np.arange(len(q)), q.argmax(1)] = np.inf
                    hit = hit | (qq.argmin(1)[m] == owner[m])
                for grp, g in [('typical', ~atyp), ('atypical', atyp)]:
                    rows.append(dict(dataset=ds, seed=seed, rule=r, group=grp, n=int(g.sum()),
                                     share=float(g.mean()), owner_hit_rate=float(hit[g].mean())))
            print(ds, seed, f'atypical share={atyp.mean():.3f}', flush=True)
    pd.DataFrame(rows).to_csv(out / 'mechanism_owner_hits.csv', index=False)

    # P3: LiRA hits at 1% FPR from saved seed-0 per-record scores
    hits = []
    for ds in ['Bank', 'Card', 'LendingClub']:
        f = out / 'scores' / f'main_{ds}_RF_E5_m1000.npz'
        if not f.exists():
            continue
        z = np.load(f)
        member, owner, yp, P = z['member'], z['owner'], z['y'], z['P']
        m, atyp = typicality(P, owner, yp)
        atyp_full = np.zeros(len(member), bool)
        atyp_full[np.where(m)[0]] = atyp
        for r in ['Mean', 'MCE', 'HCE', 'CDE', 'KLD', 'TME']:
            for atk in ['LiRA-online', 'LiRA-offline']:
                s = z[f'{r}__{atk}']
                thr = np.quantile(s[~member], .99)
                h = member & (s > thr)
                hits.append(dict(dataset=ds, rule=r, attack=atk, n_hits=int(h.sum()),
                                 tpr=float(h.sum() / member.sum()),
                                 atypical_hits=int((h & atyp_full).sum()),
                                 atypical_share_of_hits=float((h & atyp_full).sum() / max(h.sum(), 1)),
                                 atypical_share_of_members=float(atyp.mean()),
                                 tpr_atypical=float((h & atyp_full).sum() / max(atyp_full.sum(), 1)),
                                 tpr_typical=float((h & ~atyp_full & member).sum() / max((member & ~atyp_full).sum(), 1))))
    pd.DataFrame(hits).to_csv(out / 'mechanism_lira_hits.csv', index=False)


if __name__ == '__main__':
    main()
