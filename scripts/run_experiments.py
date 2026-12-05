"""Run experiment grids. Usage:

  python scripts/prepare_data.py --raw /path/to/raw --out data/processed
  python scripts/run_experiments.py --grid main        # 3 datasets x 10 seeds x {RF, LR, HGB}
  python scripts/run_experiments.py --grid arch        # extra architectures (ET, MLP, RF-L25), 5 seeds
  python scripts/run_experiments.py --grid dp          # DP-LR / DP-RDT epsilon sweep, 5 seeds
  python scripts/run_experiments.py --grid size        # constituent size m in {250, 500, 2000}, RF, 5 seeds
  python scripts/run_experiments.py --grid ensemble    # ensemble size E in {3, 7, 10}, RF, 5 seeds
  python scripts/run_experiments.py --grid smoke       # quick check

Results are appended per game (resumable) to results/<grid>_attacks.csv and
results/<grid>_diagnostics.csv.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from fmlpriv.data import load_processed  # noqa: E402
from fmlpriv.experiment import run_game  # noqa: E402

DATASETS = ['Bank', 'Card', 'LendingClub']
EXCL = ['Mean', 'MCE', 'CDE', 'HCE', 'KLD', 'TME', 'Rounded', 'Label', 'Oracle', 'OracleR2']
CORE = ['Mean', 'MCE', 'CDE', 'KLD', 'TME', 'Oracle']


def grid(name):
    g = []
    if name == 'smoke':
        g = [dict(dataset='Card', seed=0, arch='RF', K=4, defenses=EXCL)]
    if name == 'main':
        g = [dict(dataset=d, seed=s, arch=a, defenses=EXCL) for a in ['RF', 'LR', 'HGB']
             for d in DATASETS for s in range(10)]
    if name == 'arch':
        g = [dict(dataset=d, seed=s, arch=a, defenses=EXCL) for a in ['ET', 'RF-L25', 'MLP']
             for d in DATASETS for s in range(5)]
    if name == 'dp':
        archs = [f'DP-LR-{e}' for e in (0.5, 1, 2, 4, 8, 16)] + [f'DP-RDT-{e}' for e in (1, 4, 16, 64)]
        g = [dict(dataset=d, seed=s, arch=a, defenses=['Mean', 'MCE', 'KLD']) for a in archs
             for d in DATASETS for s in range(5)]
    if name == 'size':
        g = [dict(dataset=d, seed=s, arch='RF', m=m, defenses=CORE) for m in (250, 500, 2000)
             for d in DATASETS for s in range(5)]
    if name == 'ensemble':
        g = [dict(dataset=d, seed=s, arch='RF', E=e, m=1000, defenses=CORE) for e in (3, 7, 10)
             for d in DATASETS for s in range(5)]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', required=True)
    ap.add_argument('--processed', default=str(ROOT / 'data' / 'processed'))
    ap.add_argument('--out', default=str(ROOT / 'results'))
    ap.add_argument('--save-scores', action='store_true')
    ap.add_argument('--part', default='0/1', help='i/n: run every n-th game starting at i (parallel shards)')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pi, pn = map(int, args.part.split('/'))
    tag = args.grid if pn == 1 else f'{args.grid}.part{pi}of{pn}'
    fa, fd = out / f'{tag}_attacks.csv', out / f'{tag}_diagnostics.csv'
    done = set()
    if fa.exists():
        prev = pd.read_csv(fa)
        done = set(map(tuple, prev[['dataset', 'seed', 'arch', 'E', 'm']].drop_duplicates().astype(str).values))
    cache = {}
    for gi, cfg in enumerate(grid(args.grid)):
        if gi % pn != pi:
            continue
        cfg = dict(dict(E=5, m=1000, K=16), **cfg)
        key = tuple(str(cfg[k]) for k in ['dataset', 'seed', 'arch', 'E', 'm'])
        if key in done:
            continue
        if cfg['dataset'] not in cache:
            cache[cfg['dataset']] = load_processed(Path(args.processed), cfg['dataset'])
        df, y, cat, num = cache[cfg['dataset']]
        t0 = time.perf_counter()
        ss = None
        if args.save_scores and cfg['seed'] == 0:
            (out / 'scores').mkdir(exist_ok=True)
            ss = out / 'scores' / f"{args.grid}_{cfg['dataset']}_{cfg['arch']}_E{cfg['E']}_m{cfg['m']}.npz"
        rows, diag = run_game(df, y, cat, num, save_scores=ss, **cfg)
        pd.DataFrame(rows).to_csv(fa, mode='a', header=not fa.exists(), index=False)
        pd.DataFrame(diag).to_csv(fd, mode='a', header=not fd.exists(), index=False)
        print(f"{key} done in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
