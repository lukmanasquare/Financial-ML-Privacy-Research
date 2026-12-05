"""Convert the three raw public archives into processed CSVs and record checksums.

  python scripts/prepare_data.py --raw /path/to/raw_archives --out data/processed
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from fmlpriv.data import prepare_all  # noqa: E402


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True)
    ap.add_argument('--out', default=str(ROOT / 'data' / 'processed'))
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    info = prepare_all(raw, out)
    info['raw_sha256'] = {p.name: sha256(p) for p in sorted(raw.iterdir()) if p.is_file()}
    info['processed_sha256'] = {p.name: sha256(p) for p in sorted(out.glob('*.csv.gz'))}
    (out / 'manifest.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
