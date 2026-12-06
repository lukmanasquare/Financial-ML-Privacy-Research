"""Dataset loading and preparation.

Raw archives are NOT redistributed. Place the following files (as downloaded from
their official sources) in a raw-data directory and run ``scripts/prepare_data.py``:

* ``bank+marketing.zip``  - UCI Bank Marketing (contains bank.zip -> bank-full.csv)
* ``default+of+credit+card+clients.zip`` - UCI Default of Credit Card Clients (.xls inside)
* ``accepted_2007_to_2018Q4.csv.gz`` - Lending Club accepted loans 2007-2018Q4 (Kaggle mirror)

The Lending Club subsample reproduces the v1 benchmark exactly: each 100,000-row
chunk of resolved loans contributes a 4% sample (random_state=42), and 30,000 rows
are then drawn from the pooled sample (random_state=42).
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

LC_COLS = ['loan_status', 'loan_amnt', 'term', 'int_rate', 'installment', 'grade',
           'emp_length', 'home_ownership', 'annual_inc', 'purpose', 'dti', 'delinq_2yrs',
           'fico_range_low', 'fico_range_high', 'open_acc', 'pub_rec', 'revol_bal',
           'revol_util', 'total_acc', 'issue_d']

CARD_ZIP_NAMES = ['default+of+credit+card+clients.zip', 'default+of+credit+card+clients(1).zip']


def load_bank(raw: Path) -> pd.DataFrame:
    z = zipfile.ZipFile(raw / 'bank+marketing.zip')
    inner = zipfile.ZipFile(io.BytesIO(z.read('bank.zip')))
    x = pd.read_csv(inner.open('bank-full.csv'), sep=';')
    y = x.pop('y').eq('yes').astype(int)
    # 'duration' is only known after the call ends (outcome leakage; Moro et al. 2014)
    x = x.drop(columns='duration')
    x['y'] = y
    return x


def load_card(raw: Path) -> pd.DataFrame:
    path = next(raw / n for n in CARD_ZIP_NAMES if (raw / n).exists())
    z = zipfile.ZipFile(path)
    name = [n for n in z.namelist() if n.lower().endswith(('.xls', '.xlsx'))][0]
    x = pd.read_excel(io.BytesIO(z.read(name)), header=1)
    y = x.pop(x.columns[-1]).astype(int)
    x = x.drop(columns='ID')
    x['y'] = y
    return x


def load_lendingclub(raw: Path) -> pd.DataFrame:
    parts = []
    for c in pd.read_csv(raw / 'accepted_2007_to_2018Q4.csv.gz', usecols=LC_COLS,
                         chunksize=100000, low_memory=False):
        c = c[c.loan_status.isin(['Fully Paid', 'Charged Off'])]
        parts.append(c.sample(frac=.04, random_state=42))
    x = pd.concat(parts).sample(n=30000, random_state=42)
    y = x.pop('loan_status').eq('Charged Off').astype(int)
    x = x.drop(columns='issue_d')  # temporal field not used as predictor
    x['y'] = y.values
    return x.reset_index(drop=True)


LOADERS = {'Bank': load_bank, 'Card': load_card, 'LendingClub': load_lendingclub}


def prepare_all(raw: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    info = {}
    for name, fn in LOADERS.items():
        df = fn(raw)
        df.to_csv(out / f'{name}.csv.gz', index=False,
                  compression={'method': 'gzip', 'mtime': 0})  # deterministic bytes
        info[name] = dict(rows=len(df), positives=int(df.y.sum()), prevalence=float(df.y.mean()),
                          columns=len(df.columns) - 1)
        print(name, info[name], flush=True)
    return info


def load_processed(proc: Path, name: str):
    df = pd.read_csv(proc / f'{name}.csv.gz', low_memory=False)
    y = df.pop('y').to_numpy().astype(int)
    cat = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    num = [c for c in df.columns if c not in cat]
    return df, y, cat, num


class Encoder:
    """One-hot vocabulary fitted on a *public reference* partition only (never on
    target members, target non-members or shadow pools). Numeric columns are passed
    through with NaN retained; imputation is fitted inside each constituent model."""

    def __init__(self, cat, num):
        self.cat, self.num = cat, num

    def fit(self, df_ref: pd.DataFrame):
        self.levels = {c: sorted(df_ref[c].dropna().astype(str).unique()) for c in self.cat}
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        blocks = [df[self.num].to_numpy(dtype=float)]
        for c in self.cat:
            v = df[c].astype(str).where(df[c].notna(), None).to_numpy()
            blocks.append(np.column_stack([(v == lv) for lv in self.levels[c]]).astype(float)
                          if self.levels[c] else np.zeros((len(df), 0)))
        return np.column_stack(blocks)
