# Data

The raw datasets are public but are not redistributed here. Download them and place all three files in one folder, then run `python scripts/prepare_data.py --raw <folder>`.

| Dataset | Source | Expected file name | SHA-256 of the file used |
|---|---|---|---|
| Bank Marketing | UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/222/bank+marketing | `bank+marketing.zip` | `e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4` |
| Default of Credit Card Clients | UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients | `default+of+credit+card+clients.zip` (the name `default+of+credit+card+clients(1).zip` is also accepted) | `56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602` |
| LendingClub accepted loans 2007–2018Q4 | Kaggle, "Lending Club" by wordsforthewise, https://www.kaggle.com/datasets/wordsforthewise/lending-club (`accepted_2007_to_2018Q4.csv.gz`) | `accepted_2007_to_2018Q4.csv.gz` | `55c16f75120f897683f02e7aabcf080d0e4a20c4832feb1d592cfa941bd62a2d` |

Kaggle requires a free account and acceptance of the dataset's terms. A different download date may produce a different file. If your checksum differs, the subsample and all numbers will differ too.

## Preprocessing (`src/fmlpriv/data.py`)

| Dataset | Steps |
|---|---|
| Bank | `bank-full.csv`; target `y`; `duration` dropped (only known after the call, so it is a leakage risk) |
| Card | Target `default payment next month`; `ID` dropped |
| LendingClub | Read in chunks of 100k. Only resolved loans are kept ("Fully Paid" or "Charged Off"). A 4% random sample is taken per chunk, then 30,000 rows (random_state 42). Target = "Charged Off". `issue_d` dropped. |

One-hot levels are fitted only on a public reference partition, never on member data. For the DP learners, the median, scaling and clipping statistics are also fitted only on that partition.

## Processed outputs

The processed outputs are deterministic gzip files (mtime 0):

| File | Rows | Positive rate | SHA-256 |
|---|---|---|---|
| Bank.csv.gz | 45,211 | 0.117 | `0d5a16f7740d27cdff825e1e5adf269b2dd7c9cac95fc22a29213663cb6ab174` |
| Card.csv.gz | 30,000 | 0.221 | `5257268ce06cf93e7bb3100c6a4a6ebce7d92aa68581b2fda11d78267d4c8672` |
| LendingClub.csv.gz | 30,000 | 0.199 | `9421be78b624709030f64643c2ec3f86aaf5f22754f28626aa4f50d42fe1883a` |

## Citations

- Moro, S., Rita, P., & Cortez, P. Bank Marketing [Dataset]. UCI Machine Learning Repository.
- Yeh, I.-C. Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository.
- See the manuscript reference list for the associated papers.
