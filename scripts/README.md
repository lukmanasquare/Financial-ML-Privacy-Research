# scripts

Run every script from the repository root, in this order:

```bash
python scripts/prepare_data.py --raw <raw data folder>      # data/processed + manifest.json
python scripts/run_experiments.py --grid smoke              # quick check
python scripts/run_experiments.py --grid main --save-scores --part 0/4   # ... 1/4, 2/4, 3/4
python scripts/run_experiments.py --grid arch --part 0/3    # ... 1/3, 2/3
python scripts/run_experiments.py --grid dp --part 0/2      # ... 1/2
python scripts/run_experiments.py --grid size --part 0/2    # ... 1/2
python scripts/run_experiments.py --grid ensemble --part 0/2   # ... 1/2
python scripts/mechanism.py                                 # owner-exclusion and typicality test
python scripts/analyze.py                                   # tables/ and figures/
```

To rebuild the manuscript and documents:

```bash
python scripts/verify_references.py    # needs network access
python scripts/format_references.py    # needs network access
python scripts/check_citations.py
python scripts/make_manuscript_tables.py
python scripts/build_manuscript.py
python scripts/make_notebooks.py
python scripts/build_docs.py
```

| Script | Role |
|---|---|
| `prepare_data.py` | Converts the three raw files to processed CSVs and records SHA-256 checksums |
| `run_experiments.py` | Defines and runs the experiment grids. Supports sharding (`--part i/n`) and resumes from existing CSVs. |
| `mechanism.py` | Tests the majority-class anchoring account: how often each rule excludes the record's owner, split by typical and atypical members, and LiRA hits by typicality |
| `analyze.py` | Merges shards, writes tables T1–T12 and figures F2–F7, and runs the paired tests with Holm and BH correction |
| `verify_references.py` | Verifies every candidate reference against Crossref, DataCite/arXiv or the official page |
| `format_references.py` | Writes APA-style entries from the verified metadata only |
| `check_citations.py` | Checks that every in-text citation has a verified reference, and the reverse |
| `make_manuscript_tables.py` | Builds the compact tables embedded in the manuscript |
| `build_manuscript.py` | Builds `manuscript/Manuscript_v2.docx` |
| `make_notebooks.py` | Generates and executes the four notebooks |
| `build_docs.py` | Builds the technical supplement and the Word versions of `docs/` |