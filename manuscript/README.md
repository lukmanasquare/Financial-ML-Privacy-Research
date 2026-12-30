# manuscript

| File | Contents |
|---|---|
| `T_*.csv` | Compact tables embedded in the manuscript, from `scripts/make_manuscript_tables.py` |
| `cited_keys.txt` | References actually cited, from `scripts/check_citations.py` |
| `Manuscript_v2.docx` | Built by `scripts/build_manuscript.py` |
| `Manuscript_v2.pdf` | Exported from the `.docx` with Microsoft Word |

To rebuild: `python scripts/check_citations.py`, then `python scripts/make_manuscript_tables.py`, then `python scripts/build_manuscript.py`.
