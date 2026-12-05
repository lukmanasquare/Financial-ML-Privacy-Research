"""Cross-check in-text citations against the verified reference list.

Writes manuscript/cited_keys.txt (references actually cited, used by the builder) and
prints (a) verified references never cited and (b) in-text citations with no matching
verified reference (author surname + year)."""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
text = '\n'.join(p.read_text(encoding='utf-8') for p in sorted((ROOT / 'manuscript').glob('part*.md')))
text += '\n' + '\n'.join(p.read_text(encoding='utf-8') for p in (ROOT / 'manuscript').glob('T_*.csv'))
refs = list(csv.DictReader(open(ROOT / 'references' / 'references.csv', encoding='utf-8')))
ALIAS = {'nist2020': ('NIST', '2020'), 'glba_rule': ('16 CFR Part 313', ''), 'ucibank': ('UCI', ''), 'ucicard': ('UCI', ''),
         'kaggle_lc': ('Kaggle', ''), 'cis545repo': ('CIS545', '')}
cited, uncited = [], []
for r in refs:
    m = re.match(r'([^,(]+)', r['entry'])
    fam = m.group(1).strip()
    year = re.search(r'\((\d{4}|n\.d\.|current)\)', r['entry'])
    year = year.group(1) if year else ''
    fam, year = ALIAS.get(r['key'], (fam, year))
    pat = re.escape(fam.split()[-1] if ' ' in fam and r['key'] not in ALIAS else fam)
    ok = re.search(pat + r'[^;\n]{0,40}?' + re.escape(year), text) if year and year.isdigit() else re.search(pat, text)
    (cited if ok else uncited).append(r['key'])
(ROOT / 'manuscript' / 'cited_keys.txt').write_text('\n'.join(cited))
print(len(cited), 'cited;', len(uncited), 'verified but not cited:', uncited)
intext = set(re.findall(r'([A-Z][A-Za-zšéè\-]+)(?: et al\.| and [A-Z][a-z]+| & [A-Z][a-z]+)?,? \(?(\d{4})[ab]?\)?', text))
fams = '\n'.join(r['entry'] for r in refs)
missing = sorted({f'{a} {y}' for a, y in intext if a not in ('Table', 'Figure', 'Section', 'ICLR', 'December', 'Version') and not re.search(re.escape(a) + r'[^\n]{0,600}\(' + y, fams)})
print('possible unmatched in-text citations:', missing)
