"""Build references/references.csv with formatted APA-style entries using ONLY metadata
returned by the verifying source (Crossref, DataCite, or citation_* meta tags on the
official page). Entries whose source returns no author list are flagged for manual
completion rather than filled from memory."""
import csv
import html
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UA = {'User-Agent': 'Mozilla/5.0 (reference-verification script)'}

# Non-scholarly sources: corporate/organisational authors stated on the page itself.
ORG = {'glba_rule': ('U.S. Federal Trade Commission', 'current', 'Code of Federal Regulations, Title 16, Part 313'),
       'ucibank': ('UCI Machine Learning Repository', 'n.d.', 'Bank Marketing [Data set]'),
       'ucicard': ('UCI Machine Learning Repository', 'n.d.', 'Default of Credit Card Clients [Data set]'),
       'kaggle_lc': ('Kaggle', 'n.d.', 'All Lending Club loan data [Data set mirror of Lending Club public loan data]'),
       'cis545repo': ('Adeyemi, L., Bryant, M., Muzondo, M., Pulakannti, V. R., & Soberanis-Chacon, D.', 2025,
                      'Improving Model Confidence Based Exclusion (MCE): CIS545 Fall 2025 course project report and code repository. University of Michigan-Dearborn')}

# Corrections to source metadata, each documented (source typo or missing organisational author).
FIX = {'nasr2021': ('Nasr, M., Song, S., Thakurta, A., Papernot, N., & Carlini, N.',
                    'Crossref author record contains typos ("Songi", "Carlin"); corrected from the paper itself'),
       'nist2020': ('National Institute of Standards and Technology',
                    'Crossref record has no author; organisational author used'),
       'jia2019': (None, 'Crossref title field holds only "MemGuard"; full title: MemGuard: Defending against Black-Box Membership Inference Attacks via Adversarial Examples')}
TITLE_FIX = {'jia2019': 'MemGuard: Defending against Black-Box Membership Inference Attacks via Adversarial Examples',
             'nist2020': 'NIST Privacy Framework: A Tool for Improving Privacy Through Enterprise Risk Management, Version 1.0'}


def meta(url):
    req = urllib.request.Request(url, headers=UA)
    body = urllib.request.urlopen(req, timeout=30).read().decode('utf-8', 'replace')
    get = lambda n: [html.unescape(m) for m in re.findall(rf'<meta[^>]+name="{n}"[^>]+content="([^"]*)"', body, re.I)]
    return get('citation_author'), (get('citation_publication_date') or get('citation_date') or [''])[0][:4], \
        (get('citation_conference_title') or get('citation_journal_title') or [''])[0], \
        (get('citation_volume') or [''])[0]


def apa_authors(names):
    out = []
    for n in names:
        n = n.strip()
        if not n:
            continue
        if ',' in n:
            fam, giv = [x.strip() for x in n.split(',', 1)]
        else:
            parts = n.split()
            fam, giv = parts[-1], ' '.join(parts[:-1])
        ini = ' '.join(p[0] + '.' for p in re.split(r'[\s\-]+', giv) if p)
        out.append(f'{fam}, {ini}'.strip(', '))
    if len(out) > 20:
        out = out[:19] + ['... ' + out[-1]]
    if len(out) > 1:
        return ', '.join(out[:-1]) + ', & ' + out[-1]
    return out[0] if out else ''


YEAR_SUFFIX = {'carlini2022lira': 'a', 'carlini2022onion': 'b'}


def main():
    rows = list(csv.DictReader(open(ROOT / 'references' / 'verified_references.csv', encoding='utf-8')))
    res = []
    for r in rows:
        if r['verified'] != 'True':
            continue
        key, title, link = r['key'], TITLE_FIX.get(r['key'], r['source_title'].strip()), r['link']
        need = ''
        if key in ORG:
            a, y, v = ORG[key]
            entry = f"{a} ({y}). {v}. {link}"
        elif r['kind'] in ('doi', 'arxiv') or key == 'holm1979':
            names = [x for x in r['source_authors'].split(';') if x.strip()]
            a = apa_authors(names) if names else ''
            if key in FIX:
                a = FIX[key][0] or a
                need = 'corrected: ' + FIX[key][1]
            elif not a:
                need = 'authors missing from source metadata'
            entry = f"{a} ({r['source_year']}). {title}. {r['source_venue']}. {link}"
        else:
            try:
                names, y, venue, vol = meta(link)
                time.sleep(.3)
            except Exception as e:
                names, y, venue, vol = [], '', '', ''
                need = repr(e)[:80]
            a = apa_authors(names)
            if not a:
                need = need or 'authors missing from page metadata'
            venue = venue or {'usenix.org': 'USENIX Security Symposium', 'jmlr.org': 'Journal of Machine Learning Research',
                              'mlr.press': 'Proceedings of Machine Learning Research'}.get(
                next((d for d in ['usenix.org', 'jmlr.org', 'mlr.press'] if d in link), ''), '')
            entry = f"{a} ({y or 'n.d.'}). {title.split('|')[0].strip()}. {venue}{', ' + vol if vol else ''}. {link}"
        entry = re.sub(r'\s+', ' ', entry).replace('..', '.')
        if key in YEAR_SUFFIX:  # APA a/b suffixes for same-author, same-year works
            entry = entry.replace('(2022).', f'(2022{YEAR_SUFFIX[key]}).', 1)
        res.append(dict(key=key, entry=entry, needs_manual_check=need))
        print(('!! ' if need else '   ') + entry[:150])
    res.sort(key=lambda d: d['entry'].lower())
    with open(ROOT / 'references' / 'references.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['key', 'entry', 'needs_manual_check'])
        w.writeheader()
        w.writerows(res)


if __name__ == '__main__':
    main()
