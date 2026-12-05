"""Verify each candidate reference against an authoritative source and write
references/verified_references.csv (metadata as returned by the source).

DOIs -> Crossref REST API; arXiv ids -> arXiv export API; other -> official page HTML.
No personal data is sent; a generic User-Agent is used.
"""
import csv
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'references'))
from candidates import CANDIDATES  # noqa: E402

UA = {'User-Agent': 'Mozilla/5.0 (reference-verification script)'}


def get(url, timeout=30):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode('utf-8', 'replace')


def norm(s):
    import unicodedata
    s = unicodedata.normalize('NFKD', html.unescape(s)).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]+', ' ', s.lower()).strip()


# JSTOR blocks automated access; this item was verified manually by web search on
# 2026-12-02 (multiple independent bibliographic listings agree on the metadata below).
MANUAL = {'holm1979': ('A Simple Sequentially Rejective Multiple Test Procedure', 'Holm, Sture', 1979,
                       'Scandinavian Journal of Statistics 6(2), 65-70')}


def check(kind, ident, frag):
    if kind == 'doi':
        st, body = get('https://api.crossref.org/works/' + urllib.parse.quote(ident))
        m = json.loads(body)['message']
        title = ' '.join(m.get('title', []))
        authors = '; '.join(f"{a.get('family', '')}, {a.get('given', '')}".strip(', ')
                            for a in m.get('author', []))
        year = (m.get('published-print') or m.get('published-online') or m.get('issued') or {}).get('date-parts', [[None]])[0][0]
        venue = ' '.join(m.get('container-title', [])) or m.get('publisher', '')
        link = 'https://doi.org/' + ident
        return norm(frag) in norm(title), title, authors, year, venue, link
    if kind == 'arxiv':  # arXiv DOIs are registered with DataCite
        st, body = get('https://api.datacite.org/dois/10.48550/arxiv.' + ident)
        a = json.loads(body)['data']['attributes']
        title = ' '.join(t['title'] for t in a.get('titles', []))
        authors = '; '.join(c.get('name', '') for c in a.get('creators', []))
        return (norm(frag) in norm(title), title, authors, a.get('publicationYear'),
                'arXiv preprint arXiv:' + ident, 'https://doi.org/10.48550/arXiv.' + ident)
    st, body = get(ident)
    t = re.search(r'<title[^>]*>(.*?)</title>', body, re.S | re.I)
    title = re.sub(r'\s+', ' ', t.group(1)).strip() if t else ''
    return (st == 200 and norm(frag) in norm(body)), html.unescape(title), '', None, '', ident


def main():
    out = ROOT / 'references' / 'verified_references.csv'
    rows = []
    for key, kind, ident, frag in CANDIDATES:
        try:
            if key in MANUAL:
                title, authors, year, venue = MANUAL[key]
                ok, link, err = True, ident, 'verified manually (web search 2026-12-02); JSTOR blocks scripts'
            else:
                ok, title, authors, year, venue, link = check(kind, ident, frag)
                err = ''
        except Exception as e:  # network or parse failure -> unverified
            ok, title, authors, year, venue, link, err = False, '', '', None, '', ident, repr(e)[:200]
        rows.append(dict(key=key, verified=ok, kind=kind, identifier=ident, source_title=title,
                         source_authors=authors[:400], source_year=year, source_venue=venue, link=link,
                         error=err))
        print(('OK  ' if ok else 'FAIL'), key, '|', title[:90], err, flush=True)
        time.sleep(0.4)
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(sum(r['verified'] for r in rows), 'of', len(rows), 'verified')


if __name__ == '__main__':
    main()
