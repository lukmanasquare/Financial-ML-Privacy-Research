"""Assemble manuscript/part*.md + tables + figures + verified references into
manuscript/Manuscript_v2.docx (python-docx). PDF export is done separately via Word.

Markup: '# ' title, '## '/'### ' headings, '* ' bullets, '1. ' numbered items,
**bold**, *italic*, @TABLE <name>, @FIG <file>|<caption>, @AUTHORS, @NOTE, @KEYWORDS.
"""
import csv
import re
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
M, TB, FG = ROOT / 'manuscript', ROOT / 'tables', ROOT / 'figures'

# Tables are numbered in order of appearance: 1, 2, ... in the main text and A1, A2, ...
# after the '@APPENDIX' marker (the appendix is placed after the reference list).
CAPTIONS = {
    'T_novelty': 'Novelty assessment against the reviewed literature.',
    'T1_datasets': 'Datasets after preprocessing (positive rate = share of positive outcomes).',
    'T2_v1_reproduction': 'Independent reproduction of the version-1 benchmark (324 rows).',
    'T_audit': 'Audit findings and corrections.',
    'T_main_auc': 'Mean attack ROC-AUC by architecture and output rule (main grid: 3 datasets x 10 seeds; architecture grid: 3 x 5). Max = mean over games of the strongest attack in each game.',
    'T_main_tpr': 'Mean TPR at 1% FPR (thresholds selected on the evaluation ROC).',
    'T_utility': 'Predictive AUC on the held-out test set (mean over seeds) and overhead of the output rule.',
    'T_stats': 'Paired differences from Mean across 30 RF games (3 datasets x 10 seeds): mean difference, 95% t-interval, Wilcoxon p, Benjamini-Hochberg q and Holm-adjusted p (family of 153 tests per architecture), and number of games with a within-game DeLong p < 0.05.',
    'T_dp': 'Differentially private learners (five-member ensembles, Mean release): attack AUC, LiRA TPR at 1% FPR and predictive AUC by epsilon (3 datasets x 5 seeds).',
    'T_robust': 'Robustness of LiRA leakage to training size m and ensemble size E (RF, 3 datasets x 5 seeds).',
    'T_mech': 'Mechanism test: owner-exclusion rates by member typicality (RF, 3 datasets x 10 seeds) and LiRA-online exposure at 1% FPR (seed 0).',
    'T_redis': 'Redistribution: number of the eight attacks whose mean AUC fell (>0.005) or rose (>0.005), and whose TPR@1% fell or rose (>0.002), relative to Mean.',
}
COUNT = {'table': 0, 'fig': 0, 'prefix': ''}


def add_runs(p, text, size=None):
    text = text.replace('`', '')
    for part in re.split(r'(\*\*[^*]+\*\*|\*[^*]+\*)', text):
        if not part:
            continue
        if part.startswith('**'):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith('*') and part.endswith('*') and len(part) > 2:
            r = p.add_run(part[1:-1]); r.italic = True
        else:
            r = p.add_run(part)
        if size:
            r.font.size = Pt(size)


def add_table(doc, name):
    COUNT['table'] += 1
    label = f"Table {COUNT['prefix']}{COUNT['table']}"
    print(f'  {label}: {name}')
    src = M / f'{name}.csv' if (M / f'{name}.csv').exists() else TB / f'{name}.csv'
    df = pd.read_csv(src, dtype=str).fillna('')
    p = doc.add_paragraph()
    r = p.add_run(f'{label}. '); r.bold = True
    p.add_run(CAPTIONS[name])
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = 'Light Grid Accent 1'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, c in enumerate(df.columns):
        cell = t.rows[0].cells[j]
        cell.text = ''
        rr = cell.paragraphs[0].add_run(str(c)); rr.bold = True; rr.font.size = Pt(7.5)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = ''
            rr = cells[j].paragraphs[0].add_run(str(v)); rr.font.size = Pt(7.5)
    doc.add_paragraph()


def add_fig(doc, spec):
    COUNT['fig'] += 1
    label = f"Figure {COUNT['prefix']}{COUNT['fig']}"
    f, cap = spec.split('|', 1)
    print(f'  {label}: {f.strip()}')
    doc.add_picture(str(FG / f.strip()), width=Inches(6.3))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    r = p.add_run(f'{label}. '); r.bold = True
    p.add_run(cap.strip())


def main():
    doc = Document()
    st = doc.styles['Normal']
    st.font.name = 'Times New Roman'
    st.font.size = Pt(11)
    text = '\n'.join((M / f).read_text(encoding='utf-8') for f in sorted(p.name for p in M.glob('part*.md')))
    main_text, _, appendix = text.partition('@APPENDIX')
    words = render(doc, main_text)
    add_references(doc)
    if appendix.strip():
        COUNT.update(table=0, fig=0, prefix='A')
        render(doc, appendix, count=False)
    out = M / 'Manuscript_v2.docx'
    doc.save(out)
    print('saved', out, 'main-text words (approx., excl. tables/refs/statements):', words)


def add_pipe_table(doc, rows):
    """Unnumbered in-text table from Markdown pipe rows (header first, separator skipped)."""
    rows = [[c.strip() for c in r.strip().strip('|').split('|')] for r in rows]
    rows = [r for r in rows if not all(re.fullmatch(r':?-{3,}:?', c) for c in r if c)]
    t = doc.add_table(rows=0, cols=max(len(r) for r in rows))
    t.style = 'Light Grid Accent 1'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, r in enumerate(rows):
        cells = t.add_row().cells
        for j, v in enumerate(r):
            v = v.replace('∣', '|')
            cells[j].text = ''
            add_runs(cells[j].paragraphs[0], f'**{v}**' if i == 0 and v else v, 8.5)
    doc.add_paragraph()


def render(doc, text, count=True):
    words = 0
    in_refs_or_after = not count
    lines = [l.rstrip() for l in text.replace('\\|', '∣').splitlines()]
    i = 0
    while i < len(lines):
        s = lines[i]
        if s.startswith('|'):
            block = []
            while i < len(lines) and lines[i].startswith('|'):
                block.append(lines[i]); i += 1
            add_pipe_table(doc, block)
            continue
        s = s.replace('∣', '|')
        i += 1
        if s.startswith('- '):
            s = '* ' + s[2:]
        if s.startswith('  - '):
            p = doc.add_paragraph(style='List Bullet 2'); add_runs(p, s[4:])
            words += 0 if in_refs_or_after else len(s.split())
            continue
        if not s:
            continue
        if s.startswith('# '):
            h = doc.add_heading(s[2:], 0)
        elif s.startswith('## '):
            doc.add_heading(s[3:], 1)
            if s[3:].startswith(('Author Contributions', 'Statements')):
                in_refs_or_after = True
        elif s.startswith('### '):
            doc.add_heading(s[4:], 2)
        elif s.startswith('@AUTHORS'):
            p = doc.add_paragraph(); add_runs(p, s[9:]); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif s.startswith('@NOTE'):
            p = doc.add_paragraph(); r = p.add_run(s[6:]); r.italic = True; r.font.size = Pt(9)
        elif s.startswith('@KEYWORDS'):
            p = doc.add_paragraph(); r = p.add_run('Keywords: '); r.bold = True; p.add_run(s[10:])
        elif s.startswith('@TABLE'):
            add_table(doc, s.split()[1])
        elif s.startswith('@FIG'):
            add_fig(doc, s[5:])
        elif s.startswith('* '):
            p = doc.add_paragraph(style='List Bullet'); add_runs(p, s[2:])
            words += 0 if in_refs_or_after else len(s.split())
        elif re.match(r'^\d+\. ', s):
            p = doc.add_paragraph(style='List Number'); add_runs(p, re.sub(r'^\d+\. ', '', s))
            words += 0 if in_refs_or_after else len(s.split())
        else:
            p = doc.add_paragraph(); add_runs(p, s)
            p.paragraph_format.space_after = Pt(6)
            words += 0 if in_refs_or_after else len(s.split())
    return words


def add_references(doc):
    doc.add_heading('References', 1)
    refs = list(csv.DictReader(open(ROOT / 'references' / 'references.csv', encoding='utf-8')))
    cited = set((ROOT / 'manuscript' / 'cited_keys.txt').read_text().split()) if (ROOT / 'manuscript' / 'cited_keys.txt').exists() else None
    for r in refs:
        if cited is not None and r['key'] not in cited:
            continue
        p = doc.add_paragraph(r['entry'])
        p.paragraph_format.left_indent = Inches(.3)
        p.paragraph_format.first_line_indent = Inches(-.3)
        p.paragraph_format.space_after = Pt(3)
        for run in p.runs:
            run.font.size = Pt(9.5)


if __name__ == '__main__':
    main()
