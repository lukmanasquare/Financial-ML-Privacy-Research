"""Build docs: expand @INCLUDE lines in docs/appendix_src.md -> docs/technical_appendix.md,
and convert selected Markdown documents in docs/ to .docx (simple converter: headings,
paragraphs, bullets, numbered items, pipe tables, **bold**/*italic*)."""
import re
from pathlib import Path

from docx import Document
from docx.shared import Pt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'


def expand():
    out = []
    for line in (DOCS / 'appendix_src.md').read_text(encoding='utf-8').splitlines():
        if line.startswith('@INCLUDE '):
            out.append((ROOT / line.split(maxsplit=1)[1].strip()).read_text(encoding='utf-8').rstrip())
        else:
            out.append(line)
    (DOCS / 'technical_appendix.md').write_text('\n'.join(out) + '\n', encoding='utf-8')


def runs(p, text, size=None):
    text = re.sub(r'`([^`]+)`', r'\1', text)
    for part in re.split(r'(\*\*[^*]+\*\*|\*[^*\s][^*]*\*)', text):
        if not part:
            continue
        if part.startswith('**'):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith('*') and len(part) > 2:
            r = p.add_run(part[1:-1]); r.italic = True
        else:
            r = p.add_run(part)
        if size:
            r.font.size = Pt(size)


def md_to_docx(src, dst):
    doc = Document()
    doc.styles['Normal'].font.name = 'Times New Roman'
    doc.styles['Normal'].font.size = Pt(11)
    lines = src.read_text(encoding='utf-8').splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].rstrip()
        if s.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                cells = [c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-{3,}:?', c) for c in cells if c):
                    rows.append(cells)
                i += 1
            t = doc.add_table(rows=0, cols=max(len(r) for r in rows))
            t.style = 'Light Grid Accent 1'
            for ri, r in enumerate(rows):
                cells = t.add_row().cells
                for j, v in enumerate(r):
                    cells[j].text = ''
                    runs(cells[j].paragraphs[0], v if ri else f'**{v}**' if v else v, 8)
            doc.add_paragraph()
            continue
        m = re.match(r'^(#{1,4}) (.*)', s)
        if m:
            doc.add_heading(m.group(2), len(m.group(1)) - 1 if len(m.group(1)) > 1 else 0)
        elif re.match(r'^\s*[-*] ', s):
            runs(doc.add_paragraph(style='List Bullet 2' if s.startswith('  ') else 'List Bullet'), re.sub(r'^\s*[-*] ', '', s))
        elif re.match(r'^\d+\. ', s):
            runs(doc.add_paragraph(style='List Number'), re.sub(r'^\d+\. ', '', s))
        elif s.startswith('> '):
            p = doc.add_paragraph(); runs(p, s[2:]); p.paragraph_format.left_indent = Pt(18)
        elif s and s != '---':
            runs(doc.add_paragraph(), s)
        i += 1
    doc.save(dst)


if __name__ == '__main__':
    expand()
    for name in ['technical_appendix', 'internal_reviews', 'RFE_section_1_7_research_summary', 'audit_report']:
        src = DOCS / f'{name}.md'
        if src.exists():
            md_to_docx(src, DOCS / f'{name}.docx')
            print('built', name)
