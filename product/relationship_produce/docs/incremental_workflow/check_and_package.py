"""Check rendered content and package only the document deliverables."""
from pathlib import Path
import hashlib
import json
import re
import zipfile

import pymupdf
from docx import Document

root = Path(__file__).resolve().parent
pdf = pymupdf.open(root / '增量维护流程说明.pdf')
doc = Document(root / '增量维护流程说明.docx')


def normalise(text):
    return re.sub(r'\s+', '', text).replace('\u00ad', '').replace('\u200b', '')


pdf_text = normalise(''.join(page.get_text() for page in pdf))
missing = []
paragraphs = list(doc.paragraphs)
for table in doc.tables:
    for row in table.rows:
        for cell in row.cells:
            paragraphs.extend(cell.paragraphs)
for p in paragraphs:
    text = normalise(p.text)
    if text and text not in pdf_text:
        missing.append(p.text)

outside = []
for n, page in enumerate(pdf, start=1):
    for block in page.get_text('dict')['blocks']:
        box = pymupdf.Rect(block['bbox'])
        if not (page.rect + (-1, -1, 1, 1)).contains(box):
            outside.append({'page': n, 'bbox': list(box)})
    page.get_pixmap(matrix=pymupdf.Matrix(0.9, 0.9)).save(root / f'preview_{n:02d}.png')

manifest = json.loads((root / 'source_manifest.json').read_text())
changed_sources = [name for name, digest in manifest['sha256'].items()
                   if hashlib.sha256((root.parents[1] / name).read_bytes()).hexdigest() != digest]
images = sum(len(page.get_image_info()) for page in pdf)
report = {'pages': len(pdf), 'figure_instances': images, 'missing_docx_text_in_pdf': missing,
          'outside_page_blocks': outside, 'changed_source_files': changed_sources,
          'status': 'PASS' if not (missing or outside or changed_sources) and images == 5 and len(pdf) == 10 else 'FAIL'}
(root / 'document_check.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
print(json.dumps(report, ensure_ascii=False, indent=2))
if report['status'] != 'PASS':
    raise SystemExit(1)

files = [root / ('增量维护流程说明.' + ext) for ext in ['md', 'docx', 'pdf']]
files += [root / name for name in ['build_document.py', 'check_and_package.py',
                                  'source_manifest.json', 'document_check.json']]
files += sorted((root / 'figures').glob('*'))
archive = root / '增量维护流程说明_完整包.zip'
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for path in files:
        z.write(path, str(path.relative_to(root)))
    z.writestr('SHA256SUMS.txt', '\n'.join(
        hashlib.sha256(p.read_bytes()).hexdigest() + '  ' + str(p.relative_to(root)) for p in files) + '\n')
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
print(archive.resolve())
