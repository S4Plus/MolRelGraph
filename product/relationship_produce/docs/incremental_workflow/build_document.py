"""Render the maintained Markdown explanation and code-grounded workflow figures."""
from pathlib import Path
import hashlib
import json
import re
from html import escape

import cairosvg
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
FIGS = ROOT / 'figures'
FIGS.mkdir(exist_ok=True)
BLUE, TEAL, ORANGE = '#245678', '#24766e', '#a96526'


class Figure:
    def __init__(self, height):
        self.height = height
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" viewBox="0 0 1000 {height}">',
                      '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 Z" fill="#526575"/></marker></defs>',
                      f'<rect width="1000" height="{height}" fill="white"/>']

    def text(self, x, y, text, size=22, color='#243746', bold=False):
        self.parts.append(f'<text x="{x}" y="{y}" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}">{escape(text)}</text>')

    def box(self, x, y, w, h, lines, color=BLUE):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="#f3f7f9" stroke="{color}" stroke-width="2"/>')
        center = y + h / 2
        for i, line in enumerate(lines):
            self.text(x + w / 2, center + (i - (len(lines) - 1) / 2) * 29 + 8, line, 23 if i == 0 else 20, color, i == 0)

    def arrow(self, x1, y1, x2, y2):
        self.parts.append(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="#526575" stroke-width="2.5" fill="none" marker-end="url(#arrow)"/>')

    def save(self, name):
        svg = ''.join(self.parts) + '</svg>'
        (FIGS / f'{name}.svg').write_text(svg, encoding='utf-8')
        cairosvg.svg2png(bytestring=svg.encode(), write_to=str(FIGS / f'{name}.png'), scale=2)
        cairosvg.svg2pdf(bytestring=svg.encode(), write_to=str(FIGS / f'{name}.pdf'))


f = Figure(385)
for x, lines in [(30, ['旧库 O', 'ID／结构／坐标']), (360, ['原始新批次 R', 'ID + SMILES + geometry']), (690, ['身份过滤', 'ID 去重与结构冲突检查'])]:
    f.box(x, 20, 280, 85, lines)
f.arrow(640, 62, 685, 62)
f.arrow(170, 105, 170, 134)
f.text(370, 141, '历史 ID 索引参与过滤', 20)
f.arrow(525, 135, 830, 135)
f.arrow(830, 105, 830, 158)
f.box(690, 163, 280, 82, ['新批次 N 预处理', '坐标／formula／ismiles'])
f.arrow(690, 205, 645, 205)
f.box(360, 163, 280, 82, ['先建新—新关系', '再补新—旧关系'], TEAL)
f.arrow(360, 205, 315, 205)
f.box(30, 163, 280, 82, ['增量包 Δ', '节点、关系、审计文件'], TEAL)
f.arrow(170, 245, 170, 285)
f.box(30, 290, 940, 65, ['检查完成后可选合并基线；不自动导入图数据库'], ORANGE)
f.save('01_overview')

f = Figure(350)
f.box(25, 22, 250, 75, ['读取一条记录', 'ID 与 SMILES'])
f.arrow(275, 59, 337, 59)
f.box(342, 22, 285, 75, ['ID 是否存在？', '先历史库，再本批记录'])
f.arrow(627, 59, 718, 59)
f.text(675, 45, '否', 20)
f.box(725, 22, 250, 75, ['接收为新记录', '写过滤后的 CSV'], TEAL)
f.arrow(485, 97, 485, 148)
f.text(507, 128, '是', 20)
f.box(342, 154, 285, 75, ['比较 canonical 结构', '同 ID 是否结构一致？'])
f.arrow(342, 191, 282, 191)
f.text(310, 175, '是', 20)
f.box(25, 154, 250, 75, ['跳过重复记录', '不覆盖旧属性'], TEAL)
f.arrow(627, 191, 718, 191)
f.text(675, 175, '否', 20)
f.box(725, 154, 250, 75, ['报错并停止', '冲突或无法确认一致'], ORANGE)
f.text(500, 282, '缺少 ID 直接报错；不同 ID 的相同结构仍保留', 24, BLUE, True)
f.text(500, 323, '这是 ID 去重，不是跨 ID 的全局结构合并', 22)
f.save('02_dedup')

f = Figure(325)
f.box(30, 30, 270, 95, ['旧库 O', '旧—旧关系保留'])
f.box(700, 30, 270, 95, ['新批次 N', '建立新—新关系'], TEAL)
f.arrow(690, 57, 310, 57)
f.text(500, 42, '相似度：新查询旧', 23)
f.arrow(310, 107, 690, 107)
f.arrow(690, 120, 310, 120)
f.text(500, 94, 'H 替换／包含：两个方向', 22)
f.arrow(165, 125, 350, 187)
f.arrow(835, 125, 650, 187)
f.box(275, 194, 450, 72, ['共享特征节点', '分子式／官能团／骨架'], TEAL)
f.text(500, 306, '模板反应仅批内生成；旧近邻不随增量全局刷新', 23, ORANGE)
f.save('03_scope')

f = Figure(345)
f.text(90, 38, '2D', 26, BLUE, True)
f.text(90, 193, '3D', 26, TEAL, True)
for y, color, sets in [(55, BLUE, [['新指纹查旧索引', 'ANN 候选 ≤1024'], ['精确 Tanimoto', '阈值与分数排序'], ['保留 Top-48', '跨批次有向近邻']]),
                       (210, TEAL, [['新 USR 查旧索引', 'ANN 候选 ≤32'], ['O3A + shape', '失败单独记录'], ['保留 Top-32', '跨批次有向近邻']])]:
    for x, lines in zip([30, 365, 700], sets):
        f.box(x, y, 270, 80, lines, color)
    f.arrow(300, y + 40, 357, y + 40)
    f.arrow(635, y + 40, 692, y + 40)
f.text(500, 170, '两个范围分别选 Top-K：新—新 与 新→旧', 24, ORANGE, True)
f.text(500, 327, '有向记录 → 无序端点归并 → 增量包 pair 视图', 23)
f.save('04_similarity')

f = Figure(315)
for x, lines, color in [(30, ['基线 B₀', '已有节点与关系'], BLUE), (365, ['检查增量包 Δ₁', '新增节点与关系'], TEAL), (700, ['合并得到 B₁', '节点去重／关系追加'], BLUE)]:
    f.box(x, 25, 270, 85, lines, color)
f.arrow(300, 67, 357, 67)
f.arrow(635, 67, 692, 67)
f.arrow(835, 110, 835, 160)
f.box(700, 166, 270, 83, ['处理下一批 R₂', '以 B₁ 作为旧库'], TEAL)
f.arrow(700, 207, 642, 207)
f.box(365, 166, 270, 83, ['得到下一增量 Δ₂', '覆盖与前批的跨批关系'], TEAL)
f.box(30, 166, 270, 83, ['索引失效登记', '归档旧 indexes'], ORANGE)
f.text(500, 293, '文件合并 ≠ 自动数据库入库；同一基线应串行维护', 23, ORANGE)
f.save('05_promotion')


def east_font(run, name='Noto Sans CJK SC'):
    run.font.name = name
    props = run._element.get_or_add_rPr()
    fonts = props.find(qn('w:rFonts'))
    if fonts is None:
        fonts = OxmlElement('w:rFonts')
        props.append(fonts)
    fonts.set(qn('w:eastAsia'), name)


doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.top_margin, sec.bottom_margin = Cm(1.7), Cm(1.6)
sec.left_margin = sec.right_margin = Cm(1.8)
normal = doc.styles['Normal']
normal.font.name = 'Noto Sans CJK SC'
normal.font.size = Pt(10)
normal.paragraph_format.line_spacing = 1.2
normal.paragraph_format.space_after = Pt(6)
normal._element.get_or_add_rPr().append(OxmlElement('w:rFonts'))
normal._element.rPr.rFonts.set(qn('w:eastAsia'), 'Noto Sans CJK SC')
for name, size in [('Title', 22), ('Heading 1', 17), ('Heading 2', 12)]:
    s = doc.styles[name]
    s.font.name = 'Noto Sans CJK SC'
    s.font.size = Pt(size)
    s.font.color.rgb = RGBColor.from_string('245678')
    s.paragraph_format.space_before = Pt(8)
    s.paragraph_format.space_after = Pt(8)

header = sec.header.paragraphs[0]
r = header.add_run('RELATIONSHIP PRODUCE  /  批量增量维护')
east_font(r)
r.font.size = Pt(8)
r.font.color.rgb = RGBColor.from_string('607080')
footer = sec.footer.paragraphs[0]
footer.alignment = 2
r = footer.add_run('代码快照 2026-09-22  |  ')
east_font(r)
r.font.size = Pt(8)
field = OxmlElement('w:fldSimple')
field.set(qn('w:instr'), 'PAGE')
footer._p.append(field)

lines = (ROOT / '增量维护流程说明.md').read_text(encoding='utf-8').splitlines()
i = 0
while i < len(lines):
    line = lines[i]
    if not line.strip():
        i += 1
        continue
    if line == '<!-- page -->':
        doc.add_page_break()
    elif line.startswith('!['):
        m = re.fullmatch(r'!\[(.*?)\]\((.*?)\)', line)
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(3)
        p.add_run().add_picture(str(ROOT / m.group(2)), width=Cm(17.25))
        p = doc.add_paragraph(m.group(1))
        p.alignment = 1
        for r in p.runs:
            east_font(r)
            r.font.size = Pt(9)
    elif line.startswith('|'):
        rows = []
        while i < len(lines) and lines[i].startswith('|'):
            cells = [x.strip() for x in lines[i].strip('|').split('|')]
            if not all(re.fullmatch(r'[-: ]+', c) for c in cells):
                rows.append(cells)
            i += 1
        table = doc.add_table(rows=0, cols=len(rows[0]))
        table.style = 'Table Grid'
        table.autofit = False
        widths = [5.3, 12.1] if len(rows[0]) == 2 else [4.0, 6.5, 6.9]
        for col, width in zip(table.columns, widths):
            col.width = Cm(width)
        for ri, row in enumerate(rows):
            cells = table.add_row().cells
            trpr = table.rows[-1]._tr.get_or_add_trPr()
            trpr.append(OxmlElement('w:cantSplit'))
            if ri == 0:
                trpr.append(OxmlElement('w:tblHeader'))
            for ci, value in enumerate(row):
                cells[ci].width = Cm(widths[ci])
                cells[ci].text = value
                if ri == 0:
                    shade = OxmlElement('w:shd')
                    shade.set(qn('w:fill'), 'E5EFF3')
                    cells[ci]._tc.get_or_add_tcPr().append(shade)
                for p in cells[ci].paragraphs:
                    p.paragraph_format.space_after = Pt(3)
                    p.paragraph_format.space_before = Pt(3)
                    for r in p.runs:
                        east_font(r)
                        r.font.size = Pt(9)
                        r.bold = ri == 0
        doc.add_paragraph().paragraph_format.space_after = Pt(0)
        continue
    elif line.startswith('```'):
        i += 1
        while i < len(lines) and not lines[i].startswith('```'):
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.keep_with_next = True
            r = p.add_run(lines[i])
            r.font.name = 'DejaVu Sans Mono'
            r.font.size = Pt(8)
            i += 1
        p.paragraph_format.keep_with_next = False
        doc.add_paragraph().paragraph_format.space_after = Pt(0)
    elif line.startswith('# '):
        doc.add_paragraph(line[2:], 'Title')
    elif line.startswith('## '):
        doc.add_heading(line[3:], 1)
    elif line.startswith('### '):
        doc.add_heading(line[4:], 2)
    else:
        p = doc.add_paragraph(line)
        for r in p.runs:
            east_font(r)
    i += 1

doc.save(ROOT / '增量维护流程说明.docx')
sources = ['cli.py', 'pipeline.py', 'baseline_merge.py', 'io_utils.py',
           'chemistry_utils.py', 'relationships.py', 'bulk_incremental.py',
           'edge_generators/substructure_indexed.py', 'edge_generators/similarity_2d.py',
           'edge_generators/similarity_3d.py', 'edge_generators/similarity_pair_views.py',
           'config.large.json']
manifest = {name: hashlib.sha256((REPO / name).read_bytes()).hexdigest() for name in sources}
(ROOT / 'source_manifest.json').write_text(json.dumps({'date': '2026-09-22', 'sha256': manifest}, indent=2), encoding='utf-8')
print('Created 5 SVG/PNG/PDF figures, DOCX, and source manifest.')
