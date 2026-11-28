"""Build the academic report DOCX from the versioned Markdown source.

Install optional dependencies with: python -m pip install -r requirements-report.txt.
"""
import re
import sys
from pathlib import Path
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
source = ROOT/'reports/final_report.md'
destination = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'outputs/Итоговый_отчёт_MVTec_AD.docx'
doc = Document()
section = doc.sections[0]
section.page_width, section.page_height = Cm(21), Cm(29.7)
section.top_margin, section.bottom_margin = Cm(2), Cm(2)
section.left_margin, section.right_margin = Cm(3), Cm(1.5)
for name in ['Normal', 'Title', 'Heading 1', 'Heading 2', 'Heading 3']:
    style = doc.styles[name]
    style.font.name = 'Times New Roman'
    style.font.size = Pt(14)
    style.font.color.rgb = RGBColor(0,0,0)
    fonts=style.element.get_or_add_rPr().get_or_add_rFonts()
    for key in list(fonts.attrib):
        if 'Theme' in key:
            del fonts.attrib[key]
    for key in ['ascii','hAnsi','eastAsia','cs']:
        fonts.set(qn('w:'+key),'Times New Roman')
doc.styles['Title'].font.size = Pt(20)
doc.styles['Normal'].paragraph_format.line_spacing = 1.5
doc.styles['Normal'].paragraph_format.first_line_indent = Cm(1.25)
doc.styles['Normal'].paragraph_format.space_after = Pt(5)
for name in ['Heading 1', 'Heading 2', 'Heading 3']:
    doc.styles[name].paragraph_format.first_line_indent = Cm(0)
    doc.styles[name].paragraph_format.space_before = Pt(8)
    doc.styles[name].paragraph_format.space_after = Pt(8)
    doc.styles[name].paragraph_format.keep_with_next = True
footer = section.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
field = OxmlElement('w:fldSimple'); field.set(qn('w:instr'), 'PAGE')
footer._p.append(field)

def plain(text):
    return re.sub(r'`([^`]+)`', r'\1', text)

def table(rows):
    rows = [r for r in rows if not re.fullmatch(r'[\s|:\-]+',r)]
    cells = [[v.strip() for v in r.strip().strip('|').split('|')] for r in rows]
    t = doc.add_table(rows=0, cols=len(cells[0]))
    t.autofit = False
    width = 16.5 / len(cells[0])
    for column in t.columns:
        column.width = Cm(width)
    borders = OxmlElement('w:tblBorders')
    for edge in ['top','left','bottom','right','insideH','insideV']:
        e=OxmlElement('w:'+edge); e.set(qn('w:val'),'single'); e.set(qn('w:sz'),'4'); e.set(qn('w:color'),'D9D9D9'); borders.append(e)
    t._tbl.tblPr.append(borders)
    for index,values in enumerate(cells):
        row=t.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        if index==0:
            row._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for column_index,(cell,value) in enumerate(zip(row.cells,values)):
            cell.width=Cm(width)
            p=cell.paragraphs[0]; p.paragraph_format.first_line_indent=Cm(0)
            p.paragraph_format.line_spacing=1; p.paragraph_format.space_after=Pt(4); p.paragraph_format.space_before=Pt(4)
            p.alignment=WD_ALIGN_PARAGRAPH.LEFT if column_index==0 else WD_ALIGN_PARAGRAPH.CENTER
            if index==0:
                p.paragraph_format.keep_with_next=True
            run=p.add_run(plain(value)); run.font.size=Pt(10.5); run.bold=index==0
            if index==0:
                shade=OxmlElement('w:shd'); shade.set(qn('w:fill'),'EEEEEE'); cell._tc.get_or_add_tcPr().append(shade)
    spacer=doc.add_paragraph()
    spacer.paragraph_format.line_spacing=Pt(3)
    spacer.paragraph_format.space_after=Pt(0)

lines=source.read_text(encoding='utf-8').splitlines()
i=0; in_code=False; pending=[]; breaks=0
while i<len(lines):
    line=lines[i]; i+=1
    if line.startswith('```'):
        in_code=not in_code; continue
    if in_code:
        p=doc.add_paragraph(); p.paragraph_format.first_line_indent=Cm(0); p.paragraph_format.line_spacing=1
        p.paragraph_format.space_after=Pt(3)
        run=p.add_run(line); run.font.name='Courier New'; run.font.size=Pt(8)
        continue
    if not line.strip():
        continue
    if line=='<!-- pagebreak -->':
        if breaks==0:
            doc.add_page_break()
        breaks+=1
        continue
    if line.startswith('|'):
        rows=[line]
        while i<len(lines) and lines[i].startswith('|'):
            rows.append(lines[i]); i+=1
        table(rows); continue
    match=re.fullmatch(r'!\[(.*)\]\((.*)\)',line)
    if match:
        caption,path=match.groups()
        p=doc.add_paragraph(); p.paragraph_format.first_line_indent=Cm(0); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next=True
        inline=p.add_run().add_picture(str((source.parent/path).resolve()),width=Cm(16.3))
        inline._inline.docPr.set('descr',caption)
        p=doc.add_paragraph(caption); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent=Cm(0); p.paragraph_format.line_spacing=1
        for run in p.runs: run.font.size=Pt(11)
        continue
    if line.startswith('# '):
        p=doc.add_paragraph(line[2:],style='Title'); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    elif line.startswith('### '): doc.add_heading(line[4:],level=2)
    elif line.startswith('## '): doc.add_heading(line[3:],level=1)
    else:
        p=doc.add_paragraph(plain(line)); p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
        if line.startswith('Таблица '):
            p.paragraph_format.keep_with_next=True
            p.paragraph_format.first_line_indent=Cm(0)
doc.core_properties.title='Поиск и локализация промышленных дефектов'
doc.core_properties.author='Даудов, Сазанович, Башмаков'
for element in [doc.styles.element, doc.element]:
    for border in list(element.iter(qn('w:pBdr'))):
        border.getparent().remove(border)
destination.parent.mkdir(parents=True,exist_ok=True)
doc.save(destination)
print(destination)
