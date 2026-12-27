"""按杨肖迪硕士论文版式排版研究初稿：封面、中英摘要、目录、正文、参考文献、附录。"""
from pathlib import Path
import re
import json
import csv
from docx import Document
from docx.shared import Cm, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


EASIA = '宋体'
HEAD_EASIA = '黑体'


def set_font(run, name, size, bold=False, eastasia=EASIA):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn('w:ascii'), name)
    rFonts.set(qn('w:hAnsi'), name)
    rFonts.set(qn('w:eastAsia'), eastasia)
    rFonts.set(qn('w:cs'), eastasia)


def para_format(p, first_indent=Cm(0.74), line=1.5, space_after=Pt(6), space_before=Pt(0), align=None):
    pf = p.paragraph_format
    pf.first_line_indent = first_indent
    pf.line_spacing = line
    pf.space_after = space_after
    pf.space_before = space_before
    if align is not None:
        p.alignment = align


def page_field(paragraph):
    run = paragraph.add_run()
    f1 = OxmlElement('w:fldChar'); f1.set(qn('w:fldCharType'), 'begin')
    it = OxmlElement('w:instrText'); it.set(qn('xml:space'), 'preserve'); it.text = 'PAGE'
    f2 = OxmlElement('w:fldChar'); f2.set(qn('w:fldCharType'), 'end')
    run._r.append(f1); run._r.append(it); run._r.append(f2)


def build():
    text = Path('docs/thesis.md').read_text(encoding='utf8')
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.5)
    sec.bottom_margin = Cm(2.3)
    sec.left_margin = Cm(2.8)
    sec.right_margin = Cm(2.5)
    sec.header_distance = Cm(1.2)
    sec.footer_distance = Cm(1.2)
    sec.different_first_page_header_footer = True

    normal = doc.styles['Normal']
    normal.font.name = 'Times New Roman'
    normal.font.size = Pt(12)
    rPr = normal.element.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn('w:ascii'), 'Times New Roman')
    rFonts.set(qn('w:hAnsi'), 'Times New Roman')
    rFonts.set(qn('w:eastAsia'), EASIA)
    rFonts.set(qn('w:cs'), EASIA)
    npf = normal.paragraph_format
    npf.line_spacing = 1.5
    npf.space_after = Pt(6)
    npf.first_line_indent = Cm(0.74)

    # ---------------- 封面 ----------------
    cover = doc.add_paragraph()
    cover.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cover.paragraph_format.space_before = Pt(160)
    r = cover.add_run('成都大学'); set_font(r, EASIA, 22, bold=True); r.font.bold = True

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(20)
    r = p.add_run('工程型硕士学位论文'); set_font(r, EASIA, 16, bold=True)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(72)
    r = p.add_run('基于马氏归一化重构残差与 GPD 尾部校准的'); set_font(r, EASIA, 16)
    r2 = p.add_run('\n网络异常检测与离线回放系统'); set_font(r2, EASIA, 16)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(56)
    r = p.add_run('Mahalanobis-Normalized Reconstruction Residuals with GPD Calibration'); set_font(r, 'Times New Roman', 13)
    p2 = doc.add_paragraph(); p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_before = Pt(4)
    r = p2.add_run('for Network Anomaly Detection and Offline Replay'); set_font(r, 'Times New Roman', 13)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(72)
    r = p.add_run('作者：何辉'); set_font(r, EASIA, 13)
    p2 = doc.add_paragraph(); p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p2.add_run('专业：物联网工程'); set_font(r, EASIA, 13)
    p3 = doc.add_paragraph(); p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p3.add_run('导师：______'); set_font(r, EASIA, 13)
    p4 = doc.add_paragraph(); p4.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p4.add_run('答辩日期：______'); set_font(r, EASIA, 13)
    p5 = doc.add_paragraph(); p5.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p5.add_run('校址：成都市______'); set_font(r, EASIA, 13)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(104)
    r = p.add_run('学校代码：______'); set_font(r, EASIA, 10.5)
    p2 = doc.add_paragraph(); p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p2.add_run('密级：公开'); set_font(r, EASIA, 10.5)
    p3 = doc.add_paragraph(); p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p3.add_run('分类号：______'); set_font(r, EASIA, 10.5)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(64)
    r = p.add_run('研究初稿｜非学校学位论文定稿，未进行查重、盲审或投稿'); set_font(r, EASIA, 10.5)

    doc.add_page_break()

    # ---------------- 摘要（从 docs/thesis.md 解析，避免硬编码过期文案） ----------------
    def _md_between(src: str, start: str, end: str) -> list[str]:
        lines = src.splitlines()
        out, on = [], False
        for ln in lines:
            if ln.strip() == start:
                on = True
                continue
            if on and ln.strip() == end:
                break
            if on and ln.strip():
                out.append(ln.strip())
        return out

    doc.add_heading('摘要', level=1).alignment = WD_ALIGN_PARAGRAPH.CENTER
    abs_cn = _md_between(text, '# 摘要', '# Abstract')
    for line in abs_cn:
        if line.startswith('**关键词'):
            p = doc.add_paragraph(); para_format(p, first_indent=None, line=1.5)
            r = p.add_run(line.replace('**', '')); set_font(r, EASIA, 10.5)
        else:
            p = doc.add_paragraph(line)
            para_format(p, first_indent=Cm(0.74), line=1.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    doc.add_page_break()

    doc.add_heading('Abstract', level=1).alignment = WD_ALIGN_PARAGRAPH.CENTER
    abs_en = _md_between(text, '# Abstract', '# 目录')
    for line in abs_en:
        if line.startswith('**Keywords'):
            p = doc.add_paragraph(); para_format(p, first_indent=None, line=1.5)
            r = p.add_run(line.replace('**', '')); set_font(r, 'Times New Roman', 10.5)
        else:
            p = doc.add_paragraph(line)
            para_format(p, first_indent=Cm(0.74), line=1.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    doc.add_page_break()

    # ---------------- 目录 ----------------
    doc.add_heading('目　录', level=1).alignment = WD_ALIGN_PARAGRAPH.CENTER
    toc_lines = [
        ('第一章', '绪论'),
        ('第二章', '相关理论与方法基础'),
        ('第三章', '数据审计、划分与评价协议'),
        ('第四章', '马氏归一化重构残差与 GPD 校准方法'),
        ('第五章', '离线回放工作流与系统实现'),
        ('第六章', '实验分析、机制诊断、局限与结论'),
        ('参考文献', ''),
        ('附录A', '复现入口与文件索引'),
        ('附录B', '研究阶段验收与未完成事项'),
    ]
    for num, title in toc_lines:
        p = doc.add_paragraph(); para_format(p, first_indent=None, line=1.5, space_after=Pt(10))
        r = p.add_run(f'{num}　{title}')
        set_font(r, EASIA, 12)
    doc.add_page_break()

    # ---------------- 正文 ----------------
    current = None
    lines = text.splitlines()
    i = 0
    # Every figure now lives in docs/thesis.md as a markdown image pointing at
    # results/route_a, so it is inserted exactly where the text places it. The
    # legacy results/cic set (ROC/PR, V1 timelines) is no longer pulled in here:
    # its captions and content belong to the retired V1 line, not to route A.
    image_sets = {}

    def picture(filename, caption, source=None):
        # Resolve a markdown image path relative to docs/ first (route-A figures
        # live in results/route_a), then fall back to the legacy results/cic set.
        candidates = ([Path('docs') / source] if source else []) + [Path('results/cic') / filename]
        path = next((c for c in candidates if c.exists()), None)
        if path is None:
            return
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(6)
        p.add_run().add_picture(str(path), width=Cm(14.8))
        cp = doc.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.space_after = Pt(10)
        r = cp.add_run(caption); set_font(r, EASIA, 9, bold=True)

    def flush_images_for(current_chapter):
        for key, items in image_sets.items():
            if current and key in current:
                for name, cap in items:
                    picture(name, cap)

    while i < len(lines):
        line = lines[i].strip(); i += 1
        if not line:
            continue
        if line.startswith('# ') and not re.match(r'# (第\d章|参考文献|附录)', line):
            continue
        if line.startswith('```mermaid'):
            i += 1
            while i < len(lines) and not lines[i].strip().startswith('```'):
                i += 1
            i += 1
            picture('architecture.png', '图5-1  系统数据与控制流程（逻辑示意）')
            continue
        if line.startswith('```'):
            i += 1
            while i < len(lines) and not lines[i].strip().startswith('```'):
                i += 1
            i += 1
            continue
        if re.match(r'# (第\d章|参考文献|附录)', line):
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(24)
            p.paragraph_format.space_after = Pt(12)
            p.paragraph_format.keep_with_next = True
            title = line[2:].strip()
            p.style = doc.styles['Heading 1']
            r = p.add_run(title); set_font(r, HEAD_EASIA, 16, bold=True)
            current = title
            flush_images_for(title)
            continue
        if re.match(r'## \d+\.', line):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(18)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            title = line[3:].strip()
            p.style = doc.styles['Heading 2']
            r = p.add_run(title); set_font(r, HEAD_EASIA, 14, bold=True)
            continue
        if line.startswith('|'):
            rows = [line]
            while i < len(lines) and lines[i].strip().startswith('|'):
                rows.append(lines[i].strip()); i += 1
            rows = [[c.strip().replace('**', '').replace('`', '') for c in r.strip('|').split('|')] for r in rows]
            rows = [r for r in rows if not all(re.fullmatch(r'[:\- ]+', c) for c in r)]
            n = max(map(len, rows))
            table = doc.add_table(rows=0, cols=n)
            table.style = 'Table Grid'
            table.autofit = False
            for ri, row in enumerate(rows):
                cells = table.add_row().cells
                trPr = table.rows[-1]._tr.get_or_add_trPr()
                trPr.append(OxmlElement('w:cantSplit'))
                if ri == 0:
                    trPr.append(OxmlElement('w:tblHeader'))
                for j, c in enumerate(cells):
                    c.width = Cm(15.7 / n)
                    c.text = row[j] if j < len(row) else ''
                    for pp in c.paragraphs:
                        pp.paragraph_format.space_after = Pt(2)
                        pp.paragraph_format.line_spacing = 1.1
                        for rr in pp.runs:
                            set_font(rr, EASIA, 8 if n > 6 else 9, bold=(ri == 0))
            p = doc.add_paragraph(); para_format(p, first_indent=None, line=1.5)
            continue
        image = re.fullmatch(r'!\[([^]]*)\]\(([^)]*)\)', line)
        if image:
            picture(Path(image[2]).name, image[1], image[2]); continue
        line = re.sub(r'!\[[^]]*\]\([^)]*\)', '', line)
        line = re.sub(r'\[([^]]+)\]\([^)]*\)', r'\1', line).replace('**', '').replace('`', '')
        if not line:
            continue
        p = doc.add_paragraph(line)
        para_format(p, line=1.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        if not line.startswith(('- ', '[', '图', '表')):
            p.paragraph_format.first_line_indent = Cm(0.74)
    flush_images_for(current)
    # ---------------- 参考文献 ----------------
    refs_started = False
    for line in text.splitlines():
        if line.strip().startswith('# 参考文献'):
            refs_started = True
            continue
        if refs_started and line.strip().startswith('#'):
            break
        if refs_started and line.strip():
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = Cm(-0.74)
            p.paragraph_format.left_indent = Cm(0.74)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.space_after = Pt(6)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            r = p.add_run(line.strip()); set_font(r, EASIA, 12)

    # ---------------- 附录 ----------------
    in_app = False
    for line in text.splitlines():
        if line.strip().startswith('# 附录A'):
            in_app = True
            continue
        if in_app and line.strip().startswith('# 参考文献'):
            continue
        if in_app and line.strip().startswith('# ') and not line.strip().startswith('# 附录'):
            break
        if in_app and line.strip():
            p = doc.add_paragraph(line.strip())
            para_format(p, line=1.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY)

    # ---------------- 页眉页脚 ----------------
    header = sec.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = hp.add_run('成都大学　|　网络异常检测系统研究初稿'); set_font(r, EASIA, 10.5)
    for rr in hp.runs:
        set_font(rr, EASIA, 10.5)
    footer = sec.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run('第 '); set_font(r, EASIA, 9)
    page_field(fp)
    set_font(fp.runs[-1], EASIA, 9)
    r = fp.add_run(' 页'); set_font(r, EASIA, 9)

    out = Path('deliverables'); out.mkdir(exist_ok=True)
    doc.save(out / '硕士论文研究初稿_何辉.docx')
    check = Document(out / '硕士论文研究初稿_何辉.docx')
    report = dict(
        paragraphs=len(check.paragraphs),
        tables=len(check.tables),
        images=len(check.inline_shapes),
        source_characters=len(text),
        chapter_headings=[p.text for p in check.paragraphs if p.style and p.style.name == 'Heading 1'],
        section_headings=[p.text for p in check.paragraphs if p.style and p.style.name == 'Heading 2'],
    )
    (out / 'document_check.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(report)


if __name__ == '__main__':
    build()
