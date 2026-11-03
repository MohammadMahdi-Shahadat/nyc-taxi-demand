"""ساخت PDF گزارش فارسی از فایل Markdown.

reports/<phase>/<phase>.md  →  reports/<phase>/build/<phase>.html  →  reports/<phase>.pdf

Markdown با کتابخانه‌ی `markdown` به HTML تبدیل می‌شود، قالب راست‌به‌چپ با فونت Vazirmatn
(reports/assets/fonts) اعمال می‌شود و Chromium (از طریق playwright) آن را به PDF چاپ می‌کند.

اجرا:  python -m src.build_report phase1
نیاز:  pip install markdown playwright && playwright install chromium
"""

import base64
import re
import sys
from pathlib import Path

import markdown

from src.config import ROOT

CSS = """
@font-face { font-family: 'Vazirmatn'; src: url(data:font/woff2;base64,__FONT__) format('woff2'); }
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
html { direction: rtl; }
body { font-family: 'Vazirmatn', 'Tahoma', sans-serif; font-size: 10.5pt; line-height: 1.9; color: #222;
       text-align: justify; }
h1 { font-size: 20pt; margin: 0 0 4pt 0; }
h2 { font-size: 14.5pt; margin-top: 20pt; border-bottom: 1.5px solid #888; padding-bottom: 3pt; page-break-after: avoid; }
h3 { font-size: 12pt; margin-top: 14pt; page-break-after: avoid; }
p { margin: 5pt 0; }
ul, ol { padding-right: 20pt; padding-left: 0; }
li { margin: 2pt 0; }
code, pre { font-family: 'DejaVu Sans Mono', monospace; font-size: 9pt; direction: ltr; }
pre { background: #f4f4f4; padding: 6pt; border-radius: 4px; white-space: pre-wrap; text-align: left; }
code { background: #f4f4f4; padding: 0 3px; border-radius: 3px; }
table { border-collapse: collapse; margin: 8pt auto; font-size: 9.2pt; page-break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 3pt 7pt; }
th { background: #eaeaea; }
td.num, th.num { direction: ltr; text-align: right; }
img { max-width: 100%; display: block; margin: 8pt auto 2pt auto; page-break-inside: avoid; }
.caption { font-size: 9.2pt; color: #444; text-align: center; margin: 0 0 12pt 0; }
.meta { color: #555; font-size: 10pt; margin-bottom: 14pt; }
.ltr { direction: ltr; display: inline-block; }
.pagebreak { page-break-before: always; }
"""


def build(phase: str) -> Path:
    src_md = ROOT / "reports" / phase / f"{phase}.md"
    out_dir = ROOT / "reports" / phase / "build"
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / f"{phase}.html"
    pdf_path = ROOT / "reports" / f"{phase}.pdf"

    text = src_md.read_text(encoding="utf-8")
    # تصاویر به صورت base64 داخل HTML می‌روند تا فایل خودکفا باشد
    def embed(m):
        alt, rel = m.group(1), m.group(2)
        p = (src_md.parent / rel).resolve()
        data = base64.b64encode(p.read_bytes()).decode()
        return f'<img src="data:image/png;base64,{data}" alt="{alt}"><div class="caption">{alt}</div>'
    text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", embed, text)

    body = markdown.markdown(text, extensions=["tables", "fenced_code", "attr_list", "md_in_html"])
    font = base64.b64encode((ROOT / "reports" / "assets" / "fonts" / "Vazirmatn.woff2").read_bytes()).decode()
    html = f'<!doctype html><html lang="fa" dir="rtl"><head><meta charset="utf-8"><style>{CSS.replace('__FONT__', font)}</style></head><body>{body}</body></html>'
    html_path.write_text(html, encoding="utf-8")

    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(html_path.as_uri())
        page.wait_for_timeout(500)
        page.pdf(path=str(pdf_path), format="A4", print_background=True,
                 display_header_footer=True,
                 header_template="<div></div>",
                 footer_template='<div style="font-size:8pt;width:100%;text-align:center;font-family:sans-serif">'
                                 '<span class="pageNumber"></span> / <span class="totalPages"></span></div>',
                 margin={"top": "18mm", "bottom": "18mm", "left": "16mm", "right": "16mm"})
        browser.close()
    return pdf_path


if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "phase1"
    print("ساخته شد:", build(phase))
