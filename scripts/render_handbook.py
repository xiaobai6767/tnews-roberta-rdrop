"""Render the defense handbook Markdown to a polished PDF via Pandoc + Edge."""

from __future__ import annotations

import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "docs" / "答辩速备手册.md"
HTML = ROOT / "docs" / "答辩速备手册.html"
PDF = ROOT / "report" / "答辩速备手册.pdf"

CSS = r"""
@page { size: A4; margin: 17mm 16mm 18mm 16mm; }
html { background: #f8f4ec; }
body { font-family: "Microsoft YaHei","PingFang SC",sans-serif; font-size: 10.3pt;
       line-height: 1.72; color: #1f2d2a; max-width: none; margin: 0; padding: 0; }
h1 { font-size: 24pt; color: #173f3a; margin: 0 0 7pt; letter-spacing: -0.5pt;
     border-bottom: 2px solid #c39448; padding-bottom: 8pt; }
h2 { font-size: 15.5pt; color: #173f3a; margin: 19pt 0 7pt; padding: 5pt 0 3pt;
     border-bottom: 1px solid #d9cdbb; page-break-after: avoid; }
h3 { font-size: 12pt; color: #2b6a5f; margin: 15pt 0 5pt; page-break-after: avoid; }
p { margin: 0 0 6pt; text-align: justify; orphans: 3; widows: 3; }
blockquote { margin: 8pt 0 12pt; padding: 9pt 14pt; border-left: 4px solid #c39448;
             background: #f1e8d8; border-radius: 3px; color: #3d514d; }
blockquote p { margin: 0; }
ul, ol { margin: 4pt 0 8pt 0; padding-left: 21pt; }
li { margin-bottom: 3pt; }
strong { color: #173f3a; }
code { font-family: Consolas, "Microsoft YaHei", monospace; font-size: 9pt;
       background: #efe8db; padding: 0 3pt; border-radius: 2px; }
pre { background: #173f3a; color: #f4ead9; padding: 9pt 12pt; border-radius: 5px;
      font-size: 8.8pt; line-height: 1.5; white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: transparent; color: inherit; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 11pt; font-size: 9pt; line-height: 1.5; }
th { background: #173f3a !important; color: #fff9ed !important; font-weight: bold; padding: 5pt 6pt; text-align: left; }
td { padding: 4pt 6pt; border-bottom: 1px solid #ddd4c5; vertical-align: top; }
tr:nth-child(even) td { background: #f5f0e6; }
input[type=checkbox] { accent-color: #2b6a5f; }
h2, h3 { page-break-after: avoid; }
table, blockquote { page-break-inside: avoid; }
a { color: #2b6a5f; text-decoration: none; }
hr { border: 0; border-top: 1px solid #d9cdbb; margin: 16pt 0; }
"""


def main():
    fragment = subprocess.check_output(
        ["pandoc", str(MD), "--from=gfm", "--to=html5"], cwd=str(ROOT)
    ).decode("utf-8")
    html = (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        "<title>头条智分类 · 答辩速备手册</title><style>" + CSS + "</style></head><body>"
        + fragment + "</body></html>"
    )
    HTML.write_text(html, encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1000, "height": 1300})
        page.goto(HTML.as_uri(), wait_until="load")
        page.pdf(
            path=str(PDF), format="A4", print_background=True,
            margin={"top": "17mm", "bottom": "18mm", "left": "16mm", "right": "16mm"},
            display_header_footer=True,
            header_template="<div></div>",
            footer_template=(
                "<div style='width:100%;font-family:Microsoft YaHei;font-size:8px;color:#76817c;"
                "text-align:center;'>头条智分类 · 答辩速备手册　　<span class='pageNumber'></span> / <span class='totalPages'></span></div>"
            ),
        )
        print("written", PDF)
        browser.close()


if __name__ == "__main__":
    main()
