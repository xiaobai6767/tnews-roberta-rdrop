"""Fill the template's literal '共 X 页' footer using the exported PDF."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from pypdf import PdfReader


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text)


def main(docx_path: str, pdf_path: str) -> None:
    docx_path = Path(docx_path)
    pdf_path = Path(pdf_path)
    reader = PdfReader(str(pdf_path))
    total = len(reader.pages)
    body_start = None
    for i, page in enumerate(reader.pages):
        text = normalize(page.extract_text() or "")
        if "小组成员及任务分配说明" in text and "第1页" in text:
            body_start = i
            break
    if body_start is None:
        body_start = 3
    body_pages = total - body_start
    doc = Document(str(docx_path))
    changed = 0
    for section in doc.sections:
        for node in section.footer._element.iter(qn("w:t")):
            if node.text is not None and node.text.strip() == "X":
                node.text = f" {body_pages} "
                changed += 1
    doc.save(str(docx_path))
    print(f"total_pages={total} body_pages={body_pages} footer_changed={changed}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
