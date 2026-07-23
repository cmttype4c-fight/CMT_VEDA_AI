"""
Reads raw text out of the supported document types.
Each loader returns a list of (text_block, unit_label) tuples so we can
keep track of *where* inside the file a chunk came from (page / slide / para).
"""

import os


def load_pdf(filepath: str):
    from pypdf import PdfReader

    reader = PdfReader(filepath)
    blocks = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            blocks.append((text, f"page {i}"))
    return blocks


def load_docx(filepath: str):
    import docx

    doc = docx.Document(filepath)
    blocks = []
    buffer = []
    for para in doc.paragraphs:
        t = para.text.strip()
        if t:
            buffer.append(t)
        if len(buffer) >= 12:  # group paragraphs into a readable block
            blocks.append((" ".join(buffer), "section"))
            buffer = []
    if buffer:
        blocks.append((" ".join(buffer), "section"))

    # also pull any tables in the docx
    for ti, table in enumerate(doc.tables, start=1):
        rows_text = []
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            rows_text.append(" | ".join(cells))
        if rows_text:
            blocks.append(("\n".join(rows_text), f"table {ti}"))

    return blocks


def load_txt(filepath: str):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().strip()
    return [(text, "full text")] if text else []


def load_pptx(filepath: str):
    from pptx import Presentation

    prs = Presentation(filepath)
    blocks = []
    for i, slide in enumerate(prs.slides, start=1):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                t = shape.text_frame.text.strip()
                if t:
                    texts.append(t)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells]
                    texts.append(" | ".join(cells))
        if texts:
            blocks.append(("\n".join(texts), f"slide {i}"))
    return blocks


LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_txt,
    ".md": load_txt,
    ".pptx": load_pptx,
}


def load_file(filepath: str):
    """Returns list of (text, unit_label). Empty list if unsupported/empty."""
    ext = os.path.splitext(filepath)[1].lower()
    loader = LOADERS.get(ext)
    if loader is None:
        return []
    try:
        return loader(filepath)
    except Exception as e:
        print(f"  [warn] could not read {os.path.basename(filepath)}: {e}")
        return []
