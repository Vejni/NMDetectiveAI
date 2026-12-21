"""Assemble a main figure from final-size panel PDFs and run journal checks.

Usage:
    python -m NMD.manuscript.assemble Fig1          # assemble + check
    python -m NMD.manuscript.assemble Fig1 --check  # check existing FigN.pdf only

Layout file: manuscript/figures_final/layouts/<fig>.yaml
    figure: Fig1
    width_mm: 180
    height_mm: 172
    max_height_mm: 185        # 185 (<300-word legend), 210 (<150), 225 (<50)
    allowed_images: 1         # bitmaps allowed (e.g. a logo or blot), each >= 300 ppi
    panels:
      - name: a               # panel file panels/<Fig><name>.pdf (or `file:`)
        x: 0                  # top-left position in mm
        y: 0
        w: 180                # box size in mm; the PDF must match within 2 %
        h: 60
        letters: [[a, 0, 0]]  # panel letters, position relative to the box (mm)

Panels are placed by translation only (no scaling). Panel letters are Arial
Bold 8 pt, drawn with reportlab and embedded.
"""

import io
import re
import subprocess
import sys
from pathlib import Path

import pymupdf
from pypdf import PageObject, PdfReader, PdfWriter, Transformation
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from NMD.manuscript.figstyle import FINAL_DIR, load_layout

PT_PER_MM = 72 / 25.4
LETTER_PT = 8
LETTER_FONT = "Arial-BoldMT"
LETTER_TTF = Path.home() / ".fonts" / "Arialbd.TTF"
SIZE_TOLERANCE = 0.02
MIN_TEXT_PT = 5.0
MAX_TEXT_PT = 7.0
MAX_FILE_MB = 50


def _panel_file(figure: str, entry: dict) -> Path:
    if "file" in entry:
        return FINAL_DIR / figure / entry["file"]
    return FINAL_DIR / figure / "panels" / f"{figure}{entry['name']}.pdf"


def _letters_overlay(layout: dict, width_pt: float, height_pt: float) -> PageObject:
    pdfmetrics.registerFont(TTFont(LETTER_FONT, str(LETTER_TTF)))
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=(width_pt, height_pt),
                        initialFontName=LETTER_FONT, initialFontSize=LETTER_PT)
    pdf.setFont(LETTER_FONT, LETTER_PT)
    for entry in layout["panels"]:
        for letter, dx, dy in entry.get("letters", []):
            x = (entry["x"] + dx) * PT_PER_MM
            top = height_pt - (entry["y"] + dy) * PT_PER_MM
            pdf.drawString(x, top - 0.72 * LETTER_PT, letter)
    pdf.save()
    buffer.seek(0)
    return PdfReader(buffer).pages[0]


def assemble(figure: str) -> Path:
    """Place every panel of a figure on one page and add panel letters."""
    layout = load_layout(figure)
    width_pt = layout["width_mm"] * PT_PER_MM
    height_pt = layout["height_mm"] * PT_PER_MM
    page = PageObject.create_blank_page(width=width_pt, height=height_pt)

    errors = []
    for entry in layout["panels"]:
        path = _panel_file(figure, entry)
        panel = PdfReader(path).pages[0]
        box = panel.mediabox
        w_mm = float(box.width) / PT_PER_MM
        h_mm = float(box.height) / PT_PER_MM
        for got, want, dim in ((w_mm, entry["w"], "width"), (h_mm, entry["h"], "height")):
            if abs(got - want) > SIZE_TOLERANCE * want:
                errors.append(f"{path.name}: {dim} {got:.1f} mm, layout box {want} mm")
        tx = entry["x"] * PT_PER_MM - float(box.left)
        ty = height_pt - entry["y"] * PT_PER_MM - float(box.height) - float(box.bottom)
        page.merge_transformed_page(panel, Transformation().translate(tx, ty))
    if errors:
        raise SystemExit("Panel size mismatch:\n  " + "\n  ".join(errors))

    page.merge_page(_letters_overlay(layout, width_pt, height_pt))
    writer = PdfWriter()
    writer.add_page(page)
    writer.compress_identical_objects()
    out = FINAL_DIR / figure / f"{figure}.pdf"
    with open(out, "wb") as handle:
        writer.write(handle)
    return out


def check(figure: str, path: Path | None = None) -> bool:
    """Run the automatic journal checks on an assembled figure; print a report."""
    layout = load_layout(figure)
    path = path or FINAL_DIR / figure / f"{figure}.pdf"
    ok = True

    def report(passed: bool, message: str):
        nonlocal ok
        ok &= passed
        print(f"  [{'OK' if passed else 'FAIL'}] {message}")

    print(f"Checks for {path}")
    doc = pymupdf.open(path)
    page = doc[0]
    w_mm, h_mm = page.rect.width / PT_PER_MM, page.rect.height / PT_PER_MM
    report(abs(page.rect.width - 510.2) < 3, f"width {w_mm:.1f} mm ({page.rect.width:.0f} pt)")
    report(h_mm <= layout["max_height_mm"] + 0.1, f"height {h_mm:.1f} mm (max {layout['max_height_mm']})")
    report(w_mm <= 210 and h_mm <= 297, "fits A4")

    fonts = subprocess.run(["pdffonts", str(path)], capture_output=True, text=True).stdout
    rows = [line.split() for line in fonts.splitlines()[2:] if line.strip()]
    names = sorted({row[0].split("+")[-1] for row in rows})
    bad_fonts = [n for n in names if not re.search(r"Arial|Helvetica", n)]
    not_embedded = [row[0] for row in rows if "no" in row[-5:-3]]
    report(not bad_fonts, f"fonts Arial/Helvetica only: {names}")
    report(not not_embedded, f"all fonts embedded{': missing ' + str(not_embedded) if not_embedded else ''}")

    images = subprocess.run(["pdfimages", "-list", str(path)], capture_output=True, text=True).stdout
    image_rows = [line.split() for line in images.splitlines()[2:] if line.strip()]
    image_rows = [row for row in image_rows if row[2] == "image"]
    low_ppi = [row for row in image_rows if min(float(row[12]), float(row[13])) < 300]
    allowed = layout.get("allowed_images", 0)
    report(len(image_rows) <= allowed, f"bitmaps: {len(image_rows)} (allowed {allowed})")
    report(not low_ppi, f"bitmaps >= 300 ppi{': ' + str([(r[3], r[4], r[12]) for r in low_ppi]) if low_ppi else ''}")

    letters = {letter for entry in layout["panels"] for letter, *_ in entry.get("letters", [])}
    spans = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                text = span["text"].strip()
                if not text:
                    continue
                if text in letters and abs(span["size"] - LETTER_PT) < 0.05:
                    continue
                spans.append((round(span["size"], 2), text))
    sizes = [size for size, _ in spans]
    small = sorted({(s, t) for s, t in spans if s < MIN_TEXT_PT - 0.01})
    large = sorted({(s, t) for s, t in spans if s > MAX_TEXT_PT + 0.01})
    report(not small, f"smallest text {min(sizes):.2f} pt{': ' + str(small[:12]) if small else ''}")
    report(not large, f"largest text {max(sizes):.2f} pt{': ' + str(large[:12]) if large else ''}")

    size_mb = path.stat().st_size / 1e6
    report(size_mb <= MAX_FILE_MB, f"file size {size_mb:.2f} MB")

    preview = path.with_suffix(".png")
    page.get_pixmap(dpi=200).save(preview)
    print(f"  preview: {preview}")
    return ok


def main():
    figure = sys.argv[1]
    if "--check" not in sys.argv:
        out = assemble(figure)
        print(f"Wrote {out}")
    sys.exit(0 if check(figure) else 1)


if __name__ == "__main__":
    main()
