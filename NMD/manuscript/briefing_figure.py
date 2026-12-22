"""Research Briefing figure: Fig. 1a and Fig. 2d of the paper, unaltered, on a 115 x 85 mm page.

The two final panels are placed as vectors (Fig. 2d cropped from the Fig2de panel file) and scaled
by the same factor so the paper's 180 mm width fits the Briefing's 115 mm. Panel letters are added
at 8 pt and relettered a, b to match the Briefing legend.

    python -m NMD.manuscript.briefing_figure
"""

import pymupdf

from NMD.manuscript.assemble import LETTER_PT, LETTER_TTF, PT_PER_MM
from NMD.manuscript.figstyle import FINAL_DIR

WIDTH_MM, HEIGHT_MM = 115, 85
SOURCE_WIDTH_MM = 180          # paper figure width; both panels keep their positions within it
GAP_MM = 2.5                   # paper-scale gap between the panels (Fig. 1 uses 2.4)
OUT_DIR = FINAL_DIR / "Briefing"

# (letter, panel file, clip in panel mm (x0, y0, x1, y1) or None, x offset in paper mm)
PANELS = [
    ("a", FINAL_DIR / "Fig1" / "panels" / "Fig1a.pdf", None, 4.0),
    ("b", FINAL_DIR / "Fig2" / "panels" / "Fig2de.pdf", (0, 0, 180, 39), 0.0),  # d only: e starts at 39 mm
]


def main():
    scale = WIDTH_MM / SOURCE_WIDTH_MM
    heights = []
    for _, path, clip, _ in PANELS:
        with pymupdf.open(path) as src:
            rect = src[0].rect
        heights.append((clip[3] - clip[1]) if clip else rect.height / PT_PER_MM)
    block_mm = (sum(heights) + GAP_MM * (len(PANELS) - 1)) * scale
    top_mm = (HEIGHT_MM - block_mm) / 2

    out = pymupdf.open()
    page = out.new_page(width=WIDTH_MM * PT_PER_MM, height=HEIGHT_MM * PT_PER_MM)
    page.insert_font(fontname="ArialBold", fontfile=str(LETTER_TTF))
    y_mm = top_mm
    for (letter, path, clip, x_off), h in zip(PANELS, heights):
        with pymupdf.open(path) as src:
            src_rect = src[0].rect
            clip_rect = pymupdf.Rect(*(v * PT_PER_MM for v in clip)) if clip else src_rect
            w = clip_rect.width / PT_PER_MM
            target = pymupdf.Rect(x_off * scale, y_mm, (x_off + w) * scale, y_mm + h * scale) * PT_PER_MM
            page.show_pdf_page(target, src, 0, clip=clip_rect, keep_proportion=True)
        page.insert_text((0, y_mm * PT_PER_MM + 0.72 * LETTER_PT), letter,
                         fontname="ArialBold", fontsize=LETTER_PT)
        y_mm += (h + GAP_MM) * scale

    OUT_DIR.mkdir(exist_ok=True)
    out.save(OUT_DIR / "Briefing_Fig1.pdf", garbage=4, deflate=True)
    page.get_pixmap(dpi=600).save(OUT_DIR / "Briefing_Fig1.png")
    print(f"scale {scale:.3f}: 6 pt text -> {6 * scale:.1f} pt; panels {block_mm:.1f} of {HEIGHT_MM} mm high")


if __name__ == "__main__":
    main()
