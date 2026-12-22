"""Fig. 5f: western blot of cells transfected with the wild-type reporter or the library.

The blot strips are cropped from the uncropped scans (manuscript/Westerns/Uncropped_*.pdf)
at their native pixel resolution and embedded unresampled; lane labels, protein labels and
molecular-weight markers are vector text. Crop boxes reproduce the submitted panel (located
by cross-correlation of the submitted crops against the uncropped scans).

Also writes the Source Data PDF of the uncropped scans with the crop boxes marked.
"""

import numpy as np
import pymupdf
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from loguru import logger

from NMD.config import PROJ_ROOT
from NMD.manuscript import figstyle

WESTERN_DIR = PROJ_ROOT / "manuscript" / "Westerns"
LANES = ["WT\nrep. 1", "WT\nrep. 2", "Library\nrep. 1", "Library\nrep. 2"]

# name: (scan file, crop box (x0, y0, x1, y1) in native pixels, marker row in native pixels, label)
BLOTS = {
    "alpha-tag": ("Uncropped_brca1.pdf", (15, 329, 693, 439), 378.9, "46 kDa", "\u03b1-tag"),
    "actin": ("Uncropped_actin.pdf", (8, 325, 475, 374), 358.9, "42 kDa", "Actin"),
}
BLOT_WIDTH_MM = 39.4  # 467 px (actin strip) / 39.4 mm = 301 ppi; every strip is >= 300 ppi


def load_scan(filename: str) -> np.ndarray:
    """Native RGB pixels of the single image embedded in a scan PDF."""
    doc = pymupdf.open(WESTERN_DIR / filename)
    xref = doc[0].get_images()[0][0]
    pix = pymupdf.Pixmap(doc, xref)
    if pix.n - pix.alpha != 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]


def plot_western():
    fig = plt.figure(figsize=figstyle.panel_size("Fig5", "f"))
    figstyle.apply()
    width_mm, height_mm = (s / figstyle.MM for s in figstyle.panel_size("Fig5", "f"))

    strips = {}
    for key, (filename, (x0, y0, x1, y1), marker_y, _, _) in BLOTS.items():
        strips[key] = (load_scan(filename)[y0:y1, x0:x1], (marker_y - y0) / (y1 - y0))
    heights = {k: BLOT_WIDTH_MM * s.shape[0] / s.shape[1] for k, (s, _) in strips.items()}

    left = 8.0                       # protein labels
    top = 5.5                        # lane labels
    gap = 1.5
    total = top + heights["alpha-tag"] + gap + heights["actin"]
    y = (height_mm - total) / 2 + top  # centre vertically; y measured from the top

    def axes_mm(x, y_top, w, h):
        return fig.add_axes([x / width_mm, 1 - (y_top + h) / height_mm, w / width_mm, h / height_mm])

    for key in ("alpha-tag", "actin"):
        strip, marker_frac = strips[key]
        h = heights[key]
        ax = axes_mm(left, y, BLOT_WIDTH_MM, h)
        ax.imshow(strip, interpolation="none", aspect="auto")
        ax.set_axis_off()
        label, name = BLOTS[key][3], BLOTS[key][4]
        y_mark = y + marker_frac * h
        fig.add_artist(plt.Line2D([(left + BLOT_WIDTH_MM + 0.5) / width_mm, (left + BLOT_WIDTH_MM + 2.0) / width_mm],
                                  [1 - y_mark / height_mm] * 2, color="black", linewidth=0.5))
        fig.text((left + BLOT_WIDTH_MM + 2.5) / width_mm, 1 - y_mark / height_mm, label,
                 ha="left", va="center", fontsize=figstyle.SMALL_PT)
        fig.text((left - 1.0) / width_mm, 1 - (y + h / 2) / height_mm, name,
                 ha="right", va="center", fontsize=figstyle.SMALL_PT)
        if key == "alpha-tag":
            for i, lane in enumerate(LANES):
                fig.text((left + BLOT_WIDTH_MM * (i + 0.5) / len(LANES)) / width_mm, 1 - (y - 0.6) / height_mm,
                         lane, ha="center", va="bottom", fontsize=figstyle.SMALL_PT, linespacing=1.0)
        y += h + gap
    return fig


def write_uncropped_source(out_path):
    """Uncropped scans with the cropped regions boxed and the markers labelled (Source Data)."""
    figstyle.apply()
    fig, axes = plt.subplots(1, 2, figsize=(180 * figstyle.MM, 120 * figstyle.MM), layout="constrained")
    for ax, (key, (filename, (x0, y0, x1, y1), marker_y, label, name)) in zip(axes, BLOTS.items()):
        scan = load_scan(filename)
        ax.imshow(scan, interpolation="none")
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="white",
                               linewidth=0.8, linestyle="--"))
        ax.annotate(f"{label}", xy=(scan.shape[1], marker_y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=figstyle.BASE_PT, annotation_clip=False)
        ax.plot([scan.shape[1] - 1, scan.shape[1] + 12], [marker_y] * 2, color="black", linewidth=0.6,
                clip_on=False)
        ax.set_title(f"{name}: uncropped scan ({filename}); dashed box, region shown in Fig. 5f",
                     fontsize=figstyle.BASE_PT)
        ax.set_axis_off()
    fig.savefig(out_path)
    plt.close(fig)


def main(figure_label: str | None = None, figure_number: str | None = None, regenerate: bool = False):
    fig = plot_western()
    pdf = figstyle.save(fig, "Fig5", "f")
    logger.success(f"Fig. 5f saved: {pdf}")
    out = figstyle.FINAL_DIR / "source_data" / "Fig5f_uncropped_blots.pdf"
    write_uncropped_source(out)
    logger.success(f"Uncropped blots saved: {out}")


if __name__ == "__main__":
    main()
