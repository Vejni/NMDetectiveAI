"""Combine plotting-only panel source data into one workbook per main figure."""

from pathlib import Path

import pandas as pd

from NMD.config import MANUSCRIPT_FIGURES_DIR


SOURCE_FILES = {
    "Fig1": ("Fig1b.csv", "Fig1c.csv", "Fig1def.xlsx", "Fig1g.csv"),
    "Fig2": ("Fig2de.xlsx", "Fig2f.xlsx", "Fig2g.xlsx"),
    "Fig3": ("Fig3b.xlsx", "Fig3c.csv", "Fig3d.csv", "Fig3e.csv", "Fig3f.csv", "Fig3g.xlsx"),
    "Fig4": ("Fig4b.csv", "Fig4c.csv", "Fig4d.csv", "Fig4e.csv", "Fig4f.csv", "Fig4g.csv", "Fig4h.csv"),
    "Fig5": ("Fig5b.csv", "Fig5c.csv", "Fig5d.csv", "Fig5e.csv", "Fig5g.csv", "Fig5h.csv", "Fig5i.csv"),
    "Fig6": ("Fig6a.csv", "Fig6b.xlsx", "Fig6c.xlsx", "Fig6d.xlsx", "Fig6e.csv", "Fig6f.csv", "Fig6g.csv", "Fig6h.csv"),
}


def _sheet_name(panel: str, name: str) -> str:
    """Return an Excel-safe panel-prefixed sheet name."""
    return f"{panel}_{name}"[:31]


def combine_figure_source_data(figure: str) -> Path:
    """Write one workbook containing all plotting data for a main figure."""
    source_dir = MANUSCRIPT_FIGURES_DIR / "source_data" / figure
    output_path = source_dir / f"{figure}.xlsx"

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for filename in SOURCE_FILES[figure]:
            path = source_dir / filename
            panel = path.stem
            if path.suffix == ".csv":
                pd.read_csv(path).to_excel(writer, sheet_name=panel, index=False)
                continue
            for sheet, table in pd.read_excel(path, sheet_name=None).items():
                table.to_excel(writer, sheet_name=_sheet_name(panel, sheet), index=False)
    return output_path


def main() -> None:
    """Write compact plotting-only source-data workbooks for all main figures."""
    for figure in SOURCE_FILES:
        output_path = combine_figure_source_data(figure)
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()