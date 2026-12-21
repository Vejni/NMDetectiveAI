"""Build one Source Data workbook per final main figure (one sheet per panel).

Usage: python -m NMD.manuscript.final_source_data Fig1
Writes manuscript/figures_final/source_data/<Fig>.xlsx from the panel source
data in manuscript/figures/source_data/<Fig>/ (plotted values only).
"""

import sys

import pandas as pd

from NMD.config import MANUSCRIPT_FIGURES_DIR, PROCESSED_DATA_DIR, VAL_CHRS
from NMD.manuscript.figstyle import FINAL_DIR

SRC = MANUSCRIPT_FIGURES_DIR / "source_data"


def _fig1_dataset_counts() -> pd.DataFrame:
    """Fig. 1a: SNV/indel counts per set (training, validation = chr1+chr17, test)."""
    rows = []
    for source, name in [("somatic_TCGA", "TCGA somatic"), ("germline_TCGA", "TCGA germline"), ("GTEx", "GTEx")]:
        data = pd.read_csv(PROCESSED_DATA_DIR / "PTC" / f"{source}.csv")
        snv = (data.Ref.astype(str).str.len() == 1) & (data.Alt.astype(str).str.len() == 1) \
            & (data.Ref != "-") & (data.Alt != "-")
        if source == "GTEx":
            sets = pd.Series("Test", index=data.index)
        else:
            sets = data.chr.isin(VAL_CHRS).map({True: "Validation", False: "Training"})
        for set_name in sets.unique():
            mask = sets == set_name
            rows.append({"Set": set_name, "Dataset": name, "SNVs": int((mask & snv).sum()),
                         "Indels": int((mask & ~snv).sum()), "Total": int(mask.sum())})
    table = pd.DataFrame(rows)
    order = {"Training": 0, "Validation": 1, "Test": 2}
    return table.sort_values(["Set", "Dataset"], key=lambda c: c.map(order) if c.name == "Set" else c)


def fig1() -> dict[str, pd.DataFrame]:
    src = SRC / "Fig1"
    def_sheets = pd.read_excel(src / "Fig1def.xlsx", sheet_name=None)
    fig1c = pd.read_csv(src / "Fig1c.csv")
    fig1c["Dataset"] = fig1c["Dataset"].str.replace("\n", " ")
    return {
        "Fig1a": _fig1_dataset_counts(),
        "Fig1b": pd.read_csv(src / "Fig1b.csv"),
        "Fig1c": fig1c,
        "Fig1d": def_sheets["Panel_A_Split_Half"],
        "Fig1e": def_sheets["Panel_B_Somatic_Germline"],
        "Fig1f": def_sheets["Panel_C_Somatic_GTEx"],
        "Fig1g": pd.read_csv(src / "Fig1g.csv"),
    }


BUILDERS = {"Fig1": fig1}


def main(figure: str):
    out_dir = FINAL_DIR / "source_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{figure}.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for sheet, table in BUILDERS[figure]().items():
            table.to_excel(writer, sheet_name=sheet, index=False)
            print(f"{sheet}: {len(table)} rows, columns {list(table.columns)}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
