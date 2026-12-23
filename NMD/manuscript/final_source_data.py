"""Build the Source Data workbook of a final main figure (the file uploaded to the journal).

Usage: python -m NMD.manuscript.final_source_data Fig1
Writes manuscript/figures_final/source_data/<Fig>.xlsx.

Each plotting script records exactly what it draws (points, curves, bands and the
numbers printed on the panel) with `figstyle.attach_data`; `figstyle.save` writes
those tables next to the panel PDF in source_data/panels/. This module joins them
in panel order, adds the counts shown in schematic panels, and puts a "Contents"
sheet first. Rebuild the panels before running this, so data and figure match.
"""

import sys

import pandas as pd
from openpyxl.utils import get_column_letter

from NMD.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, VAL_CHRS
from NMD.manuscript.figstyle import FINAL_DIR, panel_data_path


def _fig1a_dataset_counts() -> pd.DataFrame:
    """Fig. 1a Dataset box: SNV/indel counts per set (training, validation = chr1+chr17, test)."""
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
                         "Indels": int((mask & ~snv).sum())})
    table = pd.DataFrame(rows)
    totals = table.groupby("Set", as_index=False)[["SNVs", "Indels"]].sum().assign(Dataset="Shown in panel (sum)")
    table = pd.concat([table, totals], ignore_index=True)
    order = {"Training": 0, "Validation": 1, "Test": 2}
    return table.sort_values(["Set", "Dataset"], key=lambda c: c.map(order) if c.name == "Set" else c)


def _fig2bc_library_counts() -> dict[str, pd.DataFrame]:
    """Fig. 2b and 2c: PTCs per DMS library as sequenced, before filtering."""
    from NMD.manuscript.PE.dms_schematics import library_counts

    counts = library_counts()
    b = pd.DataFrame([
        {"Library": "Penultimate exon rule", "PTCs sequenced": counts["pe_total"], "Genes": counts["pe_genes"],
         "Exon lengths": None},
        {"Library": "Long exon rule", "PTCs sequenced": counts["le_total"], "Genes": 1,
         "Exon lengths": counts["le_lengths"]},
        {"Library": "Start proximal rule", "PTCs sequenced": counts["sp_total"], "Genes": counts["sp_genes"],
         "Exon lengths": None},
    ])
    c = pd.DataFrame([{"Minigene": gene, "PTCs sequenced (n)": n}
                      for gene, n in sorted(counts["pe_per_gene"].items())])
    return {"2b": b, "2c": c}


def _fig3a_library_counts() -> dict[str, pd.DataFrame]:
    """Fig. 3a: PTCs per exon length in the BRCA1 long-exon library as sequenced (n = 981).
    All ten exon lengths were sequenced by Oxford Nanopore (ONT_tbl.csv). The 2,000-nt library was
    excluded before analysis (no analysis index in ONT_tbl.csv, absent from LE.csv), so n = 981
    covers the other nine."""
    from NMD.config import RAW_DATA_DIR

    raw = pd.read_csv(RAW_DATA_DIR / "DMS" / "LE.csv")
    ont = pd.read_csv(RAW_DATA_DIR / "DMS" / "ONT_tbl.csv")
    counts = raw["exon_length"].str.replace("bps", "").astype(int).value_counts().sort_index()
    excluded = int(ont["exon_length"].eq("2000bps").sum())
    table = pd.DataFrame({"Exon length (nt)": counts.index, "PTCs sequenced": counts.to_numpy(),
                          "Library": "BRCA1 minigene, Oxford Nanopore"})
    table = pd.concat([table, pd.DataFrame([
        {"Exon length (nt)": 2000, "PTCs sequenced": excluded,
         "Library": "BRCA1 minigene, Oxford Nanopore; excluded from analysis (n = 981 covers the other nine)"},
        {"Exon length (nt)": "Shown in panel (n)", "PTCs sequenced": int(counts.sum()),
         "Library": "Nine analysed exon lengths"},
    ])], ignore_index=True).sort_values("Exon length (nt)", key=lambda s: pd.to_numeric(s, errors="coerce"),
                                        na_position="last", kind="stable", ignore_index=True)
    return {"3a": table}


def _fig4a_library_counts() -> dict[str, pd.DataFrame]:
    """Fig. 4a: PTCs and genes in the start-proximal library as sequenced (wild-type rows excluded)."""
    from NMD.manuscript.PE.dms_schematics import library_counts

    counts = library_counts()
    return {"4a": pd.DataFrame([{"Library": "Start proximal rule (BRCA1 minigene)",
                                 "PTCs sequenced": counts["sp_total"], "Genes": counts["sp_genes"]}])}


def _fig5a_library_counts() -> dict[str, pd.DataFrame]:
    """Fig. 5a: PTC variants in the BRCA1 reinitiation library as sequenced (the wild-type row is not a PTC
    and is not counted, as in 2b and 4a)."""
    raw = pd.read_csv(RAW_DATA_DIR / "DMS" / "BRCA1_SPR.csv", usecols=["WT", "stop_type"])
    wild_type = int((raw["WT"] == True).sum())  # noqa: E712
    counts = raw["stop_type"].value_counts()
    return {"5a": pd.DataFrame([{
        "Library": "Reinitiation (BRCA1 minigene)", "PTC variants sequenced": len(raw) - wild_type, "UGA": counts.get("UGA", 0), "UAA": counts.get("UAA", 0),
        "UAG": counts.get("UAG", 0)}])}


# Panel order per figure: a schematic builder, or the name of a panel's recorded data
CONTENTS = {
    "Fig1": [lambda: {"1a": _fig1a_dataset_counts()}, "b", "c", "def", "g"],
    "Fig2": [_fig2bc_library_counts, "de", "f", "g"],
    "Fig3": [_fig3a_library_counts, "b", "c", "d", "e", "f", "g"],
    "Fig4": [_fig4a_library_counts, "b", "c", "d", "e", "f", "g", "h"],
    "Fig5": [_fig5a_library_counts, "b", "c", "d", "e", "g", "h"],  # 5f blots: Fig5f_uncropped_blots.pdf
    "Fig6": ["a", "b", "c", "d", "e", "f", "g", "h"],
    "FigE1": ["a", "b", "c"],
    "FigE2": ["a", "d", "g", "j", "k", "l", "m", "n", "o"],  # a, d, g carry the sheets of a-c, d-f, g-i
    "FigE3": ["a", "b", "c", "d"],
    "FigE4": list("abcdefghijklm"),
    "FigE5": list("abcdefgh"),
    "FigE6": list("abc"),
    "FigE7": list("abcdefgh"),
    "FigE8": list("abcdefghi"),
    "FigE9": list("abcdef"),
    "FigE10": list("abcde"),
}


def _panel_sheets(figure: str, panel: str) -> dict[str, pd.DataFrame]:
    path = panel_data_path(figure, panel)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: rebuild panel {figure}{panel} first")
    return pd.read_excel(path, sheet_name=None)


def build(figure: str) -> dict[str, pd.DataFrame]:
    sheets = {}
    for item in CONTENTS[figure]:
        sheets.update(item() if callable(item) else _panel_sheets(figure, item))
    return sheets


def main(figure: str):
    sheets = build(figure)
    contents = pd.DataFrame([{"Sheet": name, "Rows": len(table), "Columns": ", ".join(map(str, table.columns))}
                             for name, table in sheets.items()])
    out = FINAL_DIR / "source_data" / f"{figure}.xlsx"
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        contents.to_excel(writer, sheet_name="Contents", index=False)
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            for i, column in enumerate(table.columns, start=1):
                sheet.column_dimensions[get_column_letter(i)].width = min(max(12, len(str(column)) + 2), 45)
        writer.sheets["Contents"].column_dimensions["A"].width = 22
        writer.sheets["Contents"].column_dimensions["C"].width = 120
    for row in contents.itertuples():
        print(f"{row.Sheet}: {row.Rows} rows")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
