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


def _fig2_window(sheet: pd.DataFrame) -> pd.DataFrame:
    """Fig. 2d-e rows inside the plotted window (200 nt upstream to 100 nt downstream of the junction)."""
    junction = sheet["penultimate_junction"].iloc[0]
    keep = sheet["ptc_position"].between(junction - 200, junction + 100)
    return sheet[keep].drop(columns=["prediction_b"]).assign(
        prediction_b_refit=sheet.loc[keep, "prediction_b"])


def fig2() -> dict[str, pd.DataFrame]:
    from NMD.config import MANUSCRIPT_TABLES_DIR
    from NMD.manuscript.PE.dms_schematics import library_counts

    src = SRC / "Fig2"
    counts = library_counts()
    analysed = counts["analysed"]
    libraries = pd.DataFrame([
        {"Library": "Penultimate exon", "PTCs sequenced": counts["pe_total"], "PTCs analysed": analysed["pe_total"],
         "Genes": counts["pe_genes"], "Exon lengths": None},
        {"Library": "Long exon (BRCA1)", "PTCs sequenced": counts["le_total"], "PTCs analysed": analysed["le_total"],
         "Genes": 1, "Exon lengths": counts["le_lengths"]},
        {"Library": "Start proximal", "PTCs sequenced": counts["sp_total"], "PTCs analysed": analysed["sp_total"],
         "Genes": f'{counts["sp_genes"]} sequenced, {analysed["sp_genes"]} analysed', "Exon lengths": None},
    ])
    minigenes = pd.DataFrame([{"Minigene": gene, "PTCs sequenced": n, "PTCs analysed": analysed["pe_per_gene"][gene]}
                              for gene, n in sorted(counts["pe_per_gene"].items())])
    de = pd.read_excel(src / "Fig2de.xlsx", sheet_name=None)
    fits = pd.read_csv(MANUSCRIPT_TABLES_DIR / "penultimate_exon_fits.csv")
    g = pd.read_excel(src / "Fig2g.xlsx", sheet_name=None)
    band = g["ci_bounds"].rename(columns={"lower_ci": "percentile_2.5", "upper_ci": "percentile_97.5"})
    curves = pd.concat([g[f"{gene}_curve"].assign(gene=gene) for gene in ("PTEN", "TP53", "BRCA2")])
    params = fits[fits.gene_name.isin(["PTEN", "TP53", "BRCA2"])][
        ["gene_name", "transcript_id", "a", "d", "c", "c_absolute", "b", "r2", "x_min", "x_max"]
    ].rename(columns={"a": "MAX", "d": "MIN", "c": "I_scaled", "c_absolute": "I_nt", "b": "ER"})
    return {
        "Fig2b": libraries,
        "Fig2c": minigenes,
        "Fig2d": _fig2_window(de["Panel_A_BRCA1"]),
        "Fig2e": _fig2_window(de["Panel_B_ATP7A"]),
        "Fig2f": fits[["gene_name", "transcript_id", "r2"]],
        "Fig2g_band": band,
        "Fig2g_curves": curves[["gene", "position", "prediction"]],
        "Fig2g_parameters": params,
    }


BUILDERS = {"Fig1": fig1, "Fig2": fig2}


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
