"""Rebuild the Supplementary Tables workbook (manuscript/Supplementary_Tables.xlsx) in place with clean cell types.

Why: the workbook carried S6-S10 from a copy of the generated
CSVs that had been opened in a spreadsheet using "." as the thousands separator. Values such as
"1.0192..." became 1.0192e16, values starting "0." stayed text, and gene symbols such as MARCH7
became dates. The digits lost that way cannot be repaired in place, so S6-S12 are rewritten here from
the generated CSVs in manuscript/tables/.

Sources
  Overview, S1-S5   the workbook itself, unchanged (it holds the latest S4/S5 and Overview text)
  S6, S7, S9, S10   manuscript/tables/Table S<N>.csv
  S8                manuscript/tables/Table S8.csv: start-proximal fits with the growth-rate cap of 15,
                    the version behind Extended Data Fig. 7b-d (118 / 5,269 / 7,561 genes per cluster)
  S11 (ClinVar)     manuscript/tables/Table S12.csv, PubMed Articles replaced by the recovered PMID lists
  S12 (primers)     manuscript/tables/Table S11.csv

PubMed Articles: the upstream ClinGen table (out/ClinVar/ClinGen_PTCs_NMDAI_aenmd.csv) already had PMID
lists turned into numbers ("16601866, 23764561" -> 1660186623764561). `recover_pubmed` restores each list
from the public ClinGen Evidence Repository export, accepting a list only when its PMIDs, concatenated in
some order, reproduce the stored number (same digit count, same 15 significant digits). Results go to
manuscript/tables/clinvar_pubmed_recovered.csv, which the build reads.

    python -m NMD.manuscript.supplementary.build_supplementary_tables [--erepo erepo.tsv]

erepo.tsv: https://erepo.clinicalgenome.org/evrepo/api/classifications/all?format=tabbed
"""

import argparse
import datetime
import itertools
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

from NMD.config import PROJ_ROOT

MANUSCRIPT = PROJ_ROOT / "manuscript"
WORKING_COPY = MANUSCRIPT / "Supplementary_Tables.xlsx"
TABLES = MANUSCRIPT / "tables"
OUTPUT = MANUSCRIPT / "Supplementary_Tables.building.xlsx"  # validated, then moved onto WORKING_COPY
PUBMED_RECOVERED = TABLES / "clinvar_pubmed_recovered.csv"
CLINVAR_CSV = TABLES / "Table S12.csv"

KEPT_SHEETS = ["Overview", "Table S1", "Table S2", "Table S3", "Table S4", "Table S5"]
REBUILT_SHEETS = {
    "Table S6": TABLES / "Table S6.csv",
    "Table S7": TABLES / "Table S7.csv",
    "Table S8": TABLES / "Table S8.csv",
    "Table S9": TABLES / "Table S9.csv",
    "Table S10": TABLES / "Table S10.csv",
    "Table S11": CLINVAR_CSV,
    "Table S12": TABLES / "Table S11.csv",
}
# Columns that hold identifiers or lists and stay text even when they look numeric.
TEXT_COLUMNS = {"CHROM", "PubMed Articles"}
NUMERIC_TEXT = re.compile(r"^\s*-?\d+(\.\d+)?([eE][-+]?\d+)?\s*$")


# ---------------------------------------------------------------- PubMed recovery

def _r15(x) -> str:
    return f"{float(x):.14e}"


def _matches15(digits: str, stored: str) -> bool:
    """`digits` equals the stored number at 15 significant digits (rounded or truncated)."""
    exponent = len(digits) - 1
    return _r15(digits) == _r15(stored) or _r15(f"{digits[:15]}e{exponent - 14}") == _r15(stored)


def _heads(pmids: list[str], need: int) -> set[tuple]:
    """Orderings of PMIDs long enough to fix the leading `need` digits."""
    out = set()

    def grow(prefix, left):
        if len("".join(prefix)) >= need or not left:
            out.add(tuple(prefix))
            return
        for p in set(left):
            rest = list(left)
            rest.remove(p)
            grow(prefix + [p], rest)

    grow([], list(pmids))
    return out


def _fitting_multisets(stored: str, pmids: list[str]) -> set[tuple]:
    length = Decimal(stored).adjusted() + 1
    found = set()
    for head in _heads(pmids, min(16, length)):
        head_digits = "".join(head)
        if len(head_digits) > length:
            continue
        rest = sorted((Counter(pmids) - Counter(head)).elements())
        for r in range(len(rest) + 1):
            for tail in set(itertools.combinations(rest, r)):
                digits = head_digits + "".join(tail)
                if len(digits) == length and _matches15(digits, stored):
                    found.add(tuple(sorted(head + tail)))
    return found


def recover_pubmed(clinvar: pd.DataFrame, erepo: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in clinvar.iterrows():
        stored = row["PubMed Articles"]
        recovered, status = None, ""
        if pd.isna(stored) or stored == "":
            status = "empty"
        elif float(stored) < 1e9:
            recovered, status = str(int(float(stored))), "single PMID, intact"
        else:
            lists = erepo.loc[erepo["Allele Registry Id"].eq(row["Allele Registry Id"]),
                              "PubMed Articles"].dropna().unique()
            status = "not in current ClinGen export" if len(lists) == 0 else "no exact match"
            for listed in lists:
                pmids = [p.strip() for p in listed.split(",") if p.strip()]
                if tuple(sorted(pmids)) in _fitting_multisets(stored, pmids):
                    recovered, status = listed, "recovered: same PMIDs as current ClinGen record"
                    break
            exact = float(stored) < 2 ** 53 and len(str(int(float(stored)))) == 16
            if recovered is None and len(lists) == 0 and exact:
                digits = str(int(float(stored)))  # exact integer; 16 digits of 7-8-digit PMIDs split only 8 + 8
                recovered, status = f"{digits[:8]}, {digits[8:]}", "recovered: exact value split 8 + 8 digits"
            if recovered is None and len(lists) == 1:
                recovered, status = lists[0], "NOT verified: current ClinGen record used"
        rows.append({"key": row["key"], "Allele Registry Id": row["Allele Registry Id"],
                     "stored value": stored, "PubMed Articles": recovered, "status": status})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- workbook

def _read_csv(path: Path) -> pd.DataFrame:
    # Only empty cells are missing: gene symbols such as "NA" stay text.
    return pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False,
                       dtype={c: str for c in TEXT_COLUMNS})


def _cell(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, str):
        return ILLEGAL_CHARACTERS_RE.sub("", value)  # control characters xlsx cannot store (one ClinGen summary)
    return value


def rebuilt_tables() -> dict[str, pd.DataFrame]:
    tables = {name: _read_csv(path) for name, path in REBUILT_SHEETS.items()}
    pubmed = pd.read_csv(PUBMED_RECOVERED, dtype=str, keep_default_na=False, na_values=[""])
    clinvar = tables["Table S11"]
    assert clinvar["key"].tolist() == pubmed["key"].tolist(), "PubMed recovery rows out of step with ClinVar table"
    clinvar["PubMed Articles"] = pubmed["PubMed Articles"].values
    return tables


def write_workbook(tables: dict[str, pd.DataFrame]) -> None:
    workbook = openpyxl.load_workbook(WORKING_COPY)
    order = workbook.sheetnames
    for name, frame in tables.items():
        index = order.index(name)
        del workbook[name]
        sheet = workbook.create_sheet(name, index)
        sheet.append(list(frame.columns))
        for record in frame.itertuples(index=False):
            sheet.append([_cell(v) for v in record])
        sheet.column_dimensions["A"].width = 13
    workbook.save(OUTPUT)


def _same(expected, got) -> bool:
    """Equal, allowing the last-bit float change of the xlsx round trip."""
    if isinstance(expected, float) and isinstance(got, (int, float)) and not isinstance(got, bool):
        return np.isclose(expected, got, rtol=1e-15, atol=0)
    return expected == got and type(expected) is type(got)


def validate(tables: dict[str, pd.DataFrame]) -> None:
    out = openpyxl.load_workbook(OUTPUT, read_only=True)
    old = openpyxl.load_workbook(WORKING_COPY, read_only=True)
    assert out.sheetnames == old.sheetnames, (out.sheetnames, old.sheetnames)
    for name in KEPT_SHEETS:
        assert list(out[name].iter_rows(values_only=True)) == list(old[name].iter_rows(values_only=True)), name
    problems = []
    for name in out.sheetnames[1:]:
        rows = list(out[name].iter_rows(values_only=True))
        header, body = rows[0], rows[1:]
        for j, column in enumerate(header):
            values = [r[j] for r in body]
            if any(isinstance(v, (datetime.datetime, datetime.date)) for v in values):
                problems.append(f"{name} {column}: dates")
            numeric_text = sum(isinstance(v, str) and bool(NUMERIC_TEXT.match(v)) for v in values)
            if numeric_text and column not in TEXT_COLUMNS and name not in KEPT_SHEETS:
                problems.append(f"{name} {column}: {numeric_text} numbers stored as text")
            if any(isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) > 1e12 for v in values):
                problems.append(f"{name} {column}: values above 1e12")
        if name in tables:
            frame = tables[name]
            assert len(body) == len(frame) and list(header) == list(frame.columns), name
            for j, column in enumerate(frame.columns):
                expected = [_cell(v) for v in frame[column]]
                got = [r[j] for r in body]
                if not all(_same(e, g) for e, g in zip(expected, got)):
                    problems.append(f"{name} {column}: differs from source")
    if problems:
        raise SystemExit("Validation failed:\n  " + "\n  ".join(problems))
    for name in out.sheetnames[1:]:
        print(f"  {name}: {out[name].max_row - 1} rows x {out[name].max_column} columns")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--erepo", type=Path, help="ClinGen Evidence Repository export (tabbed) to recover PMIDs")
    args = parser.parse_args()
    if args.erepo:
        erepo = pd.read_csv(args.erepo, sep="\t", dtype=str)
        erepo.columns = [c.lstrip("#") for c in erepo.columns]
        recovered = recover_pubmed(pd.read_csv(CLINVAR_CSV, dtype=str), erepo)
        recovered.to_csv(PUBMED_RECOVERED, index=False)
        print(recovered["status"].value_counts().to_string())
    tables = rebuilt_tables()
    write_workbook(tables)
    validate(tables)
    OUTPUT.replace(WORKING_COPY)
    print(f"OK: {WORKING_COPY}")


if __name__ == "__main__":
    main()
