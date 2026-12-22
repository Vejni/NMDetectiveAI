# Figure revision log (Nature Genetics final submission)

One line per change we made, with the reason. Checks that found nothing wrong are not listed.
"Text" marks a change needed in the manuscript docx rather than in a figure.

## All figures
- Every data panel is redrawn from the Source Data submitted with the manuscript (`trash/figs_source_data/`, identical to `manuscript/figures/source_data/`), not recomputed; the interim TCGA tables were overwritten on 25 Aug by an unused preprocessing run and no longer reproduce the submitted values.
- Source Data: one workbook per figure in `manuscript/figures_final/source_data/` (the upload set). Each panel script records exactly what it draws (points, curves, bands, annotated points, printed statistics) when it saves the panel, and `final_source_data.py` joins these in panel order with a Contents sheet, so the workbook always matches the figure. Values are those of the submitted Source Data; the layout differs (e.g. 2d-e now include the plotted LOESS, bootstrap band and 4PL curves, 1g gives error-bar ends only for the five annotated variants, 2f lists per-gene R² instead of histogram bins).
- Figures are now rebuilt as one vector PDF per figure at 180 mm wide, Arial 5.5-7 pt, panels placed at final size without rescaling (journal format requirement; the submitted files were flattened 150 dpi TIFFs assembled in Office, with panel letters in Aptos and text down to 3-4 pt).
  New code: `NMD/manuscript/figstyle.py`, `assemble.py`, `export_drawio.py`, `final_source_data.py`, layouts in `manuscript/figures_final/layouts/`.

## Figure 1
- 1a: TCGA germline moved from "Test" to the training/validation boxes, and all counts updated (training 6,815 SNVs + 6,345 indels, validation 579 + 420, test 664 SNVs). The panel showed germline TCGA as a test set, which does not match how the model was trained or the counts in the Results.
- 1a: GTEx people icon redrawn from plain shapes; it was draw.io's Cisco SAFE stencil (vendor artwork), flagged under third-party rights in the author checklist. The Orthrus logo is kept, credited in the legend.
- 1a: NMDeff formula redrawn as text instead of an embedded MathJax bitmap (vector-text requirement).
- 1b: marker added for the selected checkpoint (step 34, lowest validation loss). The legend claimed early stopping at step 42, which matches neither the training log nor the curve.
- 1c: value labels moved above each bar's points instead of sitting on the bar; model/metric key moved into the panel. At 180 mm the old labels overlapped ("0.69"/"0.70") and the symbols were defined only in the legend text.

## Figure 2
- 2a, 2b: Ignasi's updated schematics (`manuscript/figures/Fig2/Fig2a.pdf`, `Fig2b.pdf`) redrawn as vector graphics (`NMD/manuscript/PE/dms_schematics.py`). The updated files are flattened bitmaps without real text; the redraw also replaces the stock dish/plasmid icons, so no third-party artwork remains.
- 2b: long-exon schematic has no third exon, start-proximal schematic has four exons, "lenghts" typo fixed (as in the updated 2b).
- 2b, 2c: library sizes corrected to the sequenced libraries before filtering, counted from `data/raw/DMS/`: penultimate exon 453 PTCs (ATP7A 234, BRCA1 219; was 435, and 235/220), long exon 981 PTCs across 9 exon lengths (was 10: the 981 PTCs are the nine Illumina-sequenced libraries; the 2,000-nt library was sequenced separately by ONT and is not in the analysed data), start proximal 10,538 PTCs across 128 genes (was 10,666 across 122: 10,666 counted the 128 wild-type rows as PTCs, and 122 matched no stage of the library).
- 2d-e: sign in the printed 4PL numerator corrected, "0.538 − 0.572" -> "0.538 + 0.572" (BRCA1) and "0.678 − 0.56" -> "0.678 + 0.56" (ATP7A). The numerator is a − d with d < 0; as printed the formula did not reproduce the plotted curve.
- 2d-e: "NMDetective-B" labelled "NMDetective-B (refit)" (it is fitted on this study's training data; same name as Fig. 1c).
- 2d-e: "Last exon junction" label moved left of its line (it ran into the key) and line labels darkened (the "55nt threshold" label was too faint).
- 2f, 2g: numbers updated to the genome-wide fits in the submitted Source Data and Supplementary Table 6 (16,247 genes; the panel image was from an earlier run with 16,262, e.g. TP53 a 0.75 → 0.74, ER 20.0 → 23.2).
- 2g: key parameters labelled a, d, c, b (was MAX, MIN, I, ER), the names used in Supplementary Table 6, Extended Data Fig. 5 and the Supplementary Methods.
- 2g: grey band relabelled "Central 95% of predictions" instead of "95% CI": it is the 2.5th-97.5th percentile of predictions across genes, not a confidence interval.
- Text: Results, 50-nt paragraph, "P < 0.01 for both genes" replaced by the test and exact P (two-sided Mann-Whitney U on analysed DMS RNA levels, PTCs > 54 nt vs <= 42 nt upstream of the junction): ATP7A P = 4.8 × 10⁻¹⁹ (n = 189 vs 33), BRCA1 P = 2.1 × 10⁻¹⁷ (n = 167 vs 33). No code for the original test was found in the repository.
- Text: long-exon counts made consistent with 2b and the analysed data (Results 948 and Methods 950 matched neither 981 sequenced nor 900 analysed).
- Text: Supplementary Methods, 4PL paragraph: parameters renamed to lower case a, d, c, b and their descriptions corrected (A was described as the minimum asymptote and D as the maximum; in y = d + (a − d)/(1 + (x/c)^b), a is the upstream plateau and d the junction-proximal plateau).
