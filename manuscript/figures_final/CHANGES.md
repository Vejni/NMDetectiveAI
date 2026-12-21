# Figure revision log (Nature Genetics final submission)

One line per change we made, with the reason. Checks that found nothing wrong are not listed.
"Text" marks a change needed in the manuscript docx rather than in a figure.

## All figures
- Figures are now rebuilt as one vector PDF per figure at 180 mm wide, Arial 5.5-7 pt, panels placed at final size without rescaling (journal format requirement; the submitted files were flattened 150 dpi TIFFs assembled in Office, with panel letters in Aptos and text down to 3-4 pt).
  New code: `NMD/manuscript/figstyle.py`, `assemble.py`, `export_drawio.py`, `final_source_data.py`, layouts in `manuscript/figures_final/layouts/`.

## Figure 1
- 1a: TCGA germline moved from "Test" to the training/validation boxes, and all counts updated (training 6,815 SNVs + 6,345 indels, validation 579 + 420, test 664 SNVs). The panel showed germline TCGA as a test set, which does not match how the model was trained or the counts in the Results.
- 1a: NMDeff formula redrawn as text instead of an embedded MathJax bitmap (vector-text requirement).
- 1b: marker added for the selected checkpoint (step 34, lowest validation loss). The legend claimed early stopping at step 42, which matches neither the training log nor the curve.
- 1c: value labels moved above each bar's points instead of sitting on the bar; model/metric key moved into the panel. At 180 mm the old labels overlapped ("0.69"/"0.70") and the symbols were defined only in the legend text.
- 1f: the 9 plotted PTCs added as small crosses over the density, so the reader can see that the contours come from 9 points.
- 1g: variant labels were one codon too low (codons were numbered from 0), e.g. PTEN G35X -> G36X, R232X -> R233X. Corrected in the label code and in `Fig1g.csv`.
- Source data: `manuscript/figures_final/source_data/Fig1.xlsx`, one sheet per panel (a-g), plotted values only.
