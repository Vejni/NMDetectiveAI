# Figure revision log (Nature Genetics final submission)

One line per change we made, with the reason. Checks that found nothing wrong are not listed.
"Text" marks a change needed in the manuscript docx rather than in a figure.

## All figures
- Every data panel is redrawn from the Source Data submitted with the manuscript (`trash/figs_source_data/`, identical to `manuscript/figures/source_data/`), not recomputed; the interim TCGA tables were overwritten on 25 Aug by an unused preprocessing run and no longer reproduce the submitted values.
- Source Data: one workbook per figure in `manuscript/figures_final/source_data/` (the upload set). Each panel script records exactly what it draws (points, curves, bands, annotated points, printed statistics) when it saves the panel, and `final_source_data.py` joins these in panel order with a Contents sheet, so the workbook always matches the figure. Values are those of the submitted Source Data; the layout differs (e.g. 2d-e now include the plotted LOESS, bootstrap band and 4PL curves, 1g gives error-bar ends only for the five annotated variants, 2f lists per-gene R² instead of histogram bins).
- Figures are now rebuilt as one vector PDF per figure at 180 mm wide, Arial 5.5-7 pt, panels placed at final size without rescaling (journal format requirement; the submitted files were flattened 150 dpi TIFFs assembled in Office, with panel letters in Aptos and text down to 3-4 pt).
- Plot titles removed from data panels (Figs 2-6); what each panel shows is stated in the legend. Schematic titles are kept.
  New code: `NMD/manuscript/figstyle.py`, `assemble.py`, `export_drawio.py`, `final_source_data.py`, layouts in `manuscript/figures_final/layouts/`.

## Figure 1
- 1a: TCGA germline moved from "Test" to the training/validation boxes, and all counts updated (training 6,815 SNVs + 6,345 indels, validation 579 + 420, test 664 SNVs). The panel showed germline TCGA as a test set, which does not match how the model was trained or the counts in the Results.
- 1a: GTEx people icon redrawn from plain shapes; it was draw.io's Cisco SAFE stencil (vendor artwork), flagged under third-party rights in the author checklist. The Orthrus logo is kept, credited in the legend.
- 1a: NMDeff formula redrawn as text instead of an embedded MathJax bitmap (vector-text requirement).
- 1a: model output shown as the NMDetective-AI logo (vector) instead of the word "NMDeff"; Orthrus logo at half size, so the fine-tuned model, not the base model, is the focus; test-set box now headed "GTEx" with "Test" inside, like the TCGA training and validation box. Briefing figure rebuilt from it.
- 1b: marker added for the selected checkpoint (step 34, lowest validation loss). The legend claimed early stopping at step 42, which matches neither the training log nor the curve.
- 1c: value labels moved above each bar's points instead of sitting on the bar; model/metric key moved into the panel. At 180 mm the old labels overlapped ("0.69"/"0.70") and the symbols were defined only in the legend text.

## Figure 2
- 2a, 2b: Ignasi's updated schematics (`manuscript/figures/Fig2/Fig2a.pdf`, `Fig2b.pdf`) redrawn as vector graphics (`NMD/manuscript/PE/dms_schematics.py`). The updated files are flattened bitmaps without real text; the redraw also replaces the stock dish/plasmid icons, so no third-party artwork remains.
- 2b: long-exon schematic has no third exon, start-proximal schematic has four exons, "lenghts" typo fixed (as in the updated 2b).
- 2b, 2c: library sizes corrected to the sequenced libraries before filtering, counted from `data/raw/DMS/`: penultimate exon 453 PTCs (ATP7A 234, BRCA1 219; was 435, and 235/220), long exon 981 PTCs across 9 exon lengths (was 10: all ten libraries were sequenced by Oxford Nanopore, but the 2,000-nt library was excluded before analysis, so the 981 PTCs are the other nine), start proximal 10,538 PTCs across 128 genes (was 10,666 across 122: 10,666 counted the 128 wild-type rows as PTCs, and 122 matched no stage of the library).
- 2d-e: sign in the printed 4PL numerator corrected, "0.538 − 0.572" -> "0.538 + 0.572" (BRCA1) and "0.678 − 0.56" -> "0.678 + 0.56" (ATP7A). The numerator is a − d with d < 0; as printed the formula did not reproduce the plotted curve.
- 2d-e: "NMDetective-B" labelled "NMDetective-B (refit)" (it is fitted on this study's training data; same name as Fig. 1c).
- 2d-e: "Last exon junction" label moved left of its line (it ran into the key) and line labels darkened (the "55nt threshold" label was too faint).
- 2f, 2g: numbers updated to the genome-wide fits in the submitted Source Data and Supplementary Table 6 (16,247 genes; the panel image was from an earlier run with 16,262, e.g. TP53 a 0.75 → 0.74, ER 20.0 → 23.2).
- 2g: key parameters labelled a, d, c, b (was MAX, MIN, I, ER), the names used in Supplementary Table 6, Extended Data Fig. 5 and the Supplementary Methods.
- 2g: grey band relabelled "Central 95% of predictions" instead of "95% CI": it is the 2.5th-97.5th percentile of predictions across genes, not a confidence interval.
- Text: Results, 50-nt paragraph, "P < 0.01 for both genes" replaced by the test and exact P (two-sided Mann-Whitney U on analysed DMS RNA levels, PTCs > 54 nt vs <= 42 nt upstream of the junction): ATP7A P = 4.8 × 10⁻¹⁹ (n = 189 vs 33), BRCA1 P = 2.1 × 10⁻¹⁷ (n = 167 vs 33). No code for the original test was found in the repository.
- Text: long-exon counts made consistent with 2b and the analysed data (Results 948 and Methods 950 matched neither 981 sequenced nor 900 analysed).
- Text: Supplementary Methods, 4PL paragraph: parameters renamed to lower case a, d, c, b and their descriptions corrected (A was described as the minimum asymptote and D as the maximum; in y = d + (a − d)/(1 + (x/c)^b), a is the upstream plateau and d the junction-proximal plateau).

## Figure 3
- 3a Source Data: library labels corrected to Oxford Nanopore for all exon lengths (they said Illumina).
- 3a, 3c: the 2,000-nt library removed (Ignasi: it was dropped from the experiment, and no analysis uses it). 3a no longer draws its exon bar, and its Source Data row is gone; 3c x-axis ticks are now at the nine measured exon lengths (it had an empty 2,000 tick).
- 3b: one shared key instead of a five-line key in each facet. Each facet now prints its own n and fits as text: the DMS and TCGA fits at the top, the NMDetective-AI agreement at the bottom. The old keys covered data, and TCGA n was not given anywhere.
- 3b-c: "AI predictions", "AI prediction" and "AI raw-DMS ρ / AI LOESS shape r²" now read "NMDetective-AI" and "NMDetective-AI vs DMS: ρ, shape r²". 3c also uses one key and one marker per series in both rows; DMS and NMDetective-AI used to change marker between the intercept and slope rows.
- 3d: labels moved off their exons, with leader lines. Centred on the points, they hid the BRCA2 ex9/ex10 circles, and "ACTB CDS ex3" was cut off at the right edge. The colour bar is now labelled 500-10,000 instead of 10³/10⁴, and it is vector (it was rasterized).
- 3f: bar values rotated so that they no longer overlap at final size.
- 3g: y axis now reads "Predicted NMD efficiency", because these are NMDetective-AI curves (same label as 2g). Keys moved into the empty band of each facet (they covered the curves); the facets share the y axis.
- 3g Source Data: curves rebuilt from the per-exon prediction tables (`reports/tables/LE/`). The submitted workbook stored each curve as printed numpy text, and the 1,449-position IGSF10 curve was cut to its first and last values ("..."). The other 11 curves match the submitted values exactly.
- Text: Results, long-exon paragraph: "by only 0.02 units in the 3,426-nt exon (Fig. 3c)" should be 0.002 (3c: DMS slope 0.0019 per 100 nt at 3,426 nt; 0.019 is the 2,500-nt slope).

## Figure 4
- 4a: library counts changed to the sequenced library, as in 2b: 10,538 PTCs across 128 genes (was 10,666 and 122). The gene names and the gene count are enlarged from 3.8 pt to 5.2 pt.
- 4b: one key above the axes, with n and R² for each gene, instead of a ten-line key over the data. "Average DMS sigmoid" renamed "All DMS genes, logistic fit".
- 4b Source Data: now includes the 7,701 DMS PTCs behind the all-gene logistic fit, taken from `data/processed/DMS_SP/fitness.csv`; the four plotted genes' values there are identical to the submitted file. Without these rows the curve and its R² = 0.44 could not be reproduced from the submitted file. The 674 TCGA PTCs behind the LOESS fit are also included.
- 4d: colour bar labelled "Pearson r" added. The heatmap values are Pearson correlations (pandas `.corr`); this is the same as the submitted values.
- 4e: one shared key; ρ and shape r² printed as text in each gene's plot instead of inside the key.
- 4f: NMDetective-B (refit) drawn in its paper colour, pink, as in 1c, 2d-e and 4e (it was blue). Global logistic drawn in DMS yellow, like the all-gene DMS fit in 4b. A key for the mean diamond added; "μ/m" spelled out as mean/median.
- 4f Source Data: only the plotted models, plus the number of DMS PTCs behind each gene's correlation. The submitted file also had NMDetective-A and "Clustered logistic" columns that are not plotted (author checklist).
- 4g: redrawn as a plain heatmap at full width, so that all 96 gene names are 5 pt (they were about 2 pt); the colour bar is 5 pt.
- Text: Fig. 4 legend (d) says "Spearman correlations"; the values are Pearson correlations.
- Text: Results, start-proximal paragraph: add the figure citation to "76 of 96 genes, median R² = 0.71" (matches the 4g fits; Ignasi's comment).

## Figure 5
- Hexamer panel (submitted 5h) moved to Extended Data Fig. 7h, and the PTC-position panel relabelled 5i -> 5h. The Results and legend already cite the position panel as "Fig. 5h".
- Text: main-text Fig. 5 citations relettered to the figure as built (c-d Kozak, e qPCR, f western, g upstream codon, h position).
- 5b-e: P values written as "1.5 × 10⁻¹⁹" instead of "1.5e-19", and n printed in each panel (5b per group, 5c 463, 5d 83, 5e 21). To keep the exponents at the 5 pt minimum, superscripts are drawn at 0.85 instead of 0.7 of the text size (`figstyle.py`).
- 5e: r, P and the fit line computed on the 21 plotted variants: r = 0.83, P = 2.9 × 10⁻⁶. The submitted r = 0.82 also included the wild type, which is not plotted.
- 5f: Western blot rebuilt from the uncropped scans (`manuscript/Westerns/`) at native resolution (≥300 ppi), with lane, replicate and 46/42 kDa marker labels as vector text (author checklist: replicates, loading control, MW markers). The uncropped blots, with crop boxes and markers, are in `source_data/Fig5f_uncropped_blots.pdf` (author checklist).
- 5h (position): y axis extended to -2.5 so that no whisker is clipped (the lowest whisker ends at -2.38; the submitted limit of -1.5 cut 44 of the 83). The rolling-median key moved beside the axes, where it no longer covers boxes.
- 5g: key moved beside the axes, where it no longer covers boxes.
- 5c, 5g, 5h: n printed for every box (5c in brackets under each distance; 5g above each upper whisker; 5h in two alternating rows above the boxes), with a key explaining the numbers. Box plots must show sample sizes (author checklist). The values are already in the Source Data box sheets.
- 5a: library size 1,184 PTC variants (was 1,185, which counted the wild-type row; 2b and 4a count PTCs only), from `data/raw/DMS/BRCA1_SPR.csv`.
- Text: Results and Supplementary Notes, reinitiation: "1,185" variants -> 1,184.
- Text: Results and Supplementary Notes, qPCR validation: r = 0.82 -> 0.83, and the Fig. 5e legend "22 variants" -> "21 variants".
- Text: Fig. 5 legend (b): name the test, two-sided Student's t-test (t = 9.26, d.f. = 864).

## Figure 6
- Height 231 -> 185 mm (journal maximum for a legend under 300 words): panels rearranged (a, b, d / c / e, f / g, h). All text is now 5-7 pt; 6a, 6b, 6d and 6f had been about half that at print size.
- 6b: labels inside the slices. The intermediate class uses the same light grey as in 6c-d (it was darker). Pie titles read "Positional rules" and "NMDetective-AI", each with n.
- 6c: segment labels below 5% dropped (the 4.5% label ran past the bar end; the value is in the Source Data).
- 6d: P values written as × 10⁻ⁿ; Source Data names the test (two-sided Fisher's exact test).
- 6e: bars replaced by points with 95% CI whiskers (editor's request): Test 1 filled, Test 2 open, coloured by LOEUF decile as before. The printed statistics are kept, rounded to 2 decimals (r = 0.328 -> 0.33, 0.875 -> 0.88).
- 6e Source Data: adds the LOEUF decile of each gene (gnomAD constraint table) and the printed statistics (from the full 611-gene table, `reports/tables/gnomad_top_genes.csv`). The submitted file had neither, so the colours and the statistics box could not be traced. The 20 plotted genes match the submitted values exactly.
- 6f: seven-entry key condensed to three paired shades plus "not significant". The Source Data lists only the plotted bars; the submitted file also had two unplotted categories (t1_sig_t2_ns).
- 6g: x-axis label no longer cut off. Each category label gives both gene counts (rule-based / with NMDetective-AI filter); the submitted labels gave only the filtered count, but both estimates are plotted.
- 6h: Source Data holds only the 51 plotted genes (P < 0.05), plus the number tested (162); the submitted file had all 162.
- Text: Fig. 6 legend:
  - remove "MUC4 not shown" (MUC4 is not among the 162 genes tested);
  - (c) start-proximal "<150 nt" -> "≤150 nt" (the rule as coded and plotted);
  - (d) name the test as two-sided;
  - add n, the error-bar definition and the measure of centre (editor).

## Extended Data
- Extended Data Figs 8-10 renumbered to follow their first citation in the Results (author checklist: ED Fig. 10 was cited before 8 and 9): NMDetective-B+ 10 -> 8, gnomAD score distributions/sensitivity 8 -> 9, inheritance/ClinGen 9 -> 10. Repository scripts (`supplementary/extended/extended_data_e8-e10.py`) and outputs (`manuscript/extended/FigE8-10`, source data) renamed to match.
- Text: main text, Methods, Supplementary Notes and legends: Extended Data Fig. 10 -> 8, 8 -> 9, 9 -> 10.
- Extended Data Fig. 7 reordered to its main-text citation order (every panel must be cited, in order; SpliceAI was cited first but was 7g): a SpliceAI (was g), b-d genome-wide clusters (was a-c), e-f reinitiation DMS (was d-e), g downstream codon (was f), h hexamers (new, from submitted Fig. 5h, values from the submitted Source Data). `extended_data_e7.py` redraws it; the SpliceAI key, which was drawn empty, now shows acceptor/donor.
- Text: main-text ED 7 citations: SpliceAI 7g -> 7a; clusters 7a–c -> 7b–d; reinitiation 7d–e -> 7e–f; local context "7d,e" -> "7e,f"; downstream sequence "7f" -> "7g–h" (adds the first citation of the hexamer panel). Supplementary Notes and ED 7 legend relettered the same way, with (h) added for the hexamers.
- Text: Results, 4PL paragraph: "(Fig. 2g, Extended Data Fig. 5e–h)" -> "5c–h". ED 5c-d (BRCA2 and TP53 penultimate-exon predictions) were not cited anywhere in the main text (every panel must be cited, in order).

### Extended Data Fig. 1
- Downstream steps redrawn from the preprocessing run that produced the training data (`reports/tables/data/PTC/*_cv_phase3_profile_aware_no_tpm_chr1_chr17_preprocessing_stats.csv`, model ihbzg81o). The submitted panels came from a later re-run (25 Aug) and so did not match the training data:
  - final counts were 12,275 / 1,176 / 666 PTCs; they are now 12,984 / 1,175 / 664, as in Fig. 1a;
  - that re-run filtered on tumour purity/ploidy (1,750 somatic PTCs removed), while the training data, as the Methods describe, uses purity and ploidy only as regression covariates;
  - it also showed a separate mappability step; all training PTCs lie in high-mappability regions (checked with bedtools), so the text holds.
  The upstream half, and every ED 1 number cited in the text, is unchanged.
- Rebuilt at 180 × 185 mm, with Arial text at 5–6 pt. It was 473 × 401 mm in DejaVu Sans, which put the text at about 3 pt at print width.
- Count bars drawn in greys (all variants, SNVs, indels), defined in a key. They had used the same pink and blue as the NMD-evading and NMD-triggering lines, and no key covered the bars.
- Cohort names moved into the y-axis labels. Count axes use millions/thousands instead of 1e6/1e4. Step labels each fit on one line.
- Source Data: one sheet per panel, including the step labels as plotted.

### Extended Data Fig. 2
- Rebuilt at 180 × 185 mm in Arial 5–6 pt from the submitted Source Data (`manuscript/extended/source_data/FigE2.xlsx`). Plot titles removed; cohort names moved into the y-axis labels. Plotted values unchanged.
- c, f, i: the group labelled "Penultimate exon" is the 55-nt rule (the `Penultimate_Exon` flag comes from `X55_nt`), so it is relabelled "55-nt rule". PTCs per group added under each label (editor: exact n for 2c, f, i).
- j–l: y-axis relabelled "Raw NMD efficiency"; it was labelled "Normalized", but the plotted column is the raw NMDeff. "Spearman r" becomes ρ, and P (two-sided) and n are added from the submitted statistics sheet.
- j–l: colour scale fixed at 1–400 PTCs per hexagon for all three cohorts. Each panel had its own scale, and only one colour bar was shown.
- m–o: first expression bin relabelled "<5" TPM; it was labelled "1–5", but the bin is [−∞, 5). PTCs per bin added under each label (editor: exact n for 2m–o). y-axis "Normalized NMD efficiency" becomes "NMD efficiency or prediction", since the panels also show raw efficiency and predictions. The somatic <5 TPM bin (n = 5) overlays its points (journal: points shown when n ≤ 10).
- Text: ED 2 legend. Normalization sets the mean of last-exon PTCs to −0.5 and of rule-triggering PTCs to 0.5; values are not bounded by ±0.5 as the legend said.

### Extended Data Fig. 3
- Rebuilt at 180 × 100 mm in Arial 5.5–6 pt from the submitted Source Data (`manuscript/extended/source_data/FigE3.xlsx`). Plot titles and the boxed "Final configuration" callout removed; the key now names the final configuration (11, the lowest validation loss of the 42). Bars in the NMDetective-AI colour. Plotted values unchanged.
- b: n added per subset (all 774, SNVs 368, frameshift insertions 119, deletions 287 held-out somatic PTCs; editor: exact n), counted from the final dataset. ρ printed on the bars as in c.
- d: outlier circles removed. They duplicated points that are already overlaid. n = 30 transcripts per construct added (editor: exact n for 3d).

### Extended Data Fig. 4
- Rebuilt at 180 × 136 mm in Arial 5–6 pt from the submitted Source Data (`manuscript/extended/source_data/FigE4.xlsx`). Plotted values unchanged.
- a–j: per-pair ρ now written in the panel in the pair's colour, with n (editor: exact n). The old key showed invisible markers. The two rows are labelled in the y-axis ("All variants", "≥10 output reads"), and library names appear once, above a–e.
- i: recomputed from the raw start-proximal data (`data/raw/DMS/genes_139.csv`) on the 96 analysed genes used in the text and Figs 4–5 (gene list from the submitted Fig. 4f Source Data). Ignasi's comment asked for "96" in the title. The submitted panel used the 103 genes flagged good quality, which include 7 later dropped because >50% of their variants exceed wild-type fitness (ATR, ATRX, MGA, MLH1, NCOR1, NIPBL, SMARCA4). ρ = 0.80/0.78/0.81 (n = 6,359/6,023/6,297); the submitted values were 0.80/0.77/0.80 (n = 6,786/6,436/6,716). d keeps the 103 genes and says so in its title.
- k–m: y-axis limited to the whisker range (Ignasi: "points look too compressed" in 4m). The old axis spanned all values, but outliers were not drawn. P values written as × 10⁻ⁿ; n per stop codon added (editor: exact n for 4k–m). The UGG control is light grey; it was a dark grey close to UAG's.
- e, j, m: the 2,000-nt long-exon library removed (dropped from the experiment; Fig. 3, Extended Data Fig. 6 and the text use the nine other lengths). These panels drew all ten libraries from `ONT_tbl.csv` and `tmp_LER.csv`. Recomputed from those files without it, which reproduces the submitted values exactly when it is kept. e: ρ = 0.87/0.88/0.81 (n = 721/721/968), was 0.86/0.86/0.80 (870/870/1,117); j: 0.87/0.88/0.81 (711/709/949), was 0.86/0.86/0.80 (860/858/1,098); m: UGG n = 327 (was 377), FC 0.66/0.65/0.69 (was 0.67/0.67/0.71), P = 2.9 × 10⁻²⁴/6.6 × 10⁻²²/2.9 × 10⁻²⁰ (was 3.8 × 10⁻²⁷/8.4 × 10⁻²⁵/4.8 × 10⁻²²).

### Extended Data Fig. 5
- Rebuilt at 180 × 147 mm in Arial 5.5–7 pt from the submitted Source Data (`manuscript/extended/source_data/FigE5.xlsx`). Plot titles replaced by gene names, and one shared key. Boundary lines are grey in all panels. Plotted values unchanged.
- a, b: x-axis relabelled "Distance to last exon junction (nt)" (was "PTC position 5'-3' (nts)"). The values are nt upstream of the last exon junction, the same axis as c and d. Positions per stop codon added (editor: exact n for 5a–b).
- c, d: positions per gene added. R² moved from the legend into the parameter box.
- e–h: the median is a dashed line, with its value printed beside n, mean and s.d. The y-axis is "Genes" (was "Count"). Each panel shows the 1st–99th percentile of 16,247 genes (n = 15,921), as submitted.
- Text: ED 5 legend. It called e–h box plots, but they are histograms. It said three replicates for both libraries; ATP7A has two, as in ED 4. Error bars are now defined (editor).

### Extended Data Fig. 6
- Rebuilt at 180 × 185 mm in Arial 5.5–7 pt from the submitted Source Data (`manuscript/extended/source_data/FigE6.xlsx`). Panel titles removed; one shared key. Plotted values unchanged.
- a: positions per stop codon added to each exon-length title (editor: exact n for 6a). Codon ticks are integers.
- b: the lines joining the points are removed (Ignasi). They joined the libraries in alphabetical order of exon length, so they looked random. Linear fits kept. The x-axis states which library each index 1–9 is.
- c: the key gave one DMS slope and one TCGA slope, taken from the 125–250 bp panel only. Each panel now prints its own slopes per 100 nt, with r and n, above the plot.
- Text: ED 6 legend. Defines the error bars, fits and CI band; gives the TCGA exon-length windows; n per panel.

### Extended Data Fig. 7
- Rebuilt at 180 × 158 mm in Arial 5–7 pt from the submitted Source Data (`manuscript/extended/source_data/FigE7.xlsx`). Plot titles removed. Cluster profiles drawn in the NMDetective-AI colour. Plotted values unchanged.
- a: n minigenes per group added (11 NMD-evading, 111 NMD-triggering). The y-axis now reaches the top whisker; the submitted axis stopped at 0.6 and cut it. Ignasi asked whether the acceptor group has data: it does, with scores near 0 (medians about 0.002).
- b–d: x-axis relabelled "Scaled start-proximal CDS position" (was "Normalized CDS position"). It covers the first 83 codons of each CDS, scaled per gene.
- e, f: n positions per stop codon (e) and per intercistronic distance (f) added in the keys (editor: exact n).
- g: n per codon (33–408), with total variants and genes (editor: exact n). Medians in black; the default orange was hard to see.
- h: tick labels give the reference nucleotide ("+1 A"). The colour bar is labelled as a coefficient.
- Text: ED 7 legend rewritten in the new panel order, with h added. The colour sentence is corrected: red is a higher RNA level; the submitted text said "(more NMD)". Error bars, box plots and n are defined.

### Extended Data Fig. 8
- Rebuilt at 180 × 156 mm in Arial 5.5–7 pt from the submitted Source Data (`manuscript/extended/source_data/FigE8.xlsx`). Plot titles removed; one shared key. "NMDetectiveAI" corrected to "NMDetective-AI". Plotted values unchanged.
- a: leaf counts printed as integers (were "n=2,619.0"). "yes" and "no" branches are drawn explicitly. Rules are written out ("Distance to last exon junction ≤ 100 nt?"; was "Final-EJC distance").
- b: ρ and R² are now side by side. They were stacked in one bar, so the two metrics overlapped on one axis. n PTCs per dataset added.
- c, d: n per group in the tick labels (editor: exact n for 8c–d). NMDetective-B long-exon values are marked "constant": B predicts one value per library, so ρ and shape R² are recorded as 0.
- e, f: GTEx is orange in e–i; in e and f it was green, the same as the B+ fit. The training points are visible, and the branch n per dataset is printed.
- g: the fitted surface and training PTCs are now vector (no bitmap). The surface grid is 80 × 80 instead of 160 × 160, to keep the file small.
- Text: ED 8 legend. Defines bins, samples, n and box plots.

### Extended Data Fig. 9
- Rebuilt at 180 × 168 mm in Arial 5.5–7 pt from the submitted Source Data (`manuscript/extended/source_data/FigE9.xlsx`). Plot titles removed; one shared key. AI-class thresholds are drawn the same way in a–d (dotted). Plotted values unchanged.
- c, d: the rule class, n and median per AI class are printed in the empty middle of each plot, clear of the threshold lines.
- e, f: drawn like Fig. 6e. Test 1 is a filled circle and Test 2 an open circle; Test 2 was a faded square. CI caps removed. Gene labels "GENE (PTCs)" (were "#PTCs="). The LOEUF colour bar sits inside f.
- Text: ED 9 legend. Point = ln OR estimate, bars = 95% Wald CI (editor: centre and n for 9e–f). Gives n per panel and the threshold values.

### Extended Data Fig. 10
- Rebuilt at 180 × 112 mm in Arial 5.5–7 pt from the submitted Source Data (`manuscript/extended/source_data/FigE10.xlsx`). Plot titles removed. Statistics printed to 2 decimals (r = 0.328 -> 0.33, as in Fig. 6e). Plotted values unchanged.
- b: r printed on each bar next to n.
- c, d: the dominant- vs recessive-only P values moved from the titles into a short line above each plot.
- e: n PTCs per ClinGen class added (editor: exact n for 10e). The AI-class thresholds are dotted and coloured as in ED 9. Axis labels state what is plotted.
- Text: ED 10 legend. States the tests behind the P values (two-sided Mann–Whitney U; two-sided Fisher's exact), and defines the box plots and violins (editor: 10c, 10e).

### Extended Data review against the author checklist (all ED figures)
- All ten pass the automated checks: 180 mm wide, ≤185 mm tall, Arial only and embedded, no bitmaps, text 5–7 pt, ≤2.7 MB. Legends are 147–247 words including the title.
- ED 6a: n per exon length given as exact counts per stop codon ("n = 4, 4, 3"); it was a range ("3–4"). The checklist asks for precise n, not ranges.
- ED 7g: n per codon given in each tick label ("AAA (188)"); it was a range ("33–408").
- ED 7h: in-figure key for the grey reference cells. ED 9f: in-figure key for genes without a LOEUF decile. Both were defined only by colour words in the legends.
- Legends: ED 2 (j–l) and ED 10 (c, d) now state that P values are not adjusted for multiple testing. Colour words removed from the ED 7, 8 and 9 legends where an in-figure key covers them.

### Test statistics (ED 4, ED 10)
- ED 4k–m: Mann–Whitney U printed with each FC and P; ED 10c: U printed for Test 1 and Test 2; ED 10d: Fisher odds ratio printed with P. The checklist asks for the test statistic with each P. All are recomputed from the plotted values and give exactly the submitted P values. Added to the legends and the Source Data test sheets.

### Supplementary Tables
- Table S3: the 150 rows of the 2,000-nt long-exon library removed (dropped from the experiment). It now has the 981 variants analysed (identical to `data/raw/DMS/LE.csv`).

### Raw data (shared on Figshare)
- `data/raw/DMS/ONT_tbl.csv` (1,131 -> 981 rows) and `tmp_LER.csv` (1,508 -> 1,308) no longer carry the 2,000-nt long-exon library, so all three long-exon files hold the same nine exon lengths. `LE.csv` is unchanged; it never had it. Sublibrary numbering keeps its gap, as `LE.csv` already does. Rebuilding Fig. 3 and Extended Data Fig. 4 from the trimmed files reproduces them exactly.
