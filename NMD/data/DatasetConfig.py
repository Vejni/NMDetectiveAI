from dataclasses import dataclass, field
from typing import Literal, List, Optional
from pathlib import Path

RAW_ANNOTATIONS_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "annotations"


@dataclass
class DatasetConfig:
    """
    Configuration for PTC dataset preprocessing.
    """

    # ===== Somatic Overlap Removal =====
    somatic_overlap_removal: Literal["remove_from_somatic", "remove_from_germline", "none"] = (
        "remove_from_germline"
    )

    # ===== Expression & CV Filtering (somatic only) =====
    apply_expression_filter: bool = True
    min_tpm_train: float = 1.0  # Min TPM for training chromosomes
    max_cv_train: float = 1  # Max coefficient of variation for training chromosomes
    min_tpm_val: float = 5.0  # Min TPM for validation chromosomes
    max_cv_val: float = 0.5  # Max coefficient of variation for validation chromosomes

    # ===== Splice Site Filtering =====
    apply_splice_filter: bool = True
    splice_proximity_threshold: int = 3  # nt from splice site boundaries

    # ===== VAF Filtering (germline only) =====
    apply_vaf_filter: bool = True
    min_vaf: float = 0.0
    max_vaf: float = 0.001
    # If True, VAF==0 (singleton) rows are retained instead of dropped by the min_vaf bound.
    # Default (False) preserves original pipeline behaviour. Set True for the R1#5 sensitivity
    # analysis that checks performance when singletons are kept in the germline test set.
    retain_singletons: bool = False
    # R2#4: the VAF filter above was historically only applied to germline TCGA, not GTEx.
    # Set True to also apply it to the GTEx cohort for consistency.
    apply_vaf_filter_to_gtex: bool = True

    # ===== Cancer Gene Exclusion (somatic only, R1#1) =====
    # Drops PTCs in known cancer driver genes from the somatic training set, so that
    # clonal-selection effects on cancer genes don't leak into the "canonical NMD rule"
    # training signal. Reuses the existing cancer_genes.csv + Ensembl gene/symbol map already
    # used for the selection analyses (see NMD/manuscript/selection/TCGA_TSG_OG.py).
    exclude_cancer_genes: bool = False
    cancer_gene_list_file: Path = RAW_ANNOTATIONS_DIR / "cancer_genes.csv"
    gene_symbol_map_file: Path = RAW_ANNOTATIONS_DIR / "ensembl_v88_gene_transcript_genesymbol.txt"
    # cancer_genes.csv's `cancer_gene` column categorizes genes into: "common mutational cancer
    # driver" (196 genes), "rare mutational cancer driver" (432), "SWAN + dosage sensitive
    # driver" (261), "DNA repair genes" (199), "BISCUT" (73). Only genes in these categories are
    # excluded; default restricts to the well-established common drivers (the full list would
    # remove a much larger, noisier set of candidate/rare genes).
    cancer_gene_categories: List[str] = field(
        default_factory=lambda: ["common mutational cancer driver"]
    )

    # ===== Chromosome X Exclusion (R2#6) =====
    # ASE on chrX is confounded by hemizygosity (males) / skewed X-inactivation (females),
    # which manifests as spurious monoallelic expression unrelated to NMD.
    exclude_chrX: bool = False

    # ===== Tumor purity / ploidy correction (somatic only, R2#3 / R3) =====
    # Joins per-sample ABSOLUTE purity/ploidy calls (keyed on the 12-char TCGA patient barcode)
    # and exposes them as "purity"/"ploidy" columns usable in `regression_predictors` below.
    apply_purity_ploidy_join: bool = False
    purity_ploidy_file: Optional[Path] = Path(
        "/g/strcombio/fsupek_cancer1/gpalou/TCGA_purity/TCGA_purity.txt"
    )
    # Sensitivity-analysis filters: drop samples below/above these thresholds (None = disabled).
    min_tumor_purity: Optional[float] = None
    max_tumor_ploidy: Optional[float] = None

    # ===== Additional confounder filters =====
    # Pangolin-based splice filter (R3: the review asked for "SpliceAI", but this project uses
    # Pangolin - see NMD/data/pangolin_scoring.py - for splice-altering scores instead). Filters
    # out PTCs whose |Pangolin max score| exceeds the threshold (likely splice-altering, so the
    # nt-proximity rule alone may mis-classify them). Requires
    # `data/interim/PTC/{dataset_stem}_pangolin.csv` to already exist (run
    # `python main.py pangolin score-ptc-dataset {dataset_stem}` first); logs a warning and is a
    # no-op if that file is missing.
    apply_pangolin_splice_filter: bool = False
    pangolin_score_threshold: float = 0.1
    # Read-count filter (R3): sensitivity analysis dropping low-confidence ASE ratios. Requires
    # `ref_reads`/`alt_reads` columns not present in the current raw PTC files; no-op if absent
    # (confirmed 2026-07: genuinely missing from all three raw PTC tables, unlike the two below).
    apply_read_count_filter: bool = False
    min_total_reads: int = 20
    # CRG 75bp mappability/alignability filter (R2#13): drops PTCs that don't overlap a
    # high-mappability region, via `bedtools intersect` against this whitelist BED (computed on
    # the fly, no precomputed column needed).
    apply_mappability_filter: bool = True
    mappability_blacklist_bed: Optional[Path] = Path(
        "/g/strcombio/fsupek_cancer1/gpalou/TCGA_WGS/GRCh38.d1.vd1.mappability_75bp_1_22_XY_woblacklist.bed"
    )
    # Focal somatic CNA filter (R3): uses the `has_CNA` boolean already present in the raw
    # somatic PTC table (computed upstream from GISTIC calls, |score| > 0.1). Note this is
    # already False for effectively all current raw rows (upstream filtering already excludes
    # CNA-overlapping variants), so enabling this is mostly a consistency check for now.
    apply_cna_filter: bool = False

    # ===== Frameshift Correction =====
    apply_frameshift_correction: bool = True

    # ===== Regression Correction =====
    apply_regression_correction: bool = True
    regression_separate_by_variant_type: bool = (
        False  # If True, fit separate models for SNVs and indels
    )
    regression_expression_transform: Literal["raw", "log1p"] = "raw"
    regression_preserve_target_mean: bool = False
    regression_predictors: List[str] = field(
        default_factory=lambda: [
            "tissue_PCs",  # Will use tissue_PC1, tissue_PC2, tissue_PC3, tissue_PC4
            "purity",
            "ploidy",
        ]
    )  # Options: "tissue_PCs", "RNAHalfLife", "VAF", "LOUEF_score", "coeff_var",
    # "median_TPM_exp_transcript", "purity", "ploidy" (needs apply_purity_ploidy_join=True),
    # "PTC_CDS_exon_length" (CDS-length proxy), "PTC_CDS_exon_num" (exon-number proxy) -
    # see R1#9 sensitivity analysis on whether these confounds absorb genuine NMD signal.

    # ===== Data Centering =====
    center_nmd_efficiency: bool = True

    # ===== Variant Aggregation =====
    aggregation_method: Literal["median", "mean"] = "median"  # std, q25, q75 always computed

    # ===== Threshold Filtering =====
    apply_threshold_filter: bool = True
    nmd_efficiency_threshold: float = 4.0

    # ===== Normalization =====
    normalize_nmd_efficiency: bool = True

    # ===== Transcript Length Filtering =====
    apply_transcript_length_filter: bool = True
    max_transcript_length: int = 20000
    apply_length_filter_to_val_chrs: bool = (
        False  # If True, applies to val chrs; if False, exempts val chrs
    )
    apply_length_filter_to_germline: bool = False  # If True, applies same logic as somatic

    # ===== Cross-Validation Mode (R1#1) =====
    # When True, disables preprocessing steps that hardcode the single VAL_CHRS holdout
    # (chr1/chr17) so the resulting dataset is safe to use with arbitrary chromosome-based
    # k-fold CV splits chosen at training time instead of baked in at preprocessing time.
    # Concretely: skips `apply_strict_val_expression_filter` (the VAL_CHRS-only strict
    # expression/CV tier) - callers should also set `apply_length_filter_to_val_chrs=True` so
    # the transcript-length filter is applied uniformly rather than exempting VAL_CHRS.
    cv_mode: bool = False

    # ===== Run-local artifacts =====
    # Optional experiment directory. When supplied, preprocessing copies its configuration,
    # attrition table, and diagnostic figures here in addition to the legacy reports/ paths.
    # This keeps every model run self-contained and reproducible.
    run_output_dir: Optional[Path] = None

    def save_to_file(self, output_path: Path):
        """Save configuration parameters to a text file in training_parameters.txt format."""
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            f.write("=== PTC Dataset Preprocessing Parameters ===\n\n")

            f.write("=== Somatic Overlap Removal ===\n")
            f.write(f"somatic_overlap_removal: {self.somatic_overlap_removal}\n\n")

            f.write("=== Expression & CV Filtering (somatic only) ===\n")
            f.write(f"apply_expression_filter: {self.apply_expression_filter}\n")
            f.write(f"min_tpm_train: {self.min_tpm_train}\n")
            f.write(f"max_cv_train: {self.max_cv_train}\n")
            f.write(f"min_tpm_val: {self.min_tpm_val}\n")
            f.write(f"max_cv_val: {self.max_cv_val}\n\n")

            f.write("=== Splice Site Filtering ===\n")
            f.write(f"apply_splice_filter: {self.apply_splice_filter}\n")
            f.write(f"splice_proximity_threshold: {self.splice_proximity_threshold}\n\n")

            f.write("=== VAF Filtering (germline only) ===\n")
            f.write(f"apply_vaf_filter: {self.apply_vaf_filter}\n")
            f.write(f"min_vaf: {self.min_vaf}\n")
            f.write(f"max_vaf: {self.max_vaf}\n")
            f.write(f"retain_singletons: {self.retain_singletons}\n")
            f.write(f"apply_vaf_filter_to_gtex: {self.apply_vaf_filter_to_gtex}\n\n")

            f.write("=== Cancer Gene Exclusion (somatic only) ===\n")
            f.write(f"exclude_cancer_genes: {self.exclude_cancer_genes}\n")
            f.write(f"cancer_gene_list_file: {self.cancer_gene_list_file}\n")
            f.write(f"cancer_gene_categories: {self.cancer_gene_categories}\n\n")

            f.write("=== Chromosome X Exclusion ===\n")
            f.write(f"exclude_chrX: {self.exclude_chrX}\n\n")

            f.write("=== Tumor Purity / Ploidy Correction (somatic only) ===\n")
            f.write(f"apply_purity_ploidy_join: {self.apply_purity_ploidy_join}\n")
            f.write(f"purity_ploidy_file: {self.purity_ploidy_file}\n")
            f.write(f"min_tumor_purity: {self.min_tumor_purity}\n")
            f.write(f"max_tumor_ploidy: {self.max_tumor_ploidy}\n\n")

            f.write("=== Additional Confounder Filters ===\n")
            f.write(f"apply_pangolin_splice_filter: {self.apply_pangolin_splice_filter}\n")
            f.write(f"pangolin_score_threshold: {self.pangolin_score_threshold}\n")
            f.write(f"apply_read_count_filter: {self.apply_read_count_filter}\n")
            f.write(f"min_total_reads: {self.min_total_reads}\n")
            f.write(f"apply_mappability_filter: {self.apply_mappability_filter}\n")
            f.write(f"apply_cna_filter: {self.apply_cna_filter}\n\n")

            f.write("=== Frameshift Correction ===\n")
            f.write(f"apply_frameshift_correction: {self.apply_frameshift_correction}\n\n")

            f.write("=== Regression Correction ===\n")
            f.write(f"apply_regression_correction: {self.apply_regression_correction}\n")
            f.write(
                f"regression_separate_by_variant_type: {self.regression_separate_by_variant_type}\n"
            )
            f.write(f"regression_expression_transform: {self.regression_expression_transform}\n")
            f.write(f"regression_preserve_target_mean: {self.regression_preserve_target_mean}\n")
            f.write(f"regression_predictors: {self.regression_predictors}\n\n")

            f.write("=== Data Centering ===\n")
            f.write(f"center_nmd_efficiency: {self.center_nmd_efficiency}\n\n")

            f.write("=== Variant Aggregation ===\n")
            f.write(f"aggregation_method: {self.aggregation_method}\n\n")

            f.write("=== Threshold Filtering ===\n")
            f.write(f"apply_threshold_filter: {self.apply_threshold_filter}\n")
            f.write(f"nmd_efficiency_threshold: {self.nmd_efficiency_threshold}\n\n")

            f.write("=== Normalization ===\n")
            f.write(f"normalize_nmd_efficiency: {self.normalize_nmd_efficiency}\n\n")

            f.write("=== Transcript Length Filtering ===\n")
            f.write(f"apply_transcript_length_filter: {self.apply_transcript_length_filter}\n")
            f.write(f"max_transcript_length: {self.max_transcript_length}\n")
            f.write(f"apply_length_filter_to_val_chrs: {self.apply_length_filter_to_val_chrs}\n")
            f.write(f"apply_length_filter_to_germline: {self.apply_length_filter_to_germline}\n\n")

            f.write("=== Cross-Validation Mode ===\n")
            f.write(f"cv_mode: {self.cv_mode}\n")
