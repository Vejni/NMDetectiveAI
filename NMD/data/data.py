from pathlib import Path
from typing import Dict, Optional
from loguru import logger
from tqdm import tqdm
import pandas as pd
import numpy as np
import pickle
import typer
import shutil
from NMD.config import (
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    INTERIM_DATA_DIR,
    FIGURES_DIR,
    TABLES_DIR,
    OUT_DIR,
)
from NMD.data.transcripts import (
    get_UTR_sequences,
    get_stopcodons,
    create_6track_onehot_sequence,
)
from NMD.data.preprocessing import (
    create_rule_labels,
    impute_rna_halflife,
    remove_somatic_overlap,
    apply_lenient_expression_filter,
    apply_strict_val_expression_filter,
    apply_splice_site_filter,
    apply_vaf_filter,
    apply_frameshift_correction,
    apply_regression_correction,
    center_nmd_efficiency,
    aggregate_variants,
    apply_threshold_filter,
    normalize_nmd_efficiency,
    apply_transcript_length_filter,
    apply_cancer_gene_exclusion,
    apply_chrX_exclusion,
    join_purity_ploidy,
    apply_purity_ploidy_sensitivity_filter,
    apply_pangolin_splice_filter,
    apply_read_count_filter,
    apply_mappability_filter,
    apply_cna_filter,
)
from NMD.data.DatasetConfig import DatasetConfig
from NMD.plots import (
    plot_nmd_efficiency_distributions,
    plot_preprocessing_steps,
)
import os


app = typer.Typer()


def _calculate_preprocessing_stats(df, step_name):
    """
    Calculate statistics for a preprocessing step.

    Args:
        df: DataFrame with processed PTC data
        step_name: Name of the preprocessing step

    Returns:
        Dictionary with statistics
    """
    # Use NMDeff column if it exists, otherwise use ASE_NMD_efficiency_TPM
    nmd_col = "NMDeff" if "NMDeff" in df.columns else "ASE_NMD_efficiency_TPM"

    # Calculate counts
    n_snvs = len(df[df["stopgain"] == "nonsense"])
    n_indels = len(df[df["stopgain"] != "nonsense"])

    # Calculate statistics for different groups
    stats_dict = {
        "step": step_name,
        "n_snvs": n_snvs,
        "n_indels": n_indels,
    }

    # Masks for variant types
    snv_mask = df["stopgain"] == "nonsense"
    indel_mask = df["stopgain"] != "nonsense"

    # Last exon statistics - SNVs
    last_exon_snv_mask = (df["Last_Exon"] == 1) & snv_mask
    if last_exon_snv_mask.sum() > 0:
        last_exon_snv_values = df.loc[last_exon_snv_mask, nmd_col].dropna()
        stats_dict["last_exon_snv_mean"] = last_exon_snv_values.mean()
        stats_dict["last_exon_snv_ci_lower"] = (
            last_exon_snv_values.mean() - 1.96 * last_exon_snv_values.sem()
        )
        stats_dict["last_exon_snv_ci_upper"] = (
            last_exon_snv_values.mean() + 1.96 * last_exon_snv_values.sem()
        )
    else:
        stats_dict["last_exon_snv_mean"] = np.nan
        stats_dict["last_exon_snv_ci_lower"] = np.nan
        stats_dict["last_exon_snv_ci_upper"] = np.nan

    # Last exon statistics - Indels
    last_exon_indel_mask = (df["Last_Exon"] == 1) & indel_mask
    if last_exon_indel_mask.sum() > 0:
        last_exon_indel_values = df.loc[last_exon_indel_mask, nmd_col].dropna()
        stats_dict["last_exon_indel_mean"] = last_exon_indel_values.mean()
        stats_dict["last_exon_indel_ci_lower"] = (
            last_exon_indel_values.mean() - 1.96 * last_exon_indel_values.sem()
        )
        stats_dict["last_exon_indel_ci_upper"] = (
            last_exon_indel_values.mean() + 1.96 * last_exon_indel_values.sem()
        )
    else:
        stats_dict["last_exon_indel_mean"] = np.nan
        stats_dict["last_exon_indel_ci_lower"] = np.nan
        stats_dict["last_exon_indel_ci_upper"] = np.nan

    # Evading groups (any rule triggered) - SNVs
    evading_snv_mask = (
        df[["Last_Exon", "Penultimate_Exon", "Start_Prox", "Long_Exon"]].max(axis=1) == 1
    ) & snv_mask
    if evading_snv_mask.sum() > 0:
        evading_snv_values = df.loc[evading_snv_mask, nmd_col].dropna()
        stats_dict["evading_snv_mean"] = evading_snv_values.mean()
        stats_dict["evading_snv_ci_lower"] = (
            evading_snv_values.mean() - 1.96 * evading_snv_values.sem()
        )
        stats_dict["evading_snv_ci_upper"] = (
            evading_snv_values.mean() + 1.96 * evading_snv_values.sem()
        )
    else:
        stats_dict["evading_snv_mean"] = np.nan
        stats_dict["evading_snv_ci_lower"] = np.nan
        stats_dict["evading_snv_ci_upper"] = np.nan

    # Evading groups (any rule triggered) - Indels
    evading_indel_mask = (
        df[["Last_Exon", "Penultimate_Exon", "Start_Prox", "Long_Exon"]].max(axis=1) == 1
    ) & indel_mask
    if evading_indel_mask.sum() > 0:
        evading_indel_values = df.loc[evading_indel_mask, nmd_col].dropna()
        stats_dict["evading_indel_mean"] = evading_indel_values.mean()
        stats_dict["evading_indel_ci_lower"] = (
            evading_indel_values.mean() - 1.96 * evading_indel_values.sem()
        )
        stats_dict["evading_indel_ci_upper"] = (
            evading_indel_values.mean() + 1.96 * evading_indel_values.sem()
        )
    else:
        stats_dict["evading_indel_mean"] = np.nan
        stats_dict["evading_indel_ci_lower"] = np.nan
        stats_dict["evading_indel_ci_upper"] = np.nan

    # Triggering (no rules triggered) - SNVs
    triggering_snv_mask = (df["NMD_Triggering"] == 1) & snv_mask
    if triggering_snv_mask.sum() > 0:
        triggering_snv_values = df.loc[triggering_snv_mask, nmd_col].dropna()
        stats_dict["triggering_snv_mean"] = triggering_snv_values.mean()
        stats_dict["triggering_snv_ci_lower"] = (
            triggering_snv_values.mean() - 1.96 * triggering_snv_values.sem()
        )
        stats_dict["triggering_snv_ci_upper"] = (
            triggering_snv_values.mean() + 1.96 * triggering_snv_values.sem()
        )
    else:
        stats_dict["triggering_snv_mean"] = np.nan
        stats_dict["triggering_snv_ci_lower"] = np.nan
        stats_dict["triggering_snv_ci_upper"] = np.nan

    # Triggering (no rules triggered) - Indels
    triggering_indel_mask = (df["NMD_Triggering"] == 1) & indel_mask
    if triggering_indel_mask.sum() > 0:
        triggering_indel_values = df.loc[triggering_indel_mask, nmd_col].dropna()
        stats_dict["triggering_indel_mean"] = triggering_indel_values.mean()
        stats_dict["triggering_indel_ci_lower"] = (
            triggering_indel_values.mean() - 1.96 * triggering_indel_values.sem()
        )
        stats_dict["triggering_indel_ci_upper"] = (
            triggering_indel_values.mean() + 1.96 * triggering_indel_values.sem()
        )
    else:
        stats_dict["triggering_indel_mean"] = np.nan
        stats_dict["triggering_indel_ci_lower"] = np.nan
        stats_dict["triggering_indel_ci_upper"] = np.nan

    return stats_dict


def save_and_stats_after_main_filters(df, output_path):
    os.makedirs(output_path.parent, exist_ok=True)

    # log number of variants, SNVs and indels
    n_variants = len(df)
    n_snvs = len(df[df["stopgain"] == "nonsense"])
    n_indels = len(df[df["stopgain"] != "nonsense"])
    logger.info(
        f"Number of variants after initial filters: {n_variants} (SNVs: {n_snvs}, Indels: {n_indels})"
    )

    # log mean NMD efficiency for triggering vs evading groups
    if "NMDeff" in df.columns:
        triggering_mean = df[df["NMD_Triggering"] == 1]["NMDeff"].mean()
        evading_mean = df[
            df[["Last_Exon", "Penultimate_Exon", "Start_Prox", "Long_Exon"]].max(axis=1) == 1
        ]["NMDeff"].mean()
        logger.info(
            f"Mean NMD efficiency - Triggering group: {triggering_mean:.4f}, Evading group: {evading_mean:.4f}"
        )

    df.to_csv(output_path, index=False)
    logger.info(f"Saved intermediate data after initial filters to {output_path}")


def process_PTC_dataset_with_config(
    input_file: Path, output_name: str = None, config: DatasetConfig = None
):
    """
    Process PTC dataset with modular preprocessing pipeline (programmatic API).

    Args:
        input_file: Input filename in RAW_DATA_DIR/PTC/
        output_name: Optional output name (defaults to input_file stem)
        config: DatasetConfig instance (defaults to DatasetConfig())
    """
    if config is None:
        config = DatasetConfig()

    input_file = Path(input_file)
    input_path = RAW_DATA_DIR / "PTC" / input_file
    output_path: Path = (
        PROCESSED_DATA_DIR
        / "PTC"
        / (output_name if output_name else input_path.name.replace(".txt", ""))
    )
    # Use the *output* stem (not input_file.stem) for all intermediate/diagnostic paths below, so
    # that running this with a custom output_name (e.g. the CV dataset builder) never overwrites
    # the original interim/table/plot files for the default dataset name.
    file_stem = output_path.name

    # Determine variant type
    var_type = "somatic" if "somatic" in str(input_file) else "germline"
    if "gtex" in str(input_file).lower():
        var_type = "gtex"

    # Read the input file
    df = pd.read_csv(input_path, sep="\t")
    logger.info(f"Starting preprocessing for {input_file.name}")
    logger.info(f"Number of rows before filtering: {len(df)}")

    # ===== STEP 0: Fill NA values =====
    df["exons_length_postPTC"] = df["exons_length_postPTC"].fillna(0)
    df["exons_length_prePTC"] = df["exons_length_prePTC"].fillna(0)
    df["UTR3s_length"] = df["UTR3s_length"].fillna(0)
    df["UTR5s_length"] = df["UTR5s_length"].fillna(0)
    df = impute_rna_halflife(df)

    # Initialize preprocessing tracking list
    preprocessing_stats = []
    os.makedirs(output_path.parent, exist_ok=True)

    # ===== STEP 1: Create rule labels =====
    df = create_rule_labels(df)

    # Track initial state
    df["NMDeff"] = df["ASE_NMD_efficiency_TPM"]
    preprocessing_stats.append(
        _calculate_preprocessing_stats(df, "Missing Values Imputed and Rule Labels Added")
    )

    # ===== STEP 1b: Cancer gene exclusion (somatic only) =====
    if config.exclude_cancer_genes and var_type == "somatic":
        df = apply_cancer_gene_exclusion(df, config)
        preprocessing_stats.append(_calculate_preprocessing_stats(df, "Cancer Genes Excluded"))

    # ===== STEP 1c: Chromosome X exclusion =====
    if config.exclude_chrX:
        df = apply_chrX_exclusion(df, config)
        preprocessing_stats.append(_calculate_preprocessing_stats(df, "chrX Excluded"))

    # ===== STEP 1d: Tumor purity/ploidy join + sensitivity filter (somatic only) =====
    if config.apply_purity_ploidy_join and var_type == "somatic":
        df = join_purity_ploidy(df, config)
        df = apply_purity_ploidy_sensitivity_filter(df, config)
        preprocessing_stats.append(
            _calculate_preprocessing_stats(df, "Purity/Ploidy Joined+Filtered")
        )

    # ===== STEP 1e: Confounder filter hooks (no-op with a warning if required columns absent) =====
    if config.apply_pangolin_splice_filter:
        df = apply_pangolin_splice_filter(df, config, dataset_stem=input_file.stem)
        preprocessing_stats.append(_calculate_preprocessing_stats(df, "Pangolin Splice Filtered"))
    if config.apply_read_count_filter:
        df = apply_read_count_filter(df, config)
        preprocessing_stats.append(_calculate_preprocessing_stats(df, "Read Count Filtered"))
    if config.apply_mappability_filter:
        df = apply_mappability_filter(df, config)
        preprocessing_stats.append(_calculate_preprocessing_stats(df, "Mappability Filtered"))
    if config.apply_cna_filter and var_type == "somatic":
        df = apply_cna_filter(df, config)
        preprocessing_stats.append(_calculate_preprocessing_stats(df, "CNA Filtered"))

    # ===== STEP 2: Lenient expression/CV filtering (somatic only, all chrs) =====
    if config.apply_expression_filter and var_type == "somatic":
        df = apply_lenient_expression_filter(df, config)
        preprocessing_stats.append(
            _calculate_preprocessing_stats(df, "Expression/CV Filtered (lenient)")
        )

    # ===== STEP 3: Splice site filtering =====
    if config.apply_splice_filter:
        df = apply_splice_site_filter(df, config)
        preprocessing_stats.append(_calculate_preprocessing_stats(df, "Splice Site Filtered"))

    # ===== STEP 4: VAF/MAF filtering (germline TCGA, and optionally GTEx) =====
    if config.apply_vaf_filter and (
        var_type == "germline" or (var_type == "gtex" and config.apply_vaf_filter_to_gtex)
    ):
        df = apply_vaf_filter(df, config)
        preprocessing_stats.append(_calculate_preprocessing_stats(df, "VAF Filtered"))

    # Save intermediate data after split-agnostic filtering steps
    save_and_stats_after_main_filters(
        df, TABLES_DIR / "data" / "PTC" / f"{file_stem}_after_initial_filters.csv"
    )

    # ===== STEP 4b: Strict expression/CV filtering on val chrs (somatic only) =====
    # Skipped in cv_mode since the strict tier hardcodes the single VAL_CHRS holdout, which is
    # incompatible with arbitrary chromosome-based k-fold CV splits chosen at training time.
    if config.apply_expression_filter and var_type == "somatic" and not config.cv_mode:
        df = apply_strict_val_expression_filter(df, config)
        preprocessing_stats.append(
            _calculate_preprocessing_stats(df, "Expression/CV Filtered (strict val chrs)")
        )

    # ===== STEP 5: Remove somatic overlap =====
    if config.somatic_overlap_removal == "remove_from_germline" and var_type != "somatic":
        df = remove_somatic_overlap(df, input_file)
        preprocessing_stats.append(_calculate_preprocessing_stats(df, "Removed Somatic Overlaps"))
    elif config.somatic_overlap_removal == "remove_from_somatic" and var_type == "somatic":
        df = remove_somatic_overlap(df, input_file)
        preprocessing_stats.append(_calculate_preprocessing_stats(df, "Removed Germline Overlaps"))

    # ===== STEP 6: Frameshift correction =====
    if config.apply_frameshift_correction:
        df = apply_frameshift_correction(df)
        df["NMDeff"] = df["ASE_NMD_efficiency_TPM"]
        preprocessing_stats.append(_calculate_preprocessing_stats(df, "FS Corrected"))

    # ===== STEP 7: Get UTR sequences and stop codons =====
    df = get_UTR_sequences(df)
    df = get_stopcodons(df)
    preprocessing_stats.append(
        _calculate_preprocessing_stats(df, "UTR Sequences and Stop Codons Added")
    )

    # ===== STEP 8: Center NMD values =====
    if config.center_nmd_efficiency:
        df = center_nmd_efficiency(df)
        df["NMDeff"] = df["ASE_NMD_efficiency_TPM"]
        preprocessing_stats.append(_calculate_preprocessing_stats(df, "Centered"))

    # ===== STEP 9: Regression correction =====
    if config.apply_regression_correction:
        df = apply_regression_correction(df, config)
        df["NMDeff"] = df["ASE_NMD_efficiency_TPM"]
        preprocessing_stats.append(_calculate_preprocessing_stats(df, "Regression Corrected"))

    # ===== STEP 10: Aggregate variants =====
    df = aggregate_variants(df, config)
    df["NMDeff"] = df["ASE_NMD_efficiency_TPM"]
    preprocessing_stats.append(_calculate_preprocessing_stats(df, "Grouped"))

    # ===== STEP 11: Threshold filtering =====
    if config.apply_threshold_filter:
        df = apply_threshold_filter(df, config)
        preprocessing_stats.append(
            _calculate_preprocessing_stats(
                df, f"Threshold Filtered {config.nmd_efficiency_threshold}"
            )
        )

    # ===== STEP 12: Transcript length filtering =====
    if config.apply_transcript_length_filter:
        df = apply_transcript_length_filter(df, var_type, config)
        preprocessing_stats.append(
            _calculate_preprocessing_stats(df, "Transcript Length Filtered")
        )

    # ===== STEP 13: Normalization =====
    # Save plots before normalization
    plot_output_dir = FIGURES_DIR / "data" / "PTC"
    os.makedirs(plot_output_dir, exist_ok=True)
    plot_output_path = plot_output_dir / f"{file_stem}_nmd_distributions.png"
    df["NMDeff"] = df["ASE_NMD_efficiency_TPM"]
    plot_nmd_efficiency_distributions(df, plot_output_path)

    if config.normalize_nmd_efficiency:
        df = normalize_nmd_efficiency(df)

        # Save plots after normalization
        plot_output_path = plot_output_dir / f"{file_stem}_nmd_distributions_norm.png"
        df["NMDeff"] = df["NMDeff_Norm"]
        plot_nmd_efficiency_distributions(df, plot_output_path)

        preprocessing_stats.append(_calculate_preprocessing_stats(df, "Normalized"))

    # Reset NMDeff for saving
    df["NMDeff"] = df["ASE_NMD_efficiency_TPM"]

    # ===== Save preprocessing statistics and plots =====
    preprocessing_df = pd.DataFrame(preprocessing_stats)
    preprocessing_table_dir = TABLES_DIR / "data" / "PTC"
    os.makedirs(preprocessing_table_dir, exist_ok=True)
    preprocessing_table_path = preprocessing_table_dir / f"{file_stem}_preprocessing_stats.csv"
    preprocessing_df.to_csv(preprocessing_table_path, index=False)
    logger.info(f"Saved preprocessing statistics to {preprocessing_table_path}")

    # Plot preprocessing steps
    preprocessing_plot_path = plot_output_dir / f"{file_stem}_preprocessing_steps.png"
    plot_preprocessing_steps(preprocessing_df, preprocessing_plot_path)

    # Keep an experiment-local copy of every preprocessing artifact so the training output is
    # self-contained. The legacy reports/ copies remain for manuscript-facing inspection.
    if config.run_output_dir is not None:
        run_preprocessing_dir = Path(config.run_output_dir) / "preprocessing"
        run_preprocessing_dir.mkdir(parents=True, exist_ok=True)
        for artifact_path in [
            preprocessing_table_path,
            preprocessing_plot_path,
            plot_output_dir / f"{file_stem}_nmd_distributions.png",
            plot_output_dir / f"{file_stem}_nmd_distributions_norm.png",
        ]:
            if artifact_path.exists():
                shutil.copy2(artifact_path, run_preprocessing_dir / artifact_path.name)

    # ===== Summary statistics =====
    logger.info(f"Number of stopgain variants: {len(df[df['stopgain'] == 'nonsense'])}")
    logger.info(f"Number of frameshift variants: {len(df[df['stopgain'] != 'nonsense'])}")
    logger.info(f"Longest transcript length: {df['transcript_length'].max()}")

    # ===== Save interim data =====
    interim_output_path = INTERIM_DATA_DIR / "PTC" / f"{file_stem}.csv"
    os.makedirs(interim_output_path.parent, exist_ok=True)
    df.to_csv(interim_output_path, index=False)

    # ===== Save processed data =====
    processed_columns = [
        "gene_id",
        "transcript_id",
        "chr",
        "start_pos",
        "Ref",
        "Alt",
        "count",
        "PTC_CDS_pos",
        "Last_Exon",
        "Penultimate_Exon",
        "Start_Prox",
        "Long_Exon",
        "InLastExon",
        "50ntToLastEJ",
        "DistanceToStart",
        "ExonLength",
        "PTC_EJC_dist",
        "DistanceToWTStop",
        "RNAHalfLife",
        "normal_stop_codon_CDS_pos",
        "NMDeff",
    ]
    if config.normalize_nmd_efficiency:
        processed_columns.append("NMDeff_Norm")
    if "VAF" in df.columns:
        processed_columns.append("VAF")
    df[processed_columns].to_csv(f"{output_path}.csv", index=False)

    # ===== Create and save sequences =====
    seqs_original = []
    for i in tqdm(range(len(df)), desc="Processing variants"):
        row = df.iloc[i]
        seq_original = create_6track_onehot_sequence(row)
        seqs_original.append(seq_original.T)

    with open(f"{output_path}.pkl", "wb") as f:
        pickle.dump(seqs_original, f)

    # ===== Save preprocessing configuration =====
    config_output_path = Path(f"{output_path}_preprocessing_config.txt")
    config.save_to_file(config_output_path)
    if config.run_output_dir is not None:
        run_preprocessing_dir = Path(config.run_output_dir) / "preprocessing"
        shutil.copy2(config_output_path, run_preprocessing_dir / config_output_path.name)
    logger.info(f"Saved preprocessing configuration to {config_output_path}")

    logger.info(f"Preprocessing complete. Saved to {output_path}")


@app.command()
def process_PTC_dataset(input_file: str = "somatic_TCGA.txt", output_name: str = None):
    """
    Process PTC dataset with default preprocessing configuration (CLI command).

    Args:
        input_file: Input filename in RAW_DATA_DIR/PTC/
        output_name: Optional output name (defaults to input_file stem)
    """
    process_PTC_dataset_with_config(Path(input_file), output_name)


@app.command()
def all():
    """Process all three PTC datasets with default configuration."""
    process_PTC_dataset_with_config(Path("somatic_TCGA.txt"))
    process_PTC_dataset_with_config(Path("germline_TCGA.txt"))
    process_PTC_dataset_with_config(Path("GTEx.txt"))


from NMD.data.experiment_configs import (
    EXPERIMENT_SPECS,
    FINAL_MODEL_SPECS,
    HISTORICAL_HOLDOUT_CHRS,
    PHASE1_EXPERIMENTS,
    PHASE1_EXPERIMENT_SPECS,
    PHASE2_EXPERIMENT_SPECS,
    PHASE3_EXPERIMENTS,
    PHASE3_EXPERIMENT_SPECS,
    cv_dataset_config,
)


@app.command()
def list_cv_experiment_presets():
    """Print all named Phase 1/2/3/final experiment specifications."""
    for phase, specs in [
        ("Phase 1", PHASE1_EXPERIMENT_SPECS),
        ("Phase 2", PHASE2_EXPERIMENT_SPECS),
        ("Phase 3", PHASE3_EXPERIMENT_SPECS),
        ("Final", FINAL_MODEL_SPECS),
    ]:
        logger.info(f"=== {phase} ===")
        for name, spec in specs.items():
            logger.info(
                f"{name}: germline_training={spec['include_germline_training']}; "
                f"overrides={spec['overrides'] or '(none)'}; {spec['description']}"
            )


@app.command()
def build_final_datasets():
    """Regenerate the three main PTC datasets with the final no-TPM configuration."""
    experiment_name = "phase3_profile_aware_no_tpm_chr1_chr17"
    overrides = dict(EXPERIMENT_SPECS[experiment_name]["overrides"])
    for input_file, output_name in [
        ("somatic_TCGA.txt", "somatic_TCGA"),
        ("germline_TCGA.txt", "germline_TCGA"),
        ("GTEx.txt", "GTEx"),
    ]:
        process_PTC_dataset_with_config(
            Path(input_file),
            output_name,
            DatasetConfig(**overrides),
        )


@app.command()
def build_common_driver_evaluation_dataset():
    """Build final-filtered somatic common drivers for evaluation only.

    This dataset preserves all final preprocessing choices but retains common
    mutational cancer drivers that were excluded from somatic model training.
    """
    experiment_name = "phase3_profile_aware_no_tpm_chr1_chr17"
    overrides = dict(EXPERIMENT_SPECS[experiment_name]["overrides"])
    overrides["exclude_cancer_genes"] = False
    process_PTC_dataset_with_config(
        Path("somatic_TCGA.txt"),
        "somatic_TCGA_common_driver_eval",
        DatasetConfig(**overrides),
    )


def _build_phase1_experiment_impl(experiment_name: str) -> dict:
    """
    Build one Phase 1 CV experiment end-to-end. Somatic TCGA is always processed as (or into)
    the training set. germline_TCGA and GTEx are processed as fully held-out evaluation sets,
    UNLESS `experiment_name` is in CV_EXPERIMENTS_WITH_GERMLINE_TRAINING, in which case germline
    TCGA is instead combined into the training set (and only GTEx remains a separate held-out
    eval set; germline performance is then read off each fold's own held-out rows, tagged by the
    `source` column).

    Returns a small dict describing the resulting dataset names (mostly for logging/debugging;
    `train_ptc_cv` re-derives the same names from `experiment_name` directly).
    """
    if experiment_name not in EXPERIMENT_SPECS:
        raise ValueError(
            f"Unknown experiment_name '{experiment_name}'. Available: {list(EXPERIMENT_SPECS)}"
        )

    spec = EXPERIMENT_SPECS[experiment_name]
    overrides = dict(spec["overrides"])
    include_germline_training = spec["include_germline_training"]
    representative_chromosome_cv = spec.get("representative_chromosome_cv", False)
    cv_safe_preprocessing = spec.get("cv_safe_preprocessing", False)

    somatic_name = f"somatic_TCGA_cv_{experiment_name}"
    germline_name = f"germline_TCGA_cv_{experiment_name}"
    gtex_name = f"GTEx_cv_{experiment_name}"

    run_output_dir = OUT_DIR / "PTC" / f"CV5fold_{experiment_name}"
    if representative_chromosome_cv or cv_safe_preprocessing:
        somatic_config = cv_dataset_config(**overrides, run_output_dir=run_output_dir)
    else:
        # Phase 2/3 reproduce the original train/validation configuration: the historical
        # chr1+chr17-specific strict expression filter and validation-chromosome handling remain
        # active. Only Phase 1 needs cv_mode because it evaluates alternative chromosome groups.
        somatic_config = DatasetConfig(**overrides, run_output_dir=run_output_dir)
    process_PTC_dataset_with_config(Path("somatic_TCGA.txt"), somatic_name, somatic_config)

    if include_germline_training:
        # Trained on with the same settings as somatic, minus cancer-gene exclusion (germline
        # variants aren't under clonal/cancer selection the way somatic ones are).
        germline_overrides = {k: v for k, v in overrides.items() if k != "exclude_cancer_genes"}
        if representative_chromosome_cv or cv_safe_preprocessing:
            germline_config = cv_dataset_config(
                **germline_overrides, run_output_dir=run_output_dir
            )
        else:
            germline_config = DatasetConfig(**germline_overrides, run_output_dir=run_output_dir)
    else:
        # Eval-only: apply only settings meaningful for a held-out eval set. Deliberately keep
        # chrX in (so it can be stratified in eval) and skip cv_mode/length-filter/cancer-gene/
        # purity-ploidy, which are training-set-specific concerns.
        eval_keys = {
            "retain_singletons",
            "apply_pangolin_splice_filter",
            "pangolin_score_threshold",
            "apply_mappability_filter",
        }
        germline_overrides = {k: v for k, v in overrides.items() if k in eval_keys}
        germline_config = DatasetConfig(**germline_overrides, run_output_dir=run_output_dir)
    process_PTC_dataset_with_config(Path("germline_TCGA.txt"), germline_name, germline_config)

    gtex_eval_keys = {
        "retain_singletons",
        "apply_vaf_filter_to_gtex",
        "apply_pangolin_splice_filter",
        "pangolin_score_threshold",
        "apply_mappability_filter",
        "regression_predictors",
        "regression_expression_transform",
        "regression_preserve_target_mean",
    }
    gtex_overrides = {k: v for k, v in overrides.items() if k in gtex_eval_keys}
    gtex_config = DatasetConfig(**gtex_overrides, run_output_dir=run_output_dir)
    process_PTC_dataset_with_config(Path("GTEx.txt"), gtex_name, gtex_config)

    training_dataset_name = somatic_name
    if include_germline_training:
        combined_name = f"combined_train_soma_germline_{experiment_name}"
        somatic_path = PROCESSED_DATA_DIR / "PTC" / somatic_name
        germline_path = PROCESSED_DATA_DIR / "PTC" / germline_name
        combined_path = PROCESSED_DATA_DIR / "PTC" / combined_name

        somatic_df = pd.read_csv(f"{somatic_path}.csv")
        somatic_df["source"] = "somatic"
        germline_df = pd.read_csv(f"{germline_path}.csv")
        germline_df["source"] = "germline"

        with open(f"{somatic_path}.pkl", "rb") as f:
            somatic_seqs = pickle.load(f)
        with open(f"{germline_path}.pkl", "rb") as f:
            germline_seqs = pickle.load(f)

        combined_df = pd.concat([somatic_df, germline_df], ignore_index=True)
        combined_seqs = list(somatic_seqs) + list(germline_seqs)
        assert len(combined_df) == len(
            combined_seqs
        ), f"Row/sequence count mismatch after concatenation: {len(combined_df)} vs {len(combined_seqs)}"

        combined_df.to_csv(f"{combined_path}.csv", index=False)
        with open(f"{combined_path}.pkl", "wb") as f:
            pickle.dump(combined_seqs, f)

        logger.success(
            f"[{experiment_name}] combined training set: {len(somatic_df)} somatic + "
            f"{len(germline_df)} germline = {len(combined_df)} rows -> {combined_path}.csv/.pkl"
        )
        training_dataset_name = combined_name
        logger.info(f"[{experiment_name}] GTEx held out purely for evaluation -> {gtex_name}")
    else:
        logger.info(
            f"[{experiment_name}] training on somatic only ({somatic_name}); germline_TCGA "
            f"({germline_name}) and GTEx ({gtex_name}) held out purely for evaluation"
        )

    return {
        "training_dataset_name": training_dataset_name,
        "germline_eval_dataset_name": germline_name,
        "gtex_eval_dataset_name": gtex_name,
        "germline_in_training": include_germline_training,
    }


@app.command()
def build_cv_experiment(experiment_name: str = "baseline"):
    """
    Build one named Phase 1/2/3/final CV experiment end-to-end (run
    `list-cv-experiment-presets` for the full list). Produces uniquely-named outputs so multiple
    experiments never collide:
        PROCESSED_DATA_DIR/PTC/somatic_TCGA_cv_<experiment_name>.{csv,pkl}
        PROCESSED_DATA_DIR/PTC/germline_TCGA_cv_<experiment_name>.{csv,pkl}
        PROCESSED_DATA_DIR/PTC/GTEx_cv_<experiment_name>.{csv,pkl}
        PROCESSED_DATA_DIR/PTC/combined_train_soma_germline_<experiment_name>.{csv,pkl}
            (only for experiment_name="add_germline_training")

    Follow up with:
        python main.py train train-ptc-cv --experiment-name <experiment_name>
    which auto-derives the matching dataset names and keeps model/plot/prediction outputs in
    their own OUT_DIR/PTC/CV5fold_<experiment_name>/ subdirectory, with per-fold wandb runs
    named PTC_CV5fold_<experiment_name>_foldN.
    """
    _build_phase1_experiment_impl(experiment_name)


if __name__ == "__main__":
    app()
