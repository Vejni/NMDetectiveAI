"""Named PTC preprocessing and training experiment specifications."""

from NMD.data.DatasetConfig import DatasetConfig


# The historical published split has been encoded as chr1+chr17 since the first version of this
# codebase. Review notes mention chr1+chr20; keep both as explicit diagnostics in Phase 1 rather
# than silently assuming which manuscript version is the source of truth.
HISTORICAL_HOLDOUT_CHRS = ["chr1", "chr17"]
REVIEW_NOTED_HOLDOUT_CHRS = ["chr1", "chr20"]


def cv_dataset_config(**overrides) -> DatasetConfig:
    """Create preprocessing settings safe for arbitrary chromosome CV splits."""
    defaults = dict(cv_mode=True, apply_length_filter_to_val_chrs=True)
    defaults.update(overrides)
    return DatasetConfig(**defaults)


PHASE1_EXPERIMENT_SPECS = {
    "phase1_somatic_5fold": {
        "include_germline_training": False,
        "representative_chromosome_cv": True,
        "overrides": {},
        "description": "5-fold balanced chromosome CV on somatic TCGA only.",
    },
}

PHASE2_EXPERIMENT_SPECS = {
    "phase2_v1_baseline": {
        "include_germline_training": False,
        "overrides": {},
        "description": "Version-1-style somatic-only baseline for fixed-split PE profile attribution.",
    },
    "phase2_add_germline": {
        "include_germline_training": True,
        "overrides": {},
        "description": "Add TCGA germline PTCs to somatic training; GTEx remains held out.",
    },
    "phase2_cancer_gene_exclusion": {
        "include_germline_training": True,
        "overrides": {"exclude_cancer_genes": True},
        "description": "Phase2 exclude common mutational cancer drivers.",
    },
    "phase2_retain_singletons": {
        "include_germline_training": True,
        "overrides": {
            "exclude_cancer_genes": True,
            "retain_singletons": True,
        },
        "description": "Phase2 retain germline/GTEx singletons.",
    },
    "phase2_chrX_exclusion": {
        "include_germline_training": True,
        "overrides": {
            "exclude_cancer_genes": True,
            "retain_singletons": True,
            "exclude_chrX": True,
        },
        "description": "Phase2 chrX exclusion.",
    },
    "phase2_mappability_filter": {
        "include_germline_training": True,
        "overrides": {
            "exclude_cancer_genes": True,
            "retain_singletons": True,
            "exclude_chrX": True,
            "apply_mappability_filter": True,
        },
        "description": "Phase2 CRG high-mappability filter.",
    },
    "phase2_pangolin_filter": {
        "include_germline_training": True,
        "overrides": {
            "exclude_cancer_genes": True,
            "retain_singletons": True,
            "exclude_chrX": True,
            "apply_mappability_filter": True,
            "apply_pangolin_splice_filter": True,
        },
        "description": "Phase2 Pangolin splice filter.",
    },
}

PHASE3_BASE_OVERRIDES = PHASE2_EXPERIMENT_SPECS["phase2_pangolin_filter"]["overrides"]
PHASE3_EXPERIMENT_SPECS = {
    "phase3_no_regression": {
        "include_germline_training": True,
        "overrides": {
            **PHASE3_BASE_OVERRIDES,
            "apply_regression_correction": False,
        },
        "description": "Phase2 final inclusions/exclusions with no regression correction (raw NMDeff).",
    },
    "phase3_tissue_pcs_regression": {
        "include_germline_training": True,
        "overrides": {
            **PHASE3_BASE_OVERRIDES,
            "regression_predictors": ["tissue_PCs"],
        },
        "description": "Phase2 final inclusions/exclusions with tissue-PC regression.",
    },
    "phase3_current_regression": {
        "include_germline_training": True,
        "overrides": PHASE3_BASE_OVERRIDES,
        "description": "Phase2 final inclusions/exclusions with current expression/CV regression.",
    },
    "phase3_purity_regression": {
        "include_germline_training": True,
        "overrides": {
            **PHASE3_BASE_OVERRIDES,
            "apply_purity_ploidy_join": True,
            "regression_predictors": [
                "tissue_PCs",
                "coeff_var",
                "median_TPM_exp_transcript",
                "purity",
                "ploidy",
            ],
        },
        "description": "Phase3 current regression + tumor purity/ploidy.",
    },
    "phase3_purity_regression_no_pangolin": {
        "include_germline_training": True,
        "overrides": {
            **PHASE3_BASE_OVERRIDES,
            "apply_pangolin_splice_filter": False,
            "apply_purity_ploidy_join": True,
            "regression_predictors": [
                "tissue_PCs",
                "coeff_var",
                "median_TPM_exp_transcript",
                "purity",
                "ploidy",
            ],
        },
        "description": "Phase3 purity/ploidy regression without Pangolin splice filtering.",
    },
    "phase3_purity_regression_no_pangolin_no_mappability_chr1_chr20": {
        "include_germline_training": True,
        "holdout_chrs": REVIEW_NOTED_HOLDOUT_CHRS,
        "cv_safe_preprocessing": True,
        "overrides": {
            **PHASE3_BASE_OVERRIDES,
            "apply_pangolin_splice_filter": False,
            "apply_mappability_filter": False,
            "apply_purity_ploidy_join": True,
            "regression_predictors": [
                "tissue_PCs",
                "coeff_var",
                "median_TPM_exp_transcript",
                "purity",
                "ploidy",
            ],
        },
        "description": "Current Phase3 purity/ploidy filters without mappability filtering, validated on chr1 and chr20.",
    },
    "phase3_final_filters_chr1_chr20": {
        "include_germline_training": True,
        "holdout_chrs": REVIEW_NOTED_HOLDOUT_CHRS,
        "cv_safe_preprocessing": True,
        "overrides": {
            **PHASE3_BASE_OVERRIDES,
            "apply_pangolin_splice_filter": False,
            "apply_purity_ploidy_join": True,
            "regression_predictors": [
                "tissue_PCs",
                "coeff_var",
                "median_TPM_exp_transcript",
                "purity",
                "ploidy",
            ],
        },
        "description": "Phase3 final no-Pangolin filters with purity/ploidy regression, validated on chr1 and chr20.",
    },
    "phase3_profile_aware_chr1_chr17": {
        "include_germline_training": True,
        "holdout_chrs": HISTORICAL_HOLDOUT_CHRS,
        "overrides": {
            **PHASE3_BASE_OVERRIDES,
            "apply_pangolin_splice_filter": False,
            "apply_purity_ploidy_join": True,
            "regression_predictors": [
                "tissue_PCs",
                "coeff_var",
                "median_TPM_exp_transcript",
                "purity",
                "ploidy",
            ],
        },
        "description": "Phase3 purity/ploidy no-Pangolin chr1/chr17 control with uniform sampling and PE diagnostics.",
    },
    "phase3_purity_regression_no_pangolin_ensemble": {
        "include_germline_training": True,
        "representative_chromosome_cv": True,
        "overrides": {
            **PHASE3_BASE_OVERRIDES,
            "apply_pangolin_splice_filter": False,
            "apply_purity_ploidy_join": True,
            "regression_predictors": [
                "tissue_PCs",
                "coeff_var",
                "median_TPM_exp_transcript",
                "purity",
                "ploidy",
            ],
        },
        "description": "Normalized Phase3 purity/ploidy model without Pangolin filtering, trained on five representative chromosome holdouts for ensembling.",
    },
    "phase3_purity_regression_no_pangolin_original_scale": {
        "include_germline_training": True,
        "train_normalize": False,
        "overrides": {
            **PHASE3_BASE_OVERRIDES,
            "apply_pangolin_splice_filter": False,
            "apply_purity_ploidy_join": True,
            "regression_predictors": [
                "tissue_PCs",
                "coeff_var",
                "median_TPM_exp_transcript",
                "purity",
                "ploidy",
            ],
            "regression_preserve_target_mean": True,
            "center_nmd_efficiency": False,
            "normalize_nmd_efficiency": False,
        },
        "description": "Phase3 purity/ploidy regression without Pangolin filtering, retaining mean-preserved original-scale labels.",
    },
    "phase3_purity_regression_no_pangolin_log_expression": {
        "include_germline_training": True,
        "overrides": {
            **PHASE3_BASE_OVERRIDES,
            "apply_pangolin_splice_filter": False,
            "apply_purity_ploidy_join": True,
            "regression_expression_transform": "log1p",
            "regression_predictors": [
                "tissue_PCs",
                "coeff_var",
                "median_TPM_exp_transcript",
                "purity",
                "ploidy",
            ],
        },
        "description": "Phase3 purity/ploidy regression without Pangolin filtering, using log1p TPM regression.",
    },
    "phase3_vaf_regression": {
        "include_germline_training": True,
        "overrides": {
            **PHASE3_BASE_OVERRIDES,
            "regression_predictors": [
                "tissue_PCs",
                "coeff_var",
                "median_TPM_exp_transcript",
                "purity",
                "ploidy",
                "VAF",
            ],
        },
        "description": "Phase3 current regression + VAF covariate.",
    },
    "phase3_half_life_regression": {
        "include_germline_training": True,
        "overrides": {
            **PHASE3_BASE_OVERRIDES,
            "regression_predictors": [
                "tissue_PCs",
                "coeff_var",
                "median_TPM_exp_transcript",
                "purity",
                "ploidy",
                "VAF",
                "RNAHalfLife",
            ],
        },
        "description": "Phase3 current regression + RNA half-life.",
    },
    "phase3_half_life_cds_length_regression": {
        "include_germline_training": True,
        "overrides": {
            **PHASE3_BASE_OVERRIDES,
            "regression_predictors": [
                "tissue_PCs",
                "coeff_var",
                "median_TPM_exp_transcript",
                "purity",
                "ploidy",
                "VAF",
                "RNAHalfLife",
                "PTC_CDS_exon_length",
                "PTC_CDS_exon_num",
            ],
        },
        "description": "Phase3 current regression + RNA half-life/CDS exon geometry.",
    },
    "phase3_profile_aware_no_tpm_chr1_chr17": {
        "include_germline_training": True,
        "holdout_chrs": HISTORICAL_HOLDOUT_CHRS,
        "overrides": {
            **PHASE3_BASE_OVERRIDES,
            "apply_pangolin_splice_filter": False,
            "apply_purity_ploidy_join": True,
            "regression_predictors": [
                "tissue_PCs",
                "purity",
                "ploidy",
            ],
        },
        "description": (
            "Phase3 profile-aware chr1/chr17 control without "
            "median transcript TPM regression."
        ),
    },
}

FINAL_MODEL_SPECS = {
    "NMDetective-AIv2": {
        "include_germline_training": True,
        "overrides": PHASE3_BASE_OVERRIDES,
        "description": "Final revision model with selected Phase 2 inclusion/exclusion settings and current regression.",
    },
    "NMDetective-AIv2_raw_scale": {
        "include_germline_training": True,
        "train_normalize": False,
        "overrides": {
            **PHASE3_BASE_OVERRIDES,
            "center_nmd_efficiency": False,
            "apply_regression_correction": False,
            "apply_threshold_filter": False,
            "normalize_nmd_efficiency": False,
        },
        "description": "Final revision inclusions/exclusions, predicting original-scale uncentered/unfiltered/unregressed NMDeff.",
    },
}

EXPERIMENT_SPECS = {
    **PHASE1_EXPERIMENT_SPECS,
    **PHASE2_EXPERIMENT_SPECS,
    **PHASE3_EXPERIMENT_SPECS,
    **FINAL_MODEL_SPECS,
}
PHASE1_EXPERIMENTS = list(PHASE1_EXPERIMENT_SPECS)
PHASE2_EXPERIMENTS = list(PHASE2_EXPERIMENT_SPECS)
PHASE3_EXPERIMENTS = list(PHASE3_EXPERIMENT_SPECS)
