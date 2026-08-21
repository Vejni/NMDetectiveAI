import torch
import shutil
from pathlib import Path
from typing import Optional
import pandas as pd
import wandb
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import typer
from loguru import logger
from genome_kit import Genome

from NMD.config import (
    OUT_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    SEED,
    WANDB_PROJECT,
    GENCODE_VERSION,
    VAL_CHRS,
)
from NMD.modeling.TrainerConfig import TrainerConfig
from NMD.modeling.Trainer import Trainer
from NMD.modeling.evaluation import (
    ModelEvaluator,
    DMSEvaluator,
    add_reference_model_predictions,
    compute_pooled_pe_agreement,
    compute_stratified_ptc_metrics,
    evaluate_dms_pe_agreement,
    load_ptc_model,
    predict_on_dataset,
)
from NMD.modeling.SequenceDataset import SequenceDataset
from NMD.modeling.features import (
    setup_data,
    get_gene_cv_splits,
    get_chromosome_holdout_split,
    get_representative_chromosome_splits,
    load_data,
)
from NMD.utils import collate_fn, copy_preprocessing_configs
from NMD.plots import (
    plot_predictions,
    plot_gene_ptc_fitness,
    plot_gene_metrics_distribution,
    plot_LE_predictions,
    plot_PE_predictions,
)

app = typer.Typer()


def _generate_run_name(train_type: str, pretrained_model_path: Optional[Path] = None) -> str:
    """Generate standardized run names."""
    if pretrained_model_path:
        model_suffix = pretrained_model_path.stem.replace(".pt", "")
        return f"{train_type}_from_{model_suffix}"
    return train_type


def _setup_wandb_and_trainer(
    config: TrainerConfig,
    run_name: str,
    train_type: str,
    mode: str = "",
    init_wandb: bool = True,
) -> Trainer:
    """Setup wandb and trainer with consistent configuration."""
    if init_wandb and not wandb.run:
        wandb.init(project=WANDB_PROJECT, config=config.__dict__, name=run_name)
    return Trainer(config, train_type, mode)


@app.command()
def train_ptc(
    pretrained_model_path: Optional[Path] = None,
    max_eval_steps: int = 500,
    normalize: bool = True,
    input_file: str = "somatic_TCGA",
):
    """Fine-tune Orthrus model for NMD efficiency prediction on PTC/TCGA data."""
    config = TrainerConfig()
    config.normalize = normalize
    config.max_steps = max_eval_steps * config.eval_every_steps
    config.pretrained_model_path = pretrained_model_path

    train_type = "PTC"
    run_name = _generate_run_name(train_type, pretrained_model_path)
    data_path = PROCESSED_DATA_DIR / "PTC" / input_file

    # Setup trainer and data
    trainer = _setup_wandb_and_trainer(config, run_name, train_type, "")
    train_loader, val_loader, _, _ = setup_data(
        data_path, config.batch_size, "PTC", normalize=normalize
    )

    # Train model
    model_path = trainer.train_step_based(train_loader, val_loader)

    # Copy all preprocessing configurations to model output directory
    copy_preprocessing_configs(model_path.parent, PROCESSED_DATA_DIR)

    # Comprehensive evaluation with subset analysis
    evaluator = ModelEvaluator(model_path, config)
    evaluator.evaluate_all_ptc_datasets()

    # Evaluate on PE dataset
    logger.info("Evaluating on DMS datasets")
    evaluator.evaluate_dms_dataset(
        PROCESSED_DATA_DIR / "DMS_PE" / "fitness.csv", dataset_name="PE"
    )
    evaluator.evaluate_dms_dataset(
        PROCESSED_DATA_DIR / "DMS_LE" / "fitness.csv", dataset_name="LE"
    )
    evaluator.evaluate_dms_dataset(
        PROCESSED_DATA_DIR / "DMS_SP" / "fitness.csv", dataset_name="SP"
    )

    wandb.finish()
    logger.success(f"PTC training complete. Model saved to {model_path}")


@app.command()
def evaluate_representative_chromosome_splits(
    dataset_name: str = "somatic_TCGA",
    model_path: Path = MODELS_DIR / "NMDetectiveAI_fin.pt",
    include_historical: bool = True,
):
    """Evaluate the existing NMDetectiveAI on five fixed chromosome validation subsets.

    The first subset is `chr1+chr20`; four deterministic chromosome groups balance the remaining
    variants by count. No model is trained. The historical `chr1+chr17` holdout is also evaluated
    by default, allowing the original validation performance to be placed against the new five
    subset distribution.
    """
    config = TrainerConfig()
    config.normalize = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = PROCESSED_DATA_DIR / "PTC" / dataset_name
    sequences, metadata = load_data(data_path)
    splits = get_representative_chromosome_splits(metadata)
    if include_historical:
        splits.append(
            get_chromosome_holdout_split(
                metadata, ["chr1", "chr17"], label="historical_chr1_chr17"
            )
        )

    output_dir = OUT_DIR / "PTC" / "phase1_representative_splits"
    output_dir.mkdir(parents=True, exist_ok=True)
    model = load_ptc_model(model_path, config, device)
    label_col = "NMDeff_Norm"

    wandb.init(
        project=WANDB_PROJECT,
        name="PTC_phase1_representative_chromosome_splits",
        config={"dataset": dataset_name, "model_path": str(model_path), "n_splits": len(splits)},
    )

    all_predictions = []
    all_metrics = []
    split_rows = []
    for split in splits:
        indices = metadata.index[metadata["chr"].isin(split["test_chrs"])].tolist()
        subset = metadata.loc[indices].reset_index(drop=True)
        subset_sequences = [sequences[i] for i in indices]
        predictions, _ = predict_on_dataset(model, subset_sequences, subset, label_col, device)
        subset["predictions"] = predictions
        subset["split"] = split["fold"]
        subset["test_chrs"] = ",".join(split["test_chrs"])
        all_predictions.append(subset)

        metrics = compute_stratified_ptc_metrics(subset, label_col)
        metrics["split"] = split["fold"]
        all_metrics.append(metrics)
        split_rows.append(
            {
                "split": split["fold"],
                "test_chrs": ",".join(split["test_chrs"]),
                "n_test": len(subset),
                "test_fraction": len(subset) / len(metadata),
            }
        )

        for row in metrics.to_dict("records"):
            subset_name = str(row.pop("subset")).replace("/", "_").replace(" ", "_")
            wandb.log(
                {
                    f"evaluation/{split['fold']}/{subset_name}/{key}": value
                    for key, value in row.items()
                    if pd.notna(value)
                }
            )

    predictions_df = pd.concat(all_predictions, ignore_index=True)
    metrics_df = pd.concat(all_metrics, ignore_index=True)
    predictions_df.to_csv(output_dir / "predictions.csv", index=False)
    metrics_df.to_csv(output_dir / "stratified_metrics.csv", index=False)
    pd.DataFrame(split_rows).to_csv(output_dir / "split_summary.csv", index=False)
    wandb.log({"split_summary": wandb.Table(dataframe=pd.DataFrame(split_rows))})
    wandb.finish()
    logger.success(f"Representative split evaluation saved to {output_dir}")


@app.command()
def train_ptc_cv(
    experiment_name: str = "baseline",
    n_splits: int = 5,
    dataset_name: Optional[str] = None,
    germline_dataset_name: Optional[str] = None,
    gtex_dataset_name: Optional[str] = None,
    pretrained_model_path: Optional[Path] = None,
    max_eval_steps: int = 500,
    reference_model_path: Optional[Path] = MODELS_DIR / "NMDetectiveAI.pt",
    freeze_encoder: bool = False,
    random_init: bool = False,
    run_name: Optional[str] = None,
):
    """
    Chromosome-based k-fold CV training for the Phase 1 ablation study (R1#1: replaces the
    single, arbitrary chr1/chr17 holdout). `baseline` trains on somatic TCGA only; every other
    preset trains on somatic TCGA (+ one changed setting) unless `experiment_name` is
    "add_germline_training" (see CV_EXPERIMENTS_WITH_GERMLINE_TRAINING in NMD/data/data.py), in
    which case germline TCGA is combined into the training set instead of being a separate
    held-out eval set.

    Run `python main.py dataset build-cv-experiment --experiment-name {experiment_name}` first
    (see CV_EXPERIMENT_PRESETS in NMD/data/data.py, or `list-cv-experiment-presets`).
    `dataset_name`/`germline_dataset_name`/`gtex_dataset_name` are auto-derived from
    `experiment_name` matching `build_cv_experiment`'s naming convention; pass them explicitly to
    override.

    Outputs for each experiment are kept separate under
    OUT_DIR/PTC/CV{n_splits}fold_<experiment_name>[_normalize]/, with per-fold wandb runs named
    PTC_CV{n_splits}fold_<experiment_name>_foldN, so several configurations can be run and
    compared side by side without clobbering each other's data/plots/model.

    For each fold: trains on all chromosomes except the fold's held-out chromosomes, then
    evaluates on (a) the fold's own held-out rows, and (b) every fully held-out eval set (GTEx
    always; germline_TCGA too, unless it was combined into training) with that fold's model.
    All evaluation sets get predictions from `reference_model_path` (the current production
    NMDetectiveAI by default) for correlation checking, and stratified metrics (source, variant
    class incl. frameshift ins/del length bins, chrX/autosomal, singleton/non-singleton by VAF).
    """
    from NMD.data.experiment_configs import (
        EXPERIMENT_SPECS,
        HISTORICAL_HOLDOUT_CHRS,
        PHASE1_EXPERIMENTS,
    )

    if experiment_name not in EXPERIMENT_SPECS:
        raise typer.BadParameter(
            f"Unknown experiment_name '{experiment_name}'. Available: {list(EXPERIMENT_SPECS)}"
        )
    experiment_spec = EXPERIMENT_SPECS[experiment_name]
    include_germline_training = experiment_spec["include_germline_training"]
    representative_chromosome_cv = experiment_spec.get("representative_chromosome_cv", False)
    holdout_chrs = experiment_spec.get("holdout_chrs", HISTORICAL_HOLDOUT_CHRS)
    normalize = experiment_spec.get("train_normalize", True)
    if dataset_name is None:
        if experiment_name in PHASE1_EXPERIMENTS:
            dataset_name = "somatic_TCGA"
        else:
            dataset_name = (
                f"combined_train_soma_germline_{experiment_name}"
                if include_germline_training
                else f"somatic_TCGA_cv_{experiment_name}"
            )
    if experiment_name in PHASE1_EXPERIMENTS:
        germline_dataset_name = germline_dataset_name or "germline_TCGA"
        gtex_dataset_name = gtex_dataset_name or "GTEx"
    else:
        germline_dataset_name = germline_dataset_name or f"germline_TCGA_cv_{experiment_name}"
        gtex_dataset_name = gtex_dataset_name or f"GTEx_cv_{experiment_name}"

    if freeze_encoder and random_init:
        raise typer.BadParameter(
            "--freeze-encoder and --random-init cannot be used together."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = TrainerConfig()
    config.normalize = normalize
    config.max_steps = max_eval_steps * config.eval_every_steps
    config.pretrained_model_path = pretrained_model_path
    config.freeze_encoder = freeze_encoder
    config.random_init = random_init

    train_type = "PTC"
    holdout_label = "_".join(chrom.removeprefix("chr") for chrom in holdout_chrs)
    mode_prefix = "CV5fold" if representative_chromosome_cv else f"fixed_chr{holdout_label}"
    mode = f"{mode_prefix}_{experiment_name}" + ("_normalize" if normalize else "")
    label_col = "NMDeff_Norm" if normalize else "NMDeff"

    sequences, metadata = load_data(PROCESSED_DATA_DIR / "PTC" / dataset_name)
    if representative_chromosome_cv:
        if n_splits != 5:
            raise typer.BadParameter("Representative split analysis requires --n-splits 5")
        splits = get_representative_chromosome_splits(metadata)
        logger.info(
            "Training five models on fixed representative chromosome holdouts; "
            "the existing checkpoint is evaluated on the same holdouts as reference"
        )
    else:
        splits = [
            get_chromosome_holdout_split(
                metadata,
                holdout_chrs,
                label=f"holdout_chr{holdout_label}",
            )
        ]
        logger.info(
            f"{experiment_name}: using fixed train/validation split "
            f"with validation chromosomes {holdout_chrs}"
        )

    split_summary = pd.DataFrame(
        [
            {
                "split": split["fold"],
                "test_chrs": ",".join(split["test_chrs"]),
                "n_test": int(metadata["chr"].isin(split["test_chrs"]).sum()),
                "n_train": int(metadata["chr"].isin(split["train_chrs"]).sum()),
                "test_fraction": float(metadata["chr"].isin(split["test_chrs"]).mean()),
            }
            for split in splits
        ]
    )

    # Fully held-out evaluation sets, scored with *every* fold's model. GTEx is always one; when
    # germline wasn't combined into training, it's a second one (otherwise germline performance
    # is read off the fold's own held-out rows, tagged source=germline, since it's mixed in).
    extra_eval_names = {"GTEx": gtex_dataset_name}
    if not include_germline_training:
        extra_eval_names["germline_TCGA"] = germline_dataset_name
    extra_eval_data = {
        name: load_data(PROCESSED_DATA_DIR / "PTC" / dset_name)
        for name, dset_name in extra_eval_names.items()
    }

    cv_output_dir = OUT_DIR / train_type / mode
    cv_output_dir.mkdir(parents=True, exist_ok=True)
    split_summary.to_csv(cv_output_dir / "chromosome_split_summary.csv", index=False)

    # Traceability: `experiment_name` only selects preprocessing settings *indirectly*, via the
    # naming convention `build_cv_experiment` uses when it writes datasets - this training
    # command has no other link to which DatasetConfig overrides were actually used. Copy the
    # saved preprocessing config files for this experiment's component datasets into the output
    # dir so it's always possible to check exactly which settings produced the data.
    copy_preprocessing_configs(
        cv_output_dir,
        PROCESSED_DATA_DIR,
        dataset_names=(
            dataset_name,
            germline_dataset_name,
            gtex_dataset_name,
        ),
    )

    all_predictions, all_metrics, all_pe_metrics = [], [], []

    for split in splits:
        fold = split["fold"]
        logger.info(f"=== PTC CV split {fold} === test_chrs={split['test_chrs']}")

        train_df = metadata[metadata["chr"].isin(split["train_chrs"])]
        test_df = metadata[metadata["chr"].isin(split["test_chrs"])]
        train_sequences = [sequences[i] for i in train_df.index]
        test_sequences = [sequences[i] for i in test_df.index]
        train_df, test_df = train_df.reset_index(drop=True), test_df.reset_index(drop=True)

        train_loader = DataLoader(
            SequenceDataset(train_df, train_sequences, label_col=label_col),
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            drop_last=True,
        )
        # Non-shuffled so prediction order matches test_df/extra-eval-set row order exactly.
        test_loader = DataLoader(
            SequenceDataset(test_df, test_sequences, label_col=label_col),
            batch_size=config.batch_size * 4,
            collate_fn=collate_fn,
        )

        default_run_name = f"PTC_{mode}_fold{fold}"
        resolved_run_name = run_name or default_run_name
        if run_name and len(splits) > 1:
            resolved_run_name = f"{run_name}_fold{fold}"
        fold_trainer = _setup_wandb_and_trainer(
            config,
            resolved_run_name,
            train_type,
            mode,
        )
        fold_trainer.train_step_based(train_loader, test_loader)

        # ---- Evaluate on this fold's own held-out rows ----
        test_preds, test_labels = fold_trainer.get_predictions(test_loader)
        test_results = test_df.copy()
        test_results["predictions"] = test_preds
        test_results["fold"] = fold
        test_results["eval_set"] = "held_out_fold"
        if "source" not in test_results.columns:
            test_results["source"] = "somatic"

        pooled_pe_metrics, pooled_pe_curve = compute_pooled_pe_agreement(
            test_results,
            label_col,
        )
        pooled_pe_metrics.update({"fold": fold, "dataset": "pooled_held_out_PE"})
        pooled_pe_curve["fold"] = fold
        pooled_pe_curve.to_csv(
            cv_output_dir / f"fold{fold}_pooled_pe_curve.csv",
            index=False,
        )
        dms_pe_metrics, dms_pe_predictions = evaluate_dms_pe_agreement(
            fold_trainer.model,
            config,
        )
        dms_pe_metrics["fold"] = fold
        dms_pe_metrics["dataset"] = "DMS_PE_direct"
        dms_pe_predictions.to_csv(
            cv_output_dir / f"fold{fold}_dms_pe_predictions.csv",
            index=False,
        )
        fold_pe_metrics = pd.concat(
            [pd.DataFrame([pooled_pe_metrics]), dms_pe_metrics],
            ignore_index=True,
        )
        fold_pe_metrics.to_csv(
            cv_output_dir / f"fold{fold}_pe_agreement_metrics.csv",
            index=False,
        )
        all_pe_metrics.append(fold_pe_metrics)

        eval_frames = [test_results]
        eval_sequences_by_frame = [test_sequences]

        # ---- Evaluate on every fully held-out eval set (never trained on, any fold) ----
        for eval_name, (eval_seqs, eval_metadata) in extra_eval_data.items():
            eval_loader = DataLoader(
                SequenceDataset(eval_metadata, eval_seqs, label_col=label_col),
                batch_size=config.batch_size * 4,
                collate_fn=collate_fn,
            )
            eval_preds, _ = fold_trainer.get_predictions(eval_loader)
            eval_results = eval_metadata.copy()
            eval_results["predictions"] = eval_preds
            eval_results["fold"] = fold
            eval_results["eval_set"] = eval_name
            if "source" not in eval_results.columns:
                eval_results["source"] = eval_name
            eval_frames.append(eval_results)
            eval_sequences_by_frame.append(list(eval_seqs))

        fold_predictions = pd.concat(eval_frames, ignore_index=True)
        all_fold_sequences = [s for seqs in eval_sequences_by_frame for s in seqs]

        # ---- Correlate with the reference (e.g. current production) model on the same rows ----
        if reference_model_path is not None and Path(reference_model_path).exists():
            fold_predictions = add_reference_model_predictions(
                fold_predictions,
                all_fold_sequences,
                label_col,
                reference_model_path,
                config,
                device,
            )
        else:
            logger.warning(
                f"Reference model not found at {reference_model_path}; skipping comparison"
            )

        fold_predictions.to_csv(cv_output_dir / f"fold{fold}_predictions.csv", index=False)
        all_predictions.append(fold_predictions)

        fold_metrics = compute_stratified_ptc_metrics(fold_predictions, label_col)
        fold_metrics["fold"] = fold
        all_metrics.append(fold_metrics)
        logger.info(f"Fold {fold} stratified metrics:\n{fold_metrics.to_string(index=False)}")

        if wandb.run:
            for metric_row in fold_pe_metrics.to_dict("records"):
                dataset = metric_row.pop("dataset")
                gene = metric_row.pop("gene", None)
                prefix = f"pe_agreement/{dataset}" + (f"/{gene}" if pd.notna(gene) else "")
                wandb.log(
                    {
                        f"{prefix}/{key}": value
                        for key, value in metric_row.items()
                        if key != "fold" and pd.notna(value)
                    }
                )
            for metric_row in fold_metrics.to_dict("records"):
                subset = str(metric_row.pop("subset")).replace("/", "_").replace(" ", "_")
                wandb.log(
                    {
                        f"evaluation/{subset}/{key}": value
                        for key, value in metric_row.items()
                        if pd.notna(value)
                    }
                )

        wandb.finish()

    all_predictions_df = pd.concat(all_predictions, ignore_index=True)
    all_predictions_df.to_csv(cv_output_dir / "all_folds_predictions.csv", index=False)

    all_metrics_df = pd.concat(all_metrics, ignore_index=True)
    all_metrics_df.to_csv(cv_output_dir / "all_folds_stratified_metrics.csv", index=False)

    all_pe_metrics_df = pd.concat(all_pe_metrics, ignore_index=True)
    all_pe_metrics_df.to_csv(cv_output_dir / "all_folds_pe_agreement_metrics.csv", index=False)

    # plot_predictions expects generic "NMDeff"/"predictions"/"set" columns; build a small
    # throwaway frame so the label column used for training (NMDeff or NMDeff_Norm) is plotted
    # against predictions on the correct scale, grouped by eval_set.
    plot_df = pd.DataFrame(
        {
            "NMDeff": all_predictions_df[label_col],
            "predictions": all_predictions_df["predictions"],
            "set": all_predictions_df["eval_set"],
        }
    )
    plot_predictions(plot_df, cv_output_dir / "predictions_plot.png")

    logger.success(
        f"{n_splits}-fold PTC CV training complete for experiment '{experiment_name}'. "
        f"Results saved to {cv_output_dir}"
    )


@app.command()
def train_dms_sp(
    minigene_sequences: bool = False,
    normalize: bool = False,
    pretrained_model_path: Optional[Path] = None,
    max_eval_steps: int = 100,
):
    """Train model on DMS SP dataset."""
    config = TrainerConfig()
    config.max_steps = max_eval_steps * config.eval_every_steps
    config.normalize = normalize
    config.pretrained_model_path = pretrained_model_path
    config.learning_rate = 0.0001

    train_type = "DMS_SP"
    mode = "minigene" if minigene_sequences else ""
    if normalize:
        mode = f"{mode}_normalize" if mode else "normalize"

    run_name = _generate_run_name(f"{train_type}_{mode}", pretrained_model_path)

    # Setup trainer and data
    trainer = _setup_wandb_and_trainer(config, run_name, train_type, mode)
    data_path = (
        PROCESSED_DATA_DIR
        / "DMS_SP"
        / ("fitness_minigene.csv" if minigene_sequences else "fitness.csv")
    )
    sequences, metadata = setup_data(
        data_path,
        batch_size=config.batch_size,
        data_type="DMS_minigene" if minigene_sequences else "DMS",
    )

    # Add chromosome information for stratification
    metadata = _add_chromosome_column(metadata)

    # Setup data loaders
    train_loader, val_loader, _, _ = _setup_dms_data_loaders(
        metadata, sequences, config, split_by="chr"
    )

    # Train model
    model_path = trainer.train_step_based(train_loader, val_loader)

    # Generate predictions and plots
    logger.info("Generating predictions for visualization...")

    # Get predictions for both train and validation sets
    train_predictions, train_labels = trainer.get_predictions(train_loader)
    val_predictions, val_labels = trainer.get_predictions(val_loader)

    # Create combined results dataframe with proper set labels
    train_results = pd.DataFrame(
        {"predictions": train_predictions, "NMDeff": train_labels, "set": "train"}
    )
    val_results = pd.DataFrame(
        {"predictions": val_predictions, "NMDeff": val_labels, "set": "validation"}
    )

    # Combine train and validation results
    results_df = pd.concat([train_results, val_results], ignore_index=True)

    # Save predictions
    results_df.to_csv(trainer.output_dir / "predictions.csv", index=False)

    # Generate plots
    plot_predictions(results_df, trainer.output_dir / "predictions_plot.png")

    wandb.finish()
    logger.success(f"DMS SP training complete. Model saved to {model_path}")


@app.command()
def train_dms_sp_cv(
    n_splits: int = 10,
    minigene_sequences: bool = False,
    normalize: bool = True,
    pretrained_model_path: Optional[Path] = None,
    max_eval_steps: int = 100,
):
    """Train model using gene-based cross-validation on DMS SP dataset."""
    config = TrainerConfig()
    config.max_steps = max_eval_steps * config.eval_every_steps
    config.normalize = normalize
    config.pretrained_model_path = pretrained_model_path
    config.learning_rate = 0.0001

    train_type = "DMS_SP"
    mode = "CV" + ("_minigene" if minigene_sequences else "")
    mode = mode + ("_normalize" if normalize else "")
    run_name = _generate_run_name(f"{train_type}_{mode}", pretrained_model_path)

    # Setup data
    data_path = (
        PROCESSED_DATA_DIR
        / "DMS_SP"
        / ("fitness_minigene.csv" if minigene_sequences else "fitness.csv")
    )
    sequences, metadata = setup_data(
        data_path,
        batch_size=config.batch_size,
        data_type="DMS_minigene" if minigene_sequences else "DMS",
    )
    splits = get_gene_cv_splits(metadata, n_splits)

    # Output directory - use main wandb id for CV results
    cv_output_dir = OUT_DIR / train_type / mode
    cv_output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = cv_output_dir / "Gene_Plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Cross-validation training
    all_test_results, all_gene_metrics = [], []

    for fold, split in enumerate(splits):
        logger.info(f"Training fold {fold + 1}/{n_splits}")

        # Create train and test dataframes from gene lists
        train_df = metadata[metadata["gene"].isin(split["train_genes"])]
        test_df = metadata[metadata["gene"].isin(split["test_genes"])]

        # Create the split dict with dataframes
        fold_split = {"train_df": train_df, "test_df": test_df}

        # Setup fold-specific trainer
        fold_trainer = _setup_wandb_and_trainer(
            config, f"{run_name}_fold_{fold}", train_type, mode
        )

        # Setup data for this fold
        train_loader, val_loader = _setup_cv_fold_data(fold_split, sequences, config)

        # Train fold
        fold_trainer.train_step_based(train_loader, val_loader)

        # Evaluate on test genes
        test_results, gene_metrics = DMSEvaluator(fold_trainer.model, config).evaluate_by_genes(
            val_loader, test_df
        )

        # Save fold results
        test_results["fold"] = fold
        gene_metrics["fold"] = fold
        all_test_results.append(test_results)
        all_gene_metrics.append(gene_metrics)

        # Plot individual genes for this fold
        for gene in test_results["gene"].unique():
            gene_data = test_results[test_results["gene"] == gene]
            plot_gene_ptc_fitness(
                gene_data,
                gene,
                plots_dir / f"fold_{fold}_gene_{gene}.png",
                fold=fold,
                col=("NMDeff" if not config.normalize else "NMDeff_Norm"),
            )

        wandb.finish()

    # Combine and save results
    combined_results = pd.concat(all_test_results)
    combined_results.to_csv(cv_output_dir / "all_gene_results.csv", index=False)

    combined_metrics = pd.concat(all_gene_metrics)
    combined_metrics.to_csv(cv_output_dir / "all_gene_metrics.csv", index=False)

    # Plot gene metrics distribution
    plot_gene_metrics_distribution(
        combined_metrics, cv_output_dir / "gene_metrics_distribution.png"
    )

    # Log summary statistics
    logger.info(f"Mean R² across all genes: {combined_metrics['r2'].median():.3f}")
    logger.info(f"Mean correlation across all genes: {combined_metrics['corr'].median():.3f}")
    logger.info(f"Mean MSE across all genes: {combined_metrics['mse'].median():.3f}")
    logger.success(f"Cross-validation complete. Results saved to {cv_output_dir}")


@app.command()
def train_dms_le(
    pretrained_model_path: Optional[Path] = None,
    normalize: bool = True,
    max_eval_steps: int = 500,
):
    """Train model on DMS LE (Long Exon) dataset."""
    config = TrainerConfig()
    config.max_steps = max_eval_steps * config.eval_every_steps
    config.normalize = normalize
    config.learning_rate = 0.0001
    config.pretrained_model_path = pretrained_model_path

    train_type = "DMS_LE"
    mode = "normalize" if normalize else ""
    run_name = _generate_run_name(f"{train_type}_{mode}", pretrained_model_path)

    # Setup trainer and data
    trainer = _setup_wandb_and_trainer(config, run_name, train_type, mode)
    data_path = PROCESSED_DATA_DIR / "DMS_LE" / "fitness.csv"
    sequences, metadata = setup_data(data_path, batch_size=config.batch_size, data_type="DMS")

    # Setup data loaders with stratification by sublib
    train_loader, val_loader, train_df, val_df = _setup_dms_data_loaders(
        metadata, sequences, config, stratify_by="sublib"
    )

    # Train and evaluate
    model_path = trainer.train_step_based(train_loader, val_loader)

    # Generate predictions and plots for LE dataset
    logger.info("Generating predictions for visualization...")

    # Create non-shuffled data loaders for predictions to preserve order
    label_col = "NMDeff" if not config.normalize else "NMDeff_Norm"

    # Get the sequences for train and val splits (in correct order)
    train_sequences = [sequences[i] for i in train_df.index]
    val_sequences = [sequences[i] for i in val_df.index]

    # Create datasets and loaders without shuffling
    train_pred_dataset = SequenceDataset(train_df, train_sequences, label_col=label_col)
    val_pred_dataset = SequenceDataset(val_df, val_sequences, label_col=label_col)

    train_pred_loader = DataLoader(
        train_pred_dataset, batch_size=config.batch_size * 4, collate_fn=collate_fn, shuffle=False
    )
    val_pred_loader = DataLoader(
        val_pred_dataset, batch_size=config.batch_size * 4, collate_fn=collate_fn, shuffle=False
    )

    # Get predictions for train and validation sets separately to preserve split info
    train_predictions, train_labels = trainer.get_predictions(train_pred_loader)
    val_predictions, val_labels = trainer.get_predictions(val_pred_loader)

    # Create results dataframe with all metadata columns using the actual split dataframes
    train_df_with_preds = train_df.copy()
    train_df_with_preds["predictions"] = train_predictions
    train_df_with_preds["NMDeff"] = train_labels
    train_df_with_preds["set"] = "train"

    val_df_with_preds = val_df.copy()
    val_df_with_preds["predictions"] = val_predictions
    val_df_with_preds["NMDeff"] = val_labels
    val_df_with_preds["set"] = "validation"

    # Combine train and validation results
    results_df = pd.concat([train_df_with_preds, val_df_with_preds], ignore_index=True)

    # Save predictions
    results_df.to_csv(trainer.output_dir / "predictions.csv", index=False)

    # Generate plots
    plot_predictions(results_df, trainer.output_dir / "predictions_plot.png")
    plot_LE_predictions(results_df, trainer.output_dir / "le_predictions_plot.png")

    wandb.finish()
    logger.success(f"DMS LE training complete. Model saved to {model_path}")


@app.command()
def train_dms_pe(
    pretrained_model_path: Optional[Path] = None,
    normalize: bool = True,
    max_eval_steps: int = 500,
):
    """Train model on DMS PE (50nt rule) dataset."""
    config = TrainerConfig()
    config.max_steps = max_eval_steps * config.eval_every_steps
    config.normalize = normalize
    config.learning_rate = 0.0001
    config.pretrained_model_path = pretrained_model_path

    train_type = "DMS_PE"
    mode = "normalize" if normalize else ""
    run_name = _generate_run_name(f"{train_type}_{mode}", pretrained_model_path)

    # Setup trainer and data
    trainer = _setup_wandb_and_trainer(config, run_name, train_type, mode)
    data_path = PROCESSED_DATA_DIR / "DMS_PE" / "fitness.csv"
    sequences, metadata = setup_data(data_path, batch_size=config.batch_size, data_type="DMS")

    # Setup data loaders with stratification by gene
    train_loader, val_loader, train_df, val_df = _setup_dms_data_loaders(
        metadata, sequences, config, split_by="chr"
    )

    # Train and evaluate
    model_path = trainer.train_step_based(train_loader, val_loader)

    # Generate predictions and plots for PE dataset
    logger.info("Generating predictions for visualization...")

    # Create non-shuffled data loaders for predictions to preserve order
    label_col = "NMDeff" if not config.normalize else "NMDeff_Norm"

    # Get the sequences for train and val splits (in correct order)
    train_sequences = [sequences[i] for i in train_df.index]
    val_sequences = [sequences[i] for i in val_df.index]

    # Create datasets and loaders without shuffling
    train_pred_dataset = SequenceDataset(train_df, train_sequences, label_col=label_col)
    val_pred_dataset = SequenceDataset(val_df, val_sequences, label_col=label_col)

    train_pred_loader = DataLoader(
        train_pred_dataset, batch_size=config.batch_size * 4, collate_fn=collate_fn, shuffle=False
    )
    val_pred_loader = DataLoader(
        val_pred_dataset, batch_size=config.batch_size * 4, collate_fn=collate_fn, shuffle=False
    )

    # Get predictions for train and validation sets separately to preserve split info
    train_predictions, train_labels = trainer.get_predictions(train_pred_loader)
    val_predictions, val_labels = trainer.get_predictions(val_pred_loader)

    # Create results dataframe with all metadata columns using the actual split dataframes
    train_df_with_preds = train_df.copy()
    train_df_with_preds["predictions"] = train_predictions
    train_df_with_preds["NMDeff"] = train_labels
    train_df_with_preds["set"] = "train"

    val_df_with_preds = val_df.copy()
    val_df_with_preds["predictions"] = val_predictions
    val_df_with_preds["NMDeff"] = val_labels
    val_df_with_preds["set"] = "validation"

    # Combine train and validation results
    results_df = pd.concat([train_df_with_preds, val_df_with_preds], ignore_index=True)

    # Save predictions
    results_df.to_csv(trainer.output_dir / "predictions.csv", index=False)

    # Generate plots
    plot_predictions(results_df, trainer.output_dir / "predictions_plot.png")
    plot_PE_predictions(results_df, trainer.output_dir / "pe_predictions_plot.png")

    wandb.finish()
    logger.success(f"DMS PE training complete. Model saved to {model_path}")

# Helper functions
def _setup_dms_data_loaders(
    metadata: pd.DataFrame,
    sequences: list,
    config: TrainerConfig,
    stratify_by: Optional[str] = None,
    split_by: Optional[str] = None,
) -> tuple:
    """Setup train/validation data loaders for DMS datasets."""
    label_col = "NMDeff" if not config.normalize else "NMDeff_Norm"

    # Split data based on chromosome if split_by="chr" is specified
    if split_by == "chr":
        if "chr" not in metadata.columns:
            raise ValueError("Cannot split by chromosome: 'chr' column not found in metadata")

        # Split based on whether chromosome is in VAL_CHRS
        val_mask = metadata["chr"].isin(VAL_CHRS)
        train_df = metadata[~val_mask]
        val_df = metadata[val_mask]

        train_sequences = [sequences[i] for i in train_df.index]
        val_sequences = [sequences[i] for i in val_df.index]

        logger.info(f"Splitting by chromosome: validation chromosomes are {VAL_CHRS}")
    else:
        # Use standard train_test_split with optional stratification
        stratify = (
            metadata[stratify_by] if stratify_by and stratify_by in metadata.columns else None
        )
        train_df, val_df, train_sequences, val_sequences = train_test_split(
            metadata, sequences, test_size=0.2, random_state=SEED, stratify=stratify
        )

    logger.info(f"Training on {len(train_df)} sequences, validating on {len(val_df)} sequences")
    logger.info(f"Using label column: {label_col}")

    # Create datasets
    train_dataset = SequenceDataset(train_df, train_sequences, label_col=label_col)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=True,
    )

    val_dataset = SequenceDataset(val_df, val_sequences, label_col=label_col)
    val_loader = DataLoader(val_dataset, batch_size=1, collate_fn=collate_fn)

    return train_loader, val_loader, train_df, val_df


def _setup_cv_fold_data(split: dict, sequences: list, config: TrainerConfig) -> tuple:
    """Setup data loaders for cross-validation fold."""
    label_col = "NMDeff" if not config.normalize else "NMDeff_Norm"

    # Extract fold data
    train_df, test_df = split["train_df"], split["test_df"]
    train_sequences = [sequences[i] for i in train_df.index]
    test_sequences = [sequences[i] for i in test_df.index]

    # Create datasets and loaders
    train_dataset = SequenceDataset(train_df, train_sequences, label_col=label_col)
    test_dataset = SequenceDataset(test_df, test_sequences, label_col=label_col)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=True,
    )
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, collate_fn=collate_fn)

    return train_loader, test_loader


def _add_chromosome_column(metadata: pd.DataFrame) -> pd.DataFrame:
    """Add chromosome information to metadata DataFrame based on gene names."""
    genome = Genome(GENCODE_VERSION)

    # Create gene to chromosome mapping
    gene_to_chr = {}
    unique_genes = metadata["gene"].unique()

    for gene_symbol in unique_genes:
        matching_genes = [g for g in genome.genes if g.name == gene_symbol]
        if matching_genes:
            gene_to_chr[gene_symbol] = matching_genes[0].chromosome
        else:
            logger.warning(f"Gene {gene_symbol} not found in genome, assigning 'unknown'")
            gene_to_chr[gene_symbol] = "unknown"

    # Add chromosome column to metadata
    metadata = metadata.copy()
    metadata["chr"] = metadata["gene"].map(gene_to_chr)

    logger.info(f"Chromosome distribution: {metadata['chr'].value_counts().to_dict()}")

    return metadata


if __name__ == "__main__":
    app()
