from pathlib import Path
import shutil
from typing import Optional
import wandb
import typer
from loguru import logger

from NMD.config import (
    PROCESSED_DATA_DIR,
    VALIDATION_CHROMOSOME_SPLITS,
    WANDB_PROJECT,
)
from NMD.modeling.TrainerConfig import TrainerConfig
from NMD.modeling.Trainer import Trainer
from NMD.modeling.evaluation import ModelEvaluator
from NMD.modeling.features import setup_data
from NMD.utils import copy_preprocessing_configs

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
    validation_split: str = "chr1_chr17",
    output_model_path: Optional[Path] = None,
):
    """Fine-tune Orthrus for NMD efficiency using a named chromosome holdout."""
    if validation_split not in VALIDATION_CHROMOSOME_SPLITS:
        valid_splits = ", ".join(VALIDATION_CHROMOSOME_SPLITS)
        raise typer.BadParameter(
            f"Unknown validation split '{validation_split}'. Choose from: {valid_splits}"
        )

    config = TrainerConfig()
    config.normalize = normalize
    config.max_steps = max_eval_steps * config.eval_every_steps
    config.pretrained_model_path = pretrained_model_path
    config.validation_chromosomes = list(
        VALIDATION_CHROMOSOME_SPLITS[validation_split]
    )

    train_type = "PTC"
    run_name = f"{_generate_run_name(train_type, pretrained_model_path)}_{validation_split}"
    data_path = PROCESSED_DATA_DIR / "PTC" / input_file

    trainer = _setup_wandb_and_trainer(config, run_name, train_type, "")
    train_loader, val_loader, _, _ = setup_data(
        data_path,
        config.batch_size,
        "PTC",
        normalize=normalize,
        validation_chromosomes=config.validation_chromosomes,
    )
    model_path = trainer.train_step_based(train_loader, val_loader)

    if output_model_path is not None:
        output_model_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model_path, output_model_path)
        logger.info(f"Best model copied to {output_model_path}")

    copy_preprocessing_configs(model_path.parent, PROCESSED_DATA_DIR)

    evaluator = ModelEvaluator(model_path, config)
    evaluator.evaluate_all_ptc_datasets()
    for dataset_name in ("PE", "LE", "SP"):
        evaluator.evaluate_dms_dataset(
            PROCESSED_DATA_DIR / f"DMS_{dataset_name}" / "fitness.csv",
            dataset_name=dataset_name,
        )

    wandb.finish()
    logger.success(f"PTC training complete. Model saved to {model_path}")


if __name__ == "__main__":
    app()
