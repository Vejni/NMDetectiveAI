from pathlib import Path
from typing import Optional
import wandb
import typer
from loguru import logger

from NMD.config import (
    PROCESSED_DATA_DIR,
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
):
    """Fine-tune Orthrus model for NMD efficiency prediction on PTC/TCGA data."""
    config = TrainerConfig()
    config.normalize = normalize
    config.max_steps = max_eval_steps * config.eval_every_steps
    config.pretrained_model_path = pretrained_model_path

    train_type = "PTC"
    run_name = _generate_run_name(train_type, pretrained_model_path)
    data_path = PROCESSED_DATA_DIR / "PTC" / input_file

    trainer = _setup_wandb_and_trainer(config, run_name, train_type, "")
    train_loader, val_loader, _, _ = setup_data(
        data_path, config.batch_size, "PTC", normalize=normalize
    )
    model_path = trainer.train_step_based(train_loader, val_loader)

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
