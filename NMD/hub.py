"""Export and upload NMDetective-AI and NMDetective-B+ to the Hugging Face Hub.

Model cards live in ``hub/<repo name>/README.md`` (versioned with the code);
``export`` assembles the files to publish under ``out/hub/<repo name>/``, and
``upload`` pushes one of those folders to a Hub repository.

    python main.py hub export
    python main.py hub upload ai --repo-id <namespace>/NMDetective-AI
    python main.py hub upload b-plus --repo-id <namespace>/NMDetective-BPlus
"""

import json
import shutil
from pathlib import Path

import torch
import typer
from loguru import logger

from NMD.config import GENCODE_VERSION, OUT_DIR, PROJ_ROOT
from NMD.modeling.predict_variant import DEFAULT_AI_MODEL_PATH, DEFAULT_B_PLUS_PATH
from NMD.modeling.TrainerConfig import TrainerConfig

app = typer.Typer()

CARD_DIR = PROJ_ROOT / "hub"
STAGING_DIR = OUT_DIR / "hub"
REPO_NAMES = {"ai": "NMDetective-AI", "b-plus": "NMDetective-BPlus"}


def _export_ai(model_path: Path, target: Path) -> None:
    from safetensors.torch import load_file, save_file

    checkpoint = torch.load(model_path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    state_dict = {name: tensor.contiguous() for name, tensor in state_dict.items()}
    weights = target / "NMDetectiveAI.safetensors"
    save_file(state_dict, str(weights), metadata={"format": "pt"})
    reloaded = load_file(str(weights))
    assert reloaded.keys() == state_dict.keys() and all(
        torch.equal(reloaded[name], state_dict[name]) for name in state_dict
    ), "safetensors round trip changed the weights"

    config = TrainerConfig()
    with open(target / "config.json", "w") as handle:
        json.dump(
            {
                "model": "NMDetectiveAI",
                "base_model": "quietflamingo/orthrus-large-6-track",
                "encoder_embedding_dim": 512,
                "head_hidden_dims": config.dnn_hidden_dims,
                "head_dropout": config.dnn_dropout,
                "head_activation": config.activation_function,
                "head_layer_norm": config.use_layer_norm,
                "input": "six-track mRNA encoding (A, C, G, T, codon start, exon end), length x 6",
                "output": "normalized NMD efficiency (NMD-triggering mean +0.5, last-exon mean -0.5)",
                "genome": "GRCh38",
                "annotation": GENCODE_VERSION,
                "parameters": int(sum(tensor.numel() for tensor in state_dict.values())),
            },
            handle,
            indent=2,
        )


@app.command()
def export(
    ai_model_path: Path = DEFAULT_AI_MODEL_PATH,
    b_plus_path: Path = DEFAULT_B_PLUS_PATH,
    staging_dir: Path = STAGING_DIR,
):
    """Assemble the Hub folders (weights, config, model card) under ``staging_dir``."""
    for key, repo_name in REPO_NAMES.items():
        target = staging_dir / repo_name
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        shutil.copy(CARD_DIR / repo_name / "README.md", target / "README.md")
        if key == "ai":
            _export_ai(ai_model_path, target)
        else:
            shutil.copy(b_plus_path, target / "NMDetectiveBPlus.json")
        files = ", ".join(sorted(path.name for path in target.iterdir()))
        logger.info(f"Staged {repo_name}: {files}")


@app.command()
def upload(
    model: str = typer.Argument(..., help="ai or b-plus"),
    repo_id: str = typer.Option(..., help="Hub repository, e.g. <namespace>/NMDetective-AI"),
    private: bool = typer.Option(True, help="Create the repository as private."),
    staging_dir: Path = STAGING_DIR,
    commit_message: str = "Upload model",
):
    """Create ``repo_id`` if needed and upload the staged folder for ``model``."""
    from huggingface_hub import HfApi

    if model not in REPO_NAMES:
        raise typer.BadParameter(f"model must be one of {list(REPO_NAMES)}")
    folder = staging_dir / REPO_NAMES[model]
    if not folder.exists():
        raise typer.BadParameter(f"{folder} not found; run `python main.py hub export` first")
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    commit = api.upload_folder(
        folder_path=str(folder), repo_id=repo_id, repo_type="model",
        commit_message=commit_message,
    )
    logger.success(f"Uploaded {folder} to https://huggingface.co/{repo_id} ({commit.oid[:8]})")
