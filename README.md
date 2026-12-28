<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logos/NMDetective-AI_logo_white.svg">
    <img src="logos/NMDetective-AI_logo.svg" alt="NMDetective-AI" width="420">
  </picture>
</h1>

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

Code and data for predicting nonsense-mediated mRNA decay (NMD) efficiency from genomic sequence.
NMDetective-AI is a deep learning model that predicts NMD efficiency for premature termination codons (PTCs) using a finetuned [Orthrus](https://github.com/lucidrains/orthrus) sequence encoder trained on allele-specific expression data from TCGA somatic variants and deep mutational scanning (DMS) experiments.

## Project Organization

```
├── main.py                          <- CLI entry point (data preprocessing, training, manuscript figures)
├── models/
│   ├── NMDetectiveAI.pt             <- Trained NMDetective-AI weights
│   └── NMDetectiveBPlus.json        <- Fitted NMDetective-B+ parameters
│
├── hub/                             <- Hugging Face model cards (NMDetective-AI, NMDetective-BPlus)
├── logos/                           <- NMDetective-AI logo (SVG; *_white for dark backgrounds)
│
├── NMD/                             <- Main Python package
│   ├── config.py                    <- Paths, seeds, and global constants
│   ├── utils.py                     <- Shared utilities
│   ├── plots.py                     <- Plotting helpers
│   ├── hub.py                       <- Export/upload models to the Hugging Face Hub
│   │
│   ├── data/                        <- Data preprocessing pipeline
│   │   ├── data.py                  <- PTC dataset processing (TCGA, GTEx)
│   │   ├── DMS.py                   <- DMS dataset processing (SP, LE, PE)
│   │   ├── preprocessing.py         <- Shared preprocessing functions
│   │   ├── transcripts.py           <- GenomeKit transcript utilities
│   │   ├── selection.py             <- gnomAD natural selection analysis
│   │   └── DatasetConfig.py         <- Dataset configuration dataclass
│   │
│   ├── modeling/                    <- Model architecture and training
│   │   ├── models/                  <- Model definitions (NMDetectiveAI, A, B variants)
│   │   ├── Trainer.py               <- Training loop
│   │   ├── TrainerConfig.py         <- Hyperparameters and training config
│   │   ├── SequenceDataset.py       <- PyTorch dataset for 6-track sequences
│   │   ├── predict.py               <- Inference / genome-wide prediction
│   │   ├── predict_variant.py       <- Single-variant PTC predictions (AI and B+)
│   │   ├── evaluation.py            <- Evaluation metrics
│   │   └── sweep.py                 <- Hyperparameter sweep
│   │
│   ├── analysis/                    <- Post-hoc analysis scripts
│   │   ├── dms_pca_analysis.py      <- Start-proximal PCA
│   │   ├── dms_sigmoid_fitting.py   <- Sigmoid curve fitting
│   │   ├── start_prox_clusters.py   <- Hierarchical clustering
│   │   ├── long_exon_pca_analysis.py <- Long exon PCA
│   │   └── analyze_long_exon_curves.py
│   │
│   └── manuscript/                  <- Figure-generating scripts (one per panel)
│       ├── manuscript_app.py        <- CLI to generate all figures
│       ├── output.py                <- Output path resolution
│       ├── NMDetectiveAI/           <- Fig 2: Model performance
│       ├── DMS/                     <- Fig 3: DMS overview
│       ├── PE/                      <- Fig 4: Penultimate exon / 50-nt rule
│       ├── LE/                      <- Fig 5: Long exon rule
│       ├── SPvar/                   <- Fig 6: Start-proximal variation
│       ├── SPreinit/                <- Fig 7: Translation reinitiation
│       ├── context/                 <- Fig 7: Sequence context effects
│       ├── selection/               <- Fig 8: Natural selection (gnomAD, TCGA)
│       └── supplementary/           <- Supplementary figures
│
├── data/
│   └── raw/
│       ├── DMS/                     <- DMS experimental data
│       └── PTC/                     <- TCGA/GTEx PTC variant data
│
├── manuscript/
│   ├── figures/                     <- Generated manuscript figures
│   └── supplementary/
│       ├── files/                   <- Supplementary data files
│       └── tables/                  <- Supplementary tables
│
├── environment.yml                  <- Conda environment
├── pyproject.toml                   <- Package metadata
└── LICENSE
```

## Getting Started

### Requirements

- Linux
- NVIDIA GPU
- PyTorch 1.12+
- CUDA 11.6+
- Conda or mamba

> `environment.yml` in this repository is a historical full environment export.
> It is not recommended for reproducible setup on a fresh machine.

### Installation From Scratch (Tested)

The commands below were verified in a fresh environment on April 7, 2026.

```bash
# 0) Clone the repository and fetch Git LFS files (including model weights)
git clone <repository-url>
cd NMD
git lfs install
git lfs pull

# 1) Create a clean environment
conda create -y -n nmd python=3.10 pip
conda activate nmd

# 2) Install core dependencies used in this project
conda install -y -c conda-forge -c bioconda -c pytorch \
	numpy pandas scipy scikit-learn statsmodels matplotlib seaborn \
	tqdm loguru typer biopython openpyxl wandb \
	pytorch genomekit

# 3) Pin Hugging Face stack to versions compatible with Orthrus remote code
pip install -U "transformers==4.50.3" "tokenizers==0.21.1" "huggingface-hub==0.30.1"

# 4) Install pytorch, and packages for mamba. *Note the CUDA version (12.6 here) in the following command, this needs to match the local CUDA version.*
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126
conda install conda-forge::causal-conv1d
conda install conda-forge::mamba-ssm

# 5) Install this package in editable mode
pip install -e .
```

### Verify The Installation

Run the following smoke tests:

```bash
python -c "import NMD; import torch, genome_kit, pandas, numpy, typer, transformers, wandb; print('imports_ok')"
python -c "import transformers, tokenizers, huggingface_hub; print(transformers.__version__, tokenizers.__version__, huggingface_hub.__version__)"
python main.py --help
python main.py predict --help
python main.py predict plot-transcript-predictions --help
```

You should see `imports_ok`, a compatible version triplet (`4.50.3 0.21.1 0.30.1`), and the Typer command trees.

The warning below is non-blocking and can be ignored for now:

`FutureWarning: You are using a Python version (3.10.x) which Google will stop supporting ...`

If you encounter:

`AttributeError: 'OrthrusPretrainedModel' object has no attribute 'all_tied_weights_keys'`

or

`ImportError: tokenizers>=0.22.0,<=0.23.0 is required ... but found tokenizers==0.21.1`

you likely have a mixed `transformers`/`tokenizers` install. Re-run a clean reinstall:

```bash
pip uninstall -y transformers tokenizers huggingface-hub
pip install --no-cache-dir "transformers==4.50.3" "tokenizers==0.21.1" "huggingface-hub==0.30.1"
```

### Data Preprocessing

Generate processed datasets from files in `data/raw/`, note however that the raw variant sets are currently not shared with this distribution, and are available upon request, or at a later stage:

```bash
# PTC datasets (somatic_TCGA, germline_TCGA, GTEx)
python main.py dataset all

# DMS datasets (SP, LE, PE) and combined table
python main.py dms all
```

Processed outputs are written to `data/processed/`.

### Training

```bash
# Train on TCGA/PTC data
python main.py train train-ptc

# Train the additional chromosome-holdout models used for Fig. 1c
python main.py train train-ptc --validation-split chr19 --output-model-path models/NMDetectiveAI_chr19.pt
python main.py train train-ptc --validation-split chr12_chr21 --output-model-path models/NMDetectiveAI_chr12_chr21.pt
python main.py train train-ptc --validation-split chr6_chr17 --output-model-path models/NMDetectiveAI_chr6_chr17.pt
python main.py train train-ptc --validation-split chr3_chr18 --output-model-path models/NMDetectiveAI_chr3_chr18.pt

# Fine-tune on DMS SP (starting from pretrained model)
python main.py train train-dms-sp --pretrained-model-path models/NMDetectiveAI.pt

# Gene-level CV on DMS SP
python main.py train train-dms-sp-cv --pretrained-model-path models/NMDetectiveAI.pt
```

### Generating Manuscript Figures

```bash
# All figures
python main.py manuscript generate

# A specific figure
python main.py manuscript generate --fig Fig5

# A single panel
python main.py manuscript panel fig5d
```

## Single-Variant Predictions

`predict variant` scores individual PTC variants with NMDetective-AI and NMDetective-B+:

```bash
# Genomic coordinates (GRCh38, 1-based, forward-strand alleles)
python main.py predict variant chr17:7674945:G:A

# HGVS coding notation with a gene or transcript prefix; several at once
python main.py predict variant TP53:c.586C>T BRCA1:c.68_69del ENST00000269305:c.1024C>T

# Only the rule-based model (no GPU or Orthrus download needed)
python main.py predict variant TP53:c.586C>T --model b-plus

# A file of variants, all columns written to a table
python main.py predict variant --input-file variants.tsv --output predictions.tsv
```

```text
          variant gene_name     transcript_id   hgvs_c variant_type  ptc_codon_number  exon_number  exon_count  NMDetectiveAI  NMDetectiveBPlus NMDetectiveBPlus_rule status error
chr17:7674945:G:A      TP53 ENST00000269305.8 c.586C>T     nonsense               196            6          11          0.759             0.513         baseline_mean     ok
```

**Variant notation**

| Form | Example |
|---|---|
| genomic `chr:pos:ref:alt` | `chr17:7674945:G:A`, `17-7674945-G-A` |
| VCF-style indel (anchor base allowed) | `chr17:43124027:ACT:A`, `chr17:7676069:-:C` |
| HGVS c. substitution | `TP53:c.586C>T` |
| HGVS c. del / dup / ins / delins | `BRCA1:c.68_69del`, `TP53:c.300dup`, `TP53:c.300_301insA`, `TP53:c.586_588delinsTAA` |

HGVS variants need a gene or Ensembl transcript, either as a prefix (`TP53:`,
`ENST00000269305:`) or through `--gene-name` / `--transcript-id`. Genomic variants
can also take either option. Without one, every gene with a coding exon at that
position is scored, using its MANE Select transcript, or the longest coding transcript
when MANE is unavailable. This is the same rule the transcript profiles use.

The input file is a TSV (or `.csv`) with a `variant` column and optional `gene_name`
and `transcript_id` columns.

**How the PTC is determined.** The variant is applied to the spliced mRNA, and the
first in-frame stop codon of the mutant defines the PTC. For a nonsense SNV that is
the mutated codon. For a frameshift it is the first stop in the new frame. Variants
that leave the normal stop as the first stop (missense, synonymous), or that hit the
start codon, the stop codon, the UTRs or splice sites (`c.586+1G>A`), are reported as
`failed` with a reason. A reference allele that disagrees with GRCh38 is also rejected,
as is a transcript whose annotated CDS is incomplete or has an in-frame stop before
its end.

- **NMDetective-AI** scores the six-track encoding of the full mutant mRNA. For SNVs
  this is identical to the encoding used for the genome-wide tracks.
- **NMDetective-B+** scores the PTC's position, using the feature definitions it was
  fitted with. `NMDetectiveBPlus_rule` reports which rule applied (`last_exon_mean`,
  `start_sigmoid`, `long_exon_surface`, `ejc_sigmoid`, `baseline_mean`).

**Output columns** (`--output`): `variant`, `gene_name`, `transcript_id`,
`transcript_selection`, `chrom`, `genomic_position`, `ref`, `alt` (genomic strand),
`strand`, `hgvs_c`, `variant_type` (`nonsense`, `nonsense_mnv`, `frameshift`,
`inframe_indel`), `ptc_cds_position` (1-based first base of the PTC codon),
`ptc_codon_number`, `ptc_codon`, `cds_length`, `exon_number`, `exon_count`,
`in_last_exon`, `distance_to_start_nt`, `distance_to_last_ejc_nt` (empty in the last
coding exon), `ptc_exon_length_nt`, `NMDetectiveAI`, `NMDetectiveBPlus`,
`NMDetectiveBPlus_rule`, `status`, `error`.

**Score scale.** Both models predict normalized NMD efficiency. Canonical
NMD-triggering PTCs average **+0.5** and last-exon PTCs average **−0.5**, and higher
means stronger NMD.

**Python API**

```python
from NMD.modeling.predict_variant import VariantPredictor

predictor = VariantPredictor()                       # loads both models once
predictor.predict("TP53:c.586C>T")                   # list of dicts, one per transcript
predictor.predict("chr17:7674945:G:A", transcript_id="ENST00000269305")
table = predictor.predict_many(["TP53:c.586C>T", "BRCA1:c.68_69del"])  # DataFrame
```

`VariantPredictor(models=["b-plus"])` skips loading NMDetective-AI. Model locations
can be local files or Hugging Face repositories:
`VariantPredictor(ai_model_path="hf://<namespace>/NMDetective-AI", b_plus_path="hf://<namespace>/NMDetective-BPlus")`.
The CLI's `--ai-model-path` and `--b-plus-path` options accept the same values.

### Publishing the models to Hugging Face

Model cards live in `hub/`. Build the folders to publish (`out/hub/`), with the
NMDetective-AI weights converted to `safetensors`, then upload each one:

```bash
python main.py hub export
python main.py hub upload ai     --repo-id <namespace>/NMDetective-AI    --no-private
python main.py hub upload b-plus --repo-id <namespace>/NMDetective-BPlus --no-private
```

Uploading needs a Hub token with write access (`huggingface-cli login`).

## Transcript-Wide Prediction Profiles

### Single Transcript Profile (Plot + Optional CSV)

Generate a transcript profile by gene name:

```bash
python main.py predict plot-transcript-predictions \
	--gene-name TP53 \
	--model-path models/NMDetectiveAI.pt \
	--save-predictions
```

When given a gene name, this command uses the same MANE Select transcript
resolution as the genome-wide profiles. If that transcript is unavailable in
the selected GENCODE release, it falls back to the longest coding transcript.
Pass `--transcript-idx` to select a specific transcript index instead.

Or specify a transcript directly:

```bash
python main.py predict plot-transcript-predictions \
	--transcript-id ENST00000714408.1 \
	--model-path models/NMDetectiveAI.pt \
	--save-predictions
```

By default this writes:

- Plot PNG/PDF: `reports/figures/transcripts/<transcript_id>.png` and `.pdf`
- Predictions CSV (when `--save-predictions`): `reports/tables/transcripts/<transcript_id>_ptc_predictions.csv`

Single-transcript CSV columns:

- `gene_name`
- `transcript_id`
- `transcript_selection` (`MANE_Select`, `longest_coding_fallback`, or an explicit selection)
- `ptc_position` (1-based transcript nucleotide position of inserted stop codon)
- `prediction` (model score)

### Genome-Wide MANE-Style Profiles

Generate one prediction file per selected transcript across protein-coding genes:

```bash
python main.py predict generate-all-mane-predictions
```

The generator uses the MANE Select transcript from the archived MANE v1.0
mapping whenever its stable Ensembl ID is present in the selected GENCODE
release. For a gene without a resolvable MANE transcript, it uses the longest
coding transcript and records `longest_coding_fallback` in the output.

Outputs are written to `reports/tables/GW/` as many files named:

`<GENE>_<TRANSCRIPT>_ptc_predictions.csv`

Genome-wide per-transcript CSV columns:

- `ptc_position`
- `prediction`
- `gene_name`
- `transcript_id`
- `stop_codon`
- `cds_length`
- `num_exons`
- `strand`
- `transcript_selection`

Example rows (`reports/tables/GW/TP53_ENST00000714408.1_ptc_predictions.csv`):

```text
ptc_position,prediction,gene_name,transcript_id,stop_codon,cds_length,num_exons,strand
143,-0.18883899,TP53,ENST00000714408.1,TAG,1236,11,-
146,-0.19247606,TP53,ENST00000714408.1,TAG,1236,11,-
149,-0.2078784,TP53,ENST00000714408.1,TAG,1236,11,-
```
