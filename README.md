# SARVIA

**SARVIA: Fast-Adapting the Strong SAR Foundation Models That Are Already in Your MLLMs**

Yuxuan Li, Zichen Tian, Qianru Sun · Singapore Management University

[arXiv:2611.22273](https://arxiv.org/abs/2611.22273) · [PDF](https://arxiv.org/pdf/2611.22273) · [Code](https://github.com/zcablii/SARVIA) ·
[Models and data](https://huggingface.co/datasets/GreatBird/SARVIA/tree/main)

SARVIA specializes MLLM visual encoders using self-supervised questions with
computable answers. General spatial tasks and SAR measurement/cross-modal tasks
share an answer-prediction objective. Joint LoRA adaptation updates the visual,
merger and language components, while loss-driven sampling reallocates questions
within fixed source budgets. The adapted visual encoder is then exported for
standalone use.

This repository provides standalone **SARVIA-ViT-B** and **SARVIA-ViT-L** visual
encoders, three pretraining recipes, and fine-tuning code for six SAR benchmarks.

![Figure 1 compares dedicated SAR pretraining with adapting an existing multimodal visual encoder.](docs/figures/figure-1-adaptation.png)

**Figure 1. What does it cost to specialize an encoder for SAR?** SARVIA starts
with the visual representations learned by an open MLLM. Adapting Qwen3.5-2B
to produce SARVIA-ViT-L took 600 steps and 1.92 RTX PRO 6000 GPU-hours.
Downstream models use the exported visual encoder, spatial adapter and task head.

![Figure 2 compares four ViT-L backbones on three SAR detection and three segmentation benchmarks.](docs/figures/figure-2-benchmarks.png)

**Figure 2. How well does that encoder transfer?** Each axis is a downstream
benchmark, and the value in parentheses is SARVIA-ViT-L's score. It leads the
four backbones shown on all six benchmarks, including 73.40 rotated AP50 on
RSAR object detection and 48.79 mIoU on WHU-OPT-SAR segmentation. The
[benchmark table](#benchmark-results) gives the metric for each axis and the
corresponding ViT-B scores.

| Encoder | MLLM initialization | Width | Blocks | Parameters | Spatial patch size |
|---|---|---:|---:|---:|---:|
| SARVIA-ViT-B | Qwen3.5-0.8B | 768 | 12 | 88,004,352 | 16 |
| SARVIA-ViT-L | Qwen3.5-2B | 1024 | 24 | 306,242,560 | 16 |

## Quick start

```bash
git clone https://github.com/zcablii/SARVIA.git
cd SARVIA
```

Use Python 3.10 or newer and install a PyTorch build for your CPU or CUDA
environment. Then install the package and the Hugging Face download client:

```bash
python -m pip install -e .
python -m pip install -U huggingface_hub

# Download only the base encoder (about 352 MB).
hf download GreatBird/SARVIA --repo-type dataset \
  --include "SARVIA-ViT-B/*" --local-dir huggingface
```

Run commands from the repository root. `load_model` accepts a local directory
containing `config.json` and `visual_core.safetensors`:

```python
import torch
from sarvia import load_model

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model("huggingface/SARVIA-ViT-B", device=device).eval()
image = torch.rand(1, 3, 448, 448, device=device) * 2 - 1
with torch.no_grad():
    features = model(image)  # [1, 768, 28, 28]
```

Inputs are RGB displays normalized to `[-1, 1]`. A grayscale SAR display is
repeated across three channels. Image dimensions must be multiples of 32.
The encoder preserves the native temporal patch kernel by duplicating a still
image along its two-frame temporal axis. Returned features precede the
language-facing visual merger.

## Download models and data

All bundles use subdirectories of the single Hugging Face dataset repository
[GreatBird/SARVIA](https://huggingface.co/datasets/GreatBird/SARVIA/tree/main).
Choose the bundles you need: the complete collection is approximately **1.46 TB**.
Sizes below use decimal units.

| Bundle | Contents | Approximate size |
|---|---|---:|
| [SARVIA-ViT-B](https://huggingface.co/datasets/GreatBird/SARVIA/tree/main/SARVIA-ViT-B) | Base visual encoder | 352 MB |
| [SARVIA-ViT-L](https://huggingface.co/datasets/GreatBird/SARVIA/tree/main/SARVIA-ViT-L) | Large visual encoder | 1.23 GB |
| [SARVIA-Benchmarks](https://huggingface.co/datasets/GreatBird/SARVIA/tree/main/SARVIA-Benchmarks) | 12 final task checkpoints, configurations, metrics and logs | 11.66 GB |
| [SARVIA-Pretrain](https://huggingface.co/datasets/GreatBird/SARVIA/tree/main/SARVIA-Pretrain) | Raw SAR, displays, metadata and task indexes | 1.10 TB |
| [SARVIA-Optical](https://huggingface.co/datasets/GreatBird/SARVIA/tree/main/SARVIA-Optical) | Paired optical assets and review images | 343.46 GB |

Download the large encoder or final benchmark checkpoints as needed:

```bash
hf download GreatBird/SARVIA --repo-type dataset \
  --include "SARVIA-ViT-L/*" --local-dir huggingface

hf download GreatBird/SARVIA --repo-type dataset \
  --include "SARVIA-Benchmarks/*" --local-dir huggingface
```

You can narrow the second pattern to a task/model pair, for example
`SARVIA-Benchmarks/rsar/SARVIA-ViT-B/*`. Keep the bundle directory names so the
commands below and offline example links resolve directly.

## Benchmark results

Results reported in the paper (Tables 3–8), also recorded with the released
final checkpoints. All values are percentages.

| Benchmark | Metric | SARVIA-ViT-B | SARVIA-ViT-L |
|---|---|---:|---:|
| RSAR | Rotated AP50 | 70.29 | 73.40 |
| SARDet-100K | COCO mAP | 55.10 | 59.15 |
| M4-SAR | Rotated AP50 | 41.23 | 50.93 |
| OpenEarthMap-SAR | mIoU | 35.76 | 36.90 |
| AIR-PolSAR-Seg-2.0 | mIoU | 93.37 | 94.60 |
| WHU-OPT-SAR | mIoU | 48.19 | 48.79 |

These scores use the final scheduled checkpoint. AIR-PolSAR uses its official
validation split; the other benchmarks use the test partitions described in
[downstream protocols](docs/downstream.md).

## Pretraining

Use the separate pretraining environment described in [installation](docs/installation.md).
Download the SAR corpus and paired optical companion under `huggingface/`
(approximately 1.44 TB combined):

```bash
hf download GreatBird/SARVIA --repo-type dataset \
  --include "SARVIA-Pretrain/*" --local-dir huggingface

hf download GreatBird/SARVIA --repo-type dataset \
  --include "SARVIA-Optical/*" --local-dir huggingface

python -m adaptation.train adaptation/configs/qwen_2b.yaml \
  --data huggingface/SARVIA-Pretrain \
  --optical huggingface/SARVIA-Optical \
  --gpus 0,1,2,3
```

The other recipes are `qwen_08b.yaml` and `qwen_4b.yaml`. A local base-model
directory can be supplied with `--model`. `--dry-run` checks the data indexes,
task availability and batch configuration without loading a model. Two or four
GPUs use the same global batch of 128 by adjusting gradient accumulation.
Use `--micro-batch` to override the memory-based batch estimate.

All recipes run for 800 optimizer steps and save every 100 steps. The released
B and L encoders use step 600. See [pretraining](docs/pretraining.md) for the
learning rates, sampling rule and the scope of reproduction using the public
data subset.

Export the visual encoder after pretraining:

```bash
python -m adaptation.export \
  --model /path/to/Qwen3.5-2B \
  --adapter outputs/qwen_2b/checkpoint-600 \
  --output /path/to/exported-encoder
```

## Downstream fine-tuning

Use the downstream environment in [installation](docs/installation.md).
The supported datasets are **AIR-PolSAR, WHU-OPT-SAR, OpenEarthMap-SAR,
RSAR, SARDet-100K and M4-SAR**. Dataset layouts and evaluation protocols are
documented in [downstream](docs/downstream.md).

```bash
python -m downstream.train rsar \
  --model base --weights huggingface/SARVIA-ViT-B \
  --data-root /path/to/RSAR --gpus 0,1,2,3

python -m downstream.train rsar \
  --model large --weights huggingface/SARVIA-ViT-L \
  --data-root /path/to/RSAR --gpus 0,1,2,3
```

Replace `rsar` with `airpol`, `whu`, `earthmap`, `sardet` or `m4sar`.
`--prepare-only` writes the resolved configuration without starting training.
The fixed global batch is preserved when the GPU count changes.

Final task-specific weights and numerical training logs are in the
`SARVIA-Benchmarks` bundle. Evaluate a provided final checkpoint with:

```bash
python -m downstream.train rsar \
  --model base --weights huggingface/SARVIA-ViT-B \
  --data-root /path/to/RSAR --gpus 0 \
  --mode evaluate \
  --checkpoint huggingface/SARVIA-Benchmarks/rsar/SARVIA-ViT-B/model.safetensors
```

## Data and task examples

The public pretraining corpus contains **139,251 source samples**: 119,251
SARLO samples and 10,000 samples each from TerraMesh and KuroSiwo. It retains raw SAR, acquisition
metadata, official SAR displays and task eligibility indexes. Human text
annotations and semantic labels are excluded. See [data](docs/data.md) for
source attribution, optical access and validity limitations.

To browse the offline task examples, download only the optical review images:

```bash
hf download GreatBird/SARVIA --repo-type dataset \
  --include "SARVIA-Optical/review/*" --local-dir huggingface
```

Then open [data_review/review.html](data_review/review.html) in a local browser.
SAR-only example images are included with the code; examples using optical
imagery resolve to the downloaded companion. Viewing examples does not require
the full pretraining corpus or optical training shards.
Rebuild the examples locally with `python -m adaptation.review --help`.

The subset reproduces the method and training settings. It does not reproduce
the full original sample sequence, so newly trained weights and benchmark
scores are not expected to be identical.

## Repository layout

```text
sarvia/         Standalone encoders and spatial adapter
adaptation/     Self-supervised tasks, loss sampler and pretraining
downstream/     Six benchmark datasets and fine-tuning recipes
data_review/    HTML task examples and deterministic answer records
docs/           Installation, data and method documentation
tests/          CPU checks and optional data integration checks
huggingface/    Downloaded model/data bundles; excluded from Git
```

## Citation

```bibtex
@misc{li2026sarvia,
  title = {{SARVIA}: Fast-Adapting the Strong {SAR} Foundation Models That Are Already in Your {MLLMs}},
  author = {Li, Yuxuan and Tian, Zichen and Sun, Qianru},
  year = {2026},
  eprint = {2611.22273},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2611.22273}
}
```

## License

Code is released under [Apache-2.0](LICENSE). Third-party notices are in
[NOTICE](NOTICE). Model and dataset bundles have their own cards and license
information; the code license does not relicense their source data.
The optical companion is distributed with authorization for this release;
its applicable source terms remain documented with the data.
