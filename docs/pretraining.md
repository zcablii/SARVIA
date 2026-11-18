# Pretraining

## Recipes

| Configuration | Multimodal base | LoRA rank / alpha | LLM LR | Visual LR | Merger LR | Steps | Sampling window |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen_08b.yaml` | Qwen3.5-0.8B | 8 / 16 | 1e-5 | 5e-5 | 5e-5 | 800 | 100 |
| `qwen_2b.yaml` | Qwen3.5-2B | 16 / 32 | 1e-5 | 5e-5 | 5e-5 | 800 | 100 |
| `qwen_4b.yaml` | Qwen3.5-4B | 16 / 32 | 1e-5 | 1e-5 | 5e-5 | 800 | 50 |

All three recipes use global batch 128, BF16 base computation, FP32 LoRA
parameters, AdamW, weight decay 0.01, betas `(0.9, 0.95)`, gradient clipping
at 1.0, and zero learning-rate warmup. The learning rates remain constant.
The maximum sequence length is 8192, with up to 196 tokens per image.
Validation runs every 200 steps with 20 questions per task variant, balanced
across applicable sources. The released visual encoders are exported at step
600. The public recipes save both step 600 and step 800.

At runtime, the launcher selects a per-device batch from GPU memory and adjusts
gradient accumulation to preserve the global batch. The memory-based choice is
an estimate and can be overridden with `--micro-batch`. The number of optimizer
steps remains fixed when the GPU count changes. A run therefore consumes
`800 × 128 = 102,400` generated training questions, irrespective of whether it
uses two or four GPUs.

## Loss-adaptive sampling

The source ratio is **TerraMesh : SARLO : KuroSiwo = 1 : 4 : 1**.
Within each source, the initial prior balances implementation groups, then
variants within each group. Dynamic sampling can move probability across groups
and variants; it preserves each source's total budget. Exact source draw counts
are obtained by systematic quota rounding within each sampling window.

For each example, the sampler observes mean negative log likelihood over
supervised answer tokens. These detached statistics do not change the native
training loss or gradients. Each task maintains fast and slow exponential
moving averages with coefficients 0.6 and 0.1. Statistics are updated after at
least eight observed examples.

Let `f` and `s` be the fast and slow loss averages, `L0` the first eligible
window's mean loss, and `SE` the standard error of the current observations.
Define a relative residual and a noise-adjusted progress estimate:

```text
r = clip(f / max(L0, ε), 0, 1)
g = sign(s − f) · max(|s − f| − 0.8·SE, 0)
p = clip(g / max(s, ε), −1, 1)
u = 4r(1 − r) + 3·max(p, 0)·r + 3·max(−p, 0)
```

The utility favors tasks with remaining learning opportunity, measurable
progress, or renewed difficulty. It suppresses tasks that are already easy or
remain near their initial loss without progress. Loss is normalized within
each task, rather than comparing raw losses across different answer formats.

Within a source, desired task probabilities are proportional to prior
probability times utility. A 1% prior mixture preserves exploration. Updates
use smoothing 0.6, a maximum fivefold change per update, and an upper bound of
12 times the initial probability. The lower bound is 1% of the initial
probability. If a source still contains tasks without sufficient observations,
its current conditional distribution is retained until all tasks are ready.

The first two windows collect evidence. An update at the end of a window affects
the window after the next one, since the next window is already fixed for
prefetching. This prevents worker scheduling from changing which distribution
generated a batch. EMA state, pending loss totals and committed draw windows
are saved with the native optimizer checkpoint.

Resume requires the same model, task recipe, dataset, optimizer schedule,
global batch, world size and sampling settings. Physical GPU IDs may change.
Use the same output directory and provide `--resume outputs/.../checkpoint-N` for the latest saved checkpoint. The launcher rejects an older checkpoint when a later checkpoint already exists, preventing accidental overwrite of a completed continuation.

## Reproduction scope

The released TerraMesh and KuroSiwo subsets retain 10,000 samples each and all
131 active source/task combinations across the three sources. They support
87 distinct task variants. TerraMesh temporal companions and KuroSiwo native
multi-time/polarization arrays are retained.

Reducing the source population changes candidate sets and sampled examples.
The public data reproduces the method and its settings, not the original
sample sequence or a bitwise identical model. The provided visual and final
downstream checkpoints support direct evaluation independently of pretraining.
