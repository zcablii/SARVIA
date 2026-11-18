# Installation

Use separate environments for pretraining and downstream fine-tuning. The two
stacks use different versions of the vision and training libraries.

## Standalone encoder

Python 3.10 or newer, PyTorch, NumPy, Pillow and safetensors are sufficient:

```bash
python -m pip install -e .
```

OpenMMLab, the language model and CUDA extensions are not needed to extract
features with `sarvia.load_model` on CPU.

## Pretraining

```bash
python3.11 -m venv .venv-pretrain
source .venv-pretrain/bin/activate
# Install a PyTorch wheel appropriate for your GPU and CUDA runtime first.
python -m pip install -e .
python -m pip install -r adaptation/requirements.txt
```

The recipes pin Swift 4.5.3, Transformers 5.10.4, PEFT 0.18.0 and Accelerate
1.11.0. Qwen3.5 also uses the Flash Linear Attention and causal-conv1d packages.
Use a recent CUDA-enabled PyTorch build supported by these packages. Base model
revisions are pinned in the three YAML configurations. LoRA covers the language
model, visual core and merger, with independent component learning rates.

## Downstream

The benchmark code uses MMCV 1.7.0, MMSegmentation 0.30.0, MMDetection 2.28.2
and MMRotate 0.3.4. It uses UPerNet, Cascade R-CNN and Oriented R-CNN with the
published spatial adapter.

For RTX PRO 6000 Blackwell, use Python 3.11 and PyTorch 2.7.1 with CUDA 12.8:

```bash
python3.11 -m venv .venv-downstream
source .venv-downstream/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'setuptools<81' wheel ninja 'numpy<2'
python -m pip install -e .

# Point this at a CUDA toolkit matching the PyTorch wheel.
export CUDA_HOME=/path/to/cuda-12.8
export TORCH_CUDA_ARCH_LIST=12.0
python scripts/install_downstream.py --jobs 4
```

The installer verifies the MMCV source archive, uses the C++17 compiler flag
required by modern PyTorch, and builds the native deformable-attention
extension. A CUDA-enabled PyTorch wheel alone does not include the `nvcc`
compiler. The CUDA toolkit selected by `CUDA_HOME` must match the wheel.

For Ampere/Ada GPUs, select an appropriate architecture list, such as `8.6` for
RTX 3090 or `8.9` for L40. Torch 2 uses SDPA. Torch 1.13 environments can use
FlashAttention 2 for the same attention operation; their CUDA, Python and
extension versions must be built together. Low-level kernel and floating-point
differences can affect numerical reproducibility.

The spatial adapter requires the bundled deformable-attention implementation.
Its compressed value projections must not be replaced by a generic operator
with different parameter dimensions.

## Checks

```bash
python -m pip install pytest
python -m pytest tests -q
```

The default tests use CPU. Data integration checks are enabled by setting
`SARVIA_DATA` and `SARVIA_OPTICAL` to the downloaded bundle directories. GPU
smokes are separate from the CPU tests and do not constitute a full benchmark
reproduction.
