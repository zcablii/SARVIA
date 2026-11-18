"""Parameter-free downstream attention dispatch, preserving precision/masks.

Torch2 SDPA is preferred (it already dispatches to fused Flash kernels).
Torch1 CUDA half/bfloat16 uses the installed FlashAttention extension. FP32
is never silently downcast merely to make FlashAttention applicable.
"""

from functools import lru_cache
import importlib.metadata

import torch
from torch.nn import functional as F

BACKENDS = ("auto", "sdpa", "flash", "math")


@lru_cache(None)
def external_flash(deterministic=True):
    from .flash_attention import FlashAttention

    return FlashAttention(attention_dropout=0.0, deterministic=deterministic)


@lru_cache(None)
def flash_status():
    try:
        version = importlib.metadata.version("flash-attn")
        external_flash(True)
        return version, None
    except (
        ImportError,
        OSError,
        RuntimeError,
        importlib.metadata.PackageNotFoundError,
    ) as error:
        return None, type(error).__name__ + ": " + str(error)


def record(module, backend, query):
    if module is not None:
        module._attention_runtime = dict(
            backend=backend,
            dtype=str(query.dtype),
            tokens=int(query.shape[1]),
            heads=int(query.shape[2]),
            head_dim=int(query.shape[3]),
        )


def flash_supported(query):
    version, _ = flash_status()
    if version is None:
        return False
    # FA1 cannot backpropagate heads wider than 64 on consumer Ampere/Ada.
    if version.startswith("1.") and query.shape[-1] > 64:
        return torch.cuda.get_device_capability(query.device) in ((8, 0), (9, 0))
    return True


def attention(
    query,
    key,
    value,
    *,
    backend="auto",
    deterministic=True,
    key_padding_mask=None,
    module=None,
):
    """BLHD tensors; mask True means a real (non-padding) token."""
    if backend not in BACKENDS:
        raise ValueError("Unknown attention backend: " + str(backend))
    sdpa = getattr(F, "scaled_dot_product_attention", None)
    flash_eligible = query.is_cuda and query.dtype in (torch.float16, torch.bfloat16)
    selected = backend
    if selected == "auto":
        if sdpa is not None:
            selected = "sdpa"
        elif flash_eligible and flash_supported(query):
            selected = "flash"
        else:
            selected = "math"
    if selected == "flash":
        if not flash_eligible:
            raise RuntimeError(
                "FlashAttention requires CUDA FP16/BF16; no implicit precision conversion is permitted"
            )
        if not flash_supported(query):
            raise RuntimeError(
                "Installed FlashAttention cannot train this head dimension on this GPU; use auto or install FlashAttention 2"
            )
        result, _ = external_flash(deterministic)(
            torch.stack((query, key, value), dim=2),
            key_padding_mask=key_padding_mask,
            causal=False,
        )
        record(module, "flash_attn_" + str(flash_status()[0]), query)
        return result
    q, k, v = (x.transpose(1, 2) for x in (query, key, value))
    if selected == "sdpa":
        if sdpa is None:
            raise RuntimeError(
                "PyTorch SDPA requires Torch2; select auto/flash in the Torch1 environment"
            )
        mask = None if key_padding_mask is None else key_padding_mask[:, None, None, :]
        # Torch2.7/sm120's FP32 efficient kernel produced incorrect results for
        # unaligned head widths (e.g. Qwen2/2.5-VL D=80). Keep true FP32 math.
        workaround = (
            query.is_cuda
            and query.dtype == torch.float32
            and query.shape[-1] % 32 != 0
            and torch.__version__.startswith("2.7.")
            and torch.cuda.get_device_capability(query.device)[0] == 12
        )
        if workaround:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel(SDPBackend.MATH):
                result = sdpa(
                    q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False
                ).transpose(1, 2)
        else:
            result = sdpa(
                q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False
            ).transpose(1, 2)
        record(
            module,
            "torch_sdpa_math_fp32_alignment" if workaround else "torch_sdpa",
            query,
        )
        return result
    # Numerically stable fallback; no FP16 QK overflow.
    with torch.cuda.amp.autocast(enabled=False):
        logits = (q.float() @ k.float().transpose(-1, -2)) * (query.shape[-1] ** -0.5)
        if key_padding_mask is not None:
            logits = logits.masked_fill(
                ~key_padding_mask[:, None, None, :], float("-inf")
            )
        result = (logits.softmax(-1) @ v.float()).transpose(1, 2).to(query.dtype)
    record(module, "math_fp32", query)
    return result
