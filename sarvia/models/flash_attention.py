import inspect

import torch
import torch.nn as nn
from einops import rearrange

flash_attn_unpadded_qkvpacked_func = None


def _flash_function():
    # Importing an extension can initialize CUDA. Defer it until an attention
    # module is actually requested, after the worker selects its CUDA device.
    global flash_attn_unpadded_qkvpacked_func
    if flash_attn_unpadded_qkvpacked_func is None:
        from flash_attn import flash_attn_interface

        flash_attn_unpadded_qkvpacked_func = getattr(
            flash_attn_interface, "flash_attn_unpadded_qkvpacked_func", None
        )
        if flash_attn_unpadded_qkvpacked_func is None:
            flash_attn_unpadded_qkvpacked_func = (
                flash_attn_interface.flash_attn_varlen_qkvpacked_func
            )
    return flash_attn_unpadded_qkvpacked_func


def unpad_input(x, mask):
    lengths = mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(mask.flatten(), as_tuple=False).flatten()
    cumulative = torch.cat((lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)))
    return (
        x.reshape(-1, x.shape[-1]).index_select(0, indices),
        indices,
        cumulative,
        int(lengths.max()),
    )


def pad_input(x, indices, batch, length):
    result = x.new_zeros(batch * length, x.shape[-1]).index_copy(0, indices, x)
    return result.reshape(batch, length, x.shape[-1])


class FlashAttention(nn.Module):
    """Implement the scaled dot product attention with softmax.
    Arguments
    ---------
        softmax_scale: The temperature to use for the softmax attention.
                      (default: 1/sqrt(d_keys) where d_keys is computed at
                      runtime)
        attention_dropout: The dropout rate to apply to the attention
                           (default: 0.0)
    """

    def __init__(
        self,
        softmax_scale=None,
        attention_dropout=0.0,
        device=None,
        dtype=None,
        deterministic=False,
    ):
        super().__init__()
        self.softmax_scale = softmax_scale
        self.dropout_p = attention_dropout
        self.set_deterministic(deterministic)

    def set_deterministic(self, deterministic):
        """Opt into the installed FlashAttention deterministic backward kernel.

        This does not make other CUDA operators deterministic. Default False
        retains the original call signature for older FlashAttention versions.
        An explicitly requested mode must never silently fall back.
        """
        if not isinstance(deterministic, bool):
            raise TypeError("deterministic must be a bool")
        function = _flash_function()
        if deterministic:
            try:
                parameter = inspect.signature(function).parameters.get("deterministic")
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    "Cannot verify FlashAttention deterministic support"
                ) from exc
            if parameter is None or parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
                raise RuntimeError(
                    "Installed FlashAttention lacks deterministic keyword support"
                )
        self.deterministic = deterministic

    def forward(
        self,
        qkv,
        key_padding_mask=None,
        causal=False,
        cu_seqlens=None,
        max_s=None,
        need_weights=False,
    ):
        """Implements the multihead softmax attention.
        Arguments
        ---------
            qkv: The tensor containing the query, key, and value. (B, S, 3, H, D) if key_padding_mask is None
                if unpadded: (nnz, 3, h, d)
            key_padding_mask: a bool tensor of shape (B, S)
        """
        assert not need_weights
        assert qkv.dtype in [torch.float16, torch.bfloat16]
        assert qkv.is_cuda
        deterministic_kwargs = {"deterministic": True} if self.deterministic else {}

        if cu_seqlens is None:
            batch_size = qkv.shape[0]
            seqlen = qkv.shape[1]
            if key_padding_mask is None:
                qkv = rearrange(qkv, "b s ... -> (b s) ...")
                max_s = seqlen
                cu_seqlens = torch.arange(
                    0,
                    (batch_size + 1) * seqlen,
                    step=seqlen,
                    dtype=torch.int32,
                    device=qkv.device,
                )
                output = flash_attn_unpadded_qkvpacked_func(
                    qkv,
                    cu_seqlens,
                    max_s,
                    self.dropout_p if self.training else 0.0,
                    softmax_scale=self.softmax_scale,
                    causal=causal,
                    **deterministic_kwargs,
                )
                output = rearrange(output, "(b s) ... -> b s ...", b=batch_size)
            else:
                nheads = qkv.shape[-2]
                x = rearrange(qkv, "b s three h d -> b s (three h d)")
                x_unpad, indices, cu_seqlens, max_s = unpad_input(x, key_padding_mask)
                x_unpad = rearrange(
                    x_unpad, "nnz (three h d) -> nnz three h d", three=3, h=nheads
                )
                output_unpad = flash_attn_unpadded_qkvpacked_func(
                    x_unpad,
                    cu_seqlens,
                    max_s,
                    self.dropout_p if self.training else 0.0,
                    softmax_scale=self.softmax_scale,
                    causal=causal,
                    **deterministic_kwargs,
                )
                output = rearrange(
                    pad_input(
                        rearrange(output_unpad, "nnz h d -> nnz (h d)"),
                        indices,
                        batch_size,
                        seqlen,
                    ),
                    "b s (h d) -> b s h d",
                    h=nheads,
                )
        else:
            assert max_s is not None
            output = flash_attn_unpadded_qkvpacked_func(
                qkv,
                cu_seqlens,
                max_s,
                self.dropout_p if self.training else 0.0,
                softmax_scale=self.softmax_scale,
                causal=causal,
                **deterministic_kwargs,
            )

        return output, None
