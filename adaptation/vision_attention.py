"""Batch independent equal-length vision sequences through native SDPA.

Only the attention dispatch changes. QKV/projection modules, RoPE, image
boundaries and the autograd graph retain their ordinary Transformers contract.
"""

from collections import defaultdict


def batched_vision_sdpa(query, key, value, lengths, *, scale, dropout=0.0):
    import torch
    import torch.nn.functional as F

    if sum(lengths) != query.shape[0] or any(n <= 0 for n in lengths):
        raise ValueError("Vision attention sequence boundaries do not match QKV")
    if query.shape != key.shape or query.shape != value.shape:
        raise ValueError("Vision SDPA requires equal QKV shapes")
    buckets = defaultdict(list)
    for i, length in enumerate(lengths):
        buckets[length].append(i)
    if len(buckets) == 1:
        length = lengths[0]
        q, k, v = [
            x.reshape(len(lengths), length, *x.shape[1:]).transpose(1, 2)
            for x in (query, key, value)
        ]
        return (
            F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout, is_causal=False, scale=scale
            )
            .transpose(1, 2)
            .reshape_as(query)
        )
    chunks = [x.split(lengths, dim=0) for x in (query, key, value)]
    restored = [None] * len(lengths)
    for length, indices in buckets.items():
        q, k, v = [
            torch.stack([parts[i] for i in indices]).transpose(1, 2) for parts in chunks
        ]
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=dropout, is_causal=False, scale=scale
        ).transpose(1, 2)
        for i, block in zip(indices, out.unbind(0)):
            restored[i] = block
    return torch.cat(restored, dim=0)


def install_batched_vision_sdpa():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling

    cls = modeling.Qwen3_5VisionAttention
    if getattr(cls, "_sarpre_batched_sdpa", False):
        return
    original = cls.forward

    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, **kwargs):
        if (
            self.config._attn_implementation != "sdpa"
            or kwargs.get("output_attentions", False)
            or (self.training and self.attention_dropout != 0.0)
        ):
            return original(
                self, hidden_states, cu_seqlens, position_embeddings, **kwargs
            )
        length = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(length, 3, self.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        q, k = modeling.apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        # All vision blocks and their checkpoint recomputations share this
        # boundary tensor. Cache only on that tensor, never across batches.
        try:
            version = cu_seqlens._version
        except RuntimeError:  # Inference tensors deliberately have no version counter.
            version = None
        cached = getattr(cu_seqlens, "_sarpre_vision_lengths", None)
        if version is None or cached is None or cached[0] != version:
            lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
            if version is not None:
                cu_seqlens._sarpre_vision_lengths = (version, lengths)
        else:
            lengths = cached[1]
        out = batched_vision_sdpa(
            q,
            k,
            v,
            lengths,
            scale=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
        )
        return self.proj(out.reshape(length, -1).contiguous())

    cls.forward = forward
    cls._sarpre_batched_sdpa = True
    print("SARVIA: batched independent vision SDPA enabled", flush=True)
