# Copyright 2025 The Qwen Team and HuggingFace Inc.
# SPDX-License-Identifier: Apache-2.0
"""Native visual transformer: temporal patch embedding, learned positions and 2D rotary attention."""

import hashlib
import json
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils import checkpoint


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class VisualPatchEmbed(nn.Module):
    def __init__(self, hidden_size, patch_size):
        super().__init__()
        self.proj = nn.Conv3d(
            3,
            hidden_size,
            kernel_size=(2, patch_size, patch_size),
            stride=(2, patch_size, patch_size),
            bias=True,
        )

    def forward(self, image):
        video = image.to(self.proj.weight.dtype).unsqueeze(2).expand(-1, -1, 2, -1, -1)
        return self.proj(video).squeeze(2).flatten(2).transpose(1, 2)


class VisualEmbeddings(nn.Module):
    def __init__(self, hidden_size=1024, patch_size=16, num_position_embeddings=2304):
        super().__init__()
        side = math.isqrt(num_position_embeddings)
        if side * side != num_position_embeddings:
            raise ValueError("Qwen learned position table must have a square grid")
        self.patch_size = patch_size
        self.num_grid_per_side = side
        self.patch_embed = VisualPatchEmbed(hidden_size, patch_size)
        self.pos_embed = nn.Embedding(num_position_embeddings, hidden_size)

    def forward_adapter(self, image):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("Qwen visual encoder expects a BCHW three-channel image")
        batch, _, height, width = image.shape
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("Image dimensions must be divisible by patch size")
        height, width = (height // self.patch_size, width // self.patch_size)
        if height % 2 or width % 2:
            raise ValueError(
                "Qwen patch grid dimensions must be divisible by spatial_merge_size=2"
            )
        tokens = self.patch_embed(image)
        positions = (
            self.pos_embed.weight.float()
            .reshape(self.num_grid_per_side, self.num_grid_per_side, -1)
            .permute(2, 0, 1)[None]
        )
        positions = (
            F.interpolate(
                positions, size=(height, width), mode="bilinear", align_corners=True
            )
            .flatten(2)
            .transpose(1, 2)
        )
        tokens = tokens + positions.to(tokens.dtype)
        return (tokens, height, width, batch, height * width, tokens.shape[-1])


class VisualAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, use_flash_attn, flash_deterministic):
        super().__init__()
        if hidden_size % num_heads or hidden_size // num_heads % 4:
            raise ValueError("Qwen attention head dimension must be divisible by four")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scaling = self.head_dim ** (-0.5)
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.use_flash_attn = use_flash_attn
        self.flash_deterministic = flash_deterministic

    def _rotary(self, query, key, height, width):
        device = query.device
        spatial_dim = self.head_dim // 2
        inverse = 1.0 / 10000.0 ** (
            torch.arange(0, spatial_dim, 2, device=device).float() / spatial_dim
        )
        rows, cols = torch.meshgrid(
            torch.arange(height, device=device),
            torch.arange(width, device=device),
            indexing="ij",
        )
        row_angles = rows.flatten().float()[:, None] * inverse[None]
        col_angles = cols.flatten().float()[:, None] * inverse[None]
        angles = torch.cat((row_angles, col_angles), dim=-1)
        angles = torch.cat((angles, angles), dim=-1)[None, :, None]
        cos, sin = (angles.cos(), angles.sin())

        def rotate(tensor):
            first, second = tensor.float().chunk(2, dim=-1)
            return (
                tensor.float() * cos + torch.cat((-second, first), dim=-1) * sin
            ).to(tensor.dtype)

        return (rotate(query), rotate(key))

    def forward(self, tokens, height, width):
        batch, count, dim = tokens.shape
        if count != height * width:
            raise ValueError("Token count does not match the patch grid")
        query, key, value = (
            self.qkv(tokens).reshape(batch, count, 3, self.num_heads, -1).unbind(2)
        )
        query, key = self._rotary(query, key, height, width)
        from .attention import attention

        context = attention(
            query,
            key,
            value,
            backend=getattr(self, "attention_backend", "auto"),
            deterministic=self.flash_deterministic,
            module=self,
        )
        return self.proj(context.reshape(batch, count, dim))


class VisualMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.linear_fc1 = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(intermediate_size, hidden_size, bias=True)

    def forward(self, tokens):
        return self.linear_fc2(F.gelu(self.linear_fc1(tokens), approximate="tanh"))


class VisualBlock(nn.Module):
    def __init__(
        self,
        hidden_size=1024,
        intermediate_size=4096,
        num_heads=16,
        with_cp=True,
        drop_path=0.0,
        use_flash_attn=True,
        flash_deterministic=True,
    ):
        super().__init__()
        if not 0 <= drop_path < 1:
            raise ValueError("drop_path must be in [0, 1)")
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-06)
        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-06)
        self.attn = VisualAttention(
            hidden_size, num_heads, use_flash_attn, flash_deterministic
        )
        self.mlp = VisualMLP(hidden_size, intermediate_size)
        self.with_cp = with_cp
        self.drop_path_rate = drop_path

    def _drop_path(self, tensor):
        if not self.training or self.drop_path_rate == 0:
            return tensor
        keep = 1 - self.drop_path_rate
        gate = tensor.new_empty(tensor.shape[0], 1, 1).bernoulli_(keep)
        return tensor * gate / keep

    def forward(self, tokens, height, width):

        def inner(value):
            value = value + self._drop_path(self.attn(self.norm1(value), height, width))
            return value + self._drop_path(self.mlp(self.norm2(value)))

        if self.with_cp and tokens.requires_grad:
            return checkpoint.checkpoint(inner, tokens)
        return inner(tokens)


def build_core(
    pretrained,
    with_cp=True,
    drop_path_rate=0.1,
    use_flash_attn=True,
    flash_deterministic=True,
    checkpoint_sha256=None,
    hidden_size=1024,
    intermediate_size=4096,
    num_heads=16,
    depth=24,
    patch_size=16,
    num_position_embeddings=2304,
):
    """Return native embeddings, transformer blocks and a strict loading receipt."""
    embeddings = VisualEmbeddings(hidden_size, patch_size, num_position_embeddings)
    rates = torch.linspace(0, drop_path_rate, depth).tolist()
    layers = nn.ModuleList(
        [
            VisualBlock(
                hidden_size,
                intermediate_size,
                num_heads,
                with_cp,
                rate,
                use_flash_attn,
                flash_deterministic,
            )
            for rate in rates
        ]
    )
    receipt = dict(loaded_tensors=0, loaded_parameters=0, pretrained=None)
    if pretrained is not None:
        from safetensors import safe_open

        path = str(Path(pretrained).resolve())
        digest = file_sha256(path)
        if checkpoint_sha256 is not None and digest != checkpoint_sha256:
            raise ValueError("Qwen pretrained checkpoint SHA256 mismatch")
        manifest_path = Path(path).parent / "config.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("file") == Path(path).name:
                if manifest.get("sha256") != digest:
                    raise ValueError("Qwen export manifest SHA256 mismatch")
                receipt.update(
                    model=manifest.get("name"), config_sha256=file_sha256(manifest_path)
                )
        expected = {
            "embeddings." + key: parameter
            for key, parameter in embeddings.named_parameters()
        }
        expected.update(
            {"layers." + key: parameter for key, parameter in layers.named_parameters()}
        )
        with safe_open(path, framework="pt", device="cpu") as source:
            actual_keys = set(source.keys())
            if actual_keys != set(expected):
                raise ValueError(
                    "Qwen visual checkpoint keys mismatch: missing=%s unexpected=%s"
                    % (
                        sorted(set(expected) - actual_keys),
                        sorted(actual_keys - set(expected)),
                    )
                )
            with torch.no_grad():
                for key, parameter in expected.items():
                    tensor = source.get_tensor(key)
                    if tensor.shape != parameter.shape:
                        raise ValueError("Qwen checkpoint shape mismatch for " + key)
                    parameter.copy_(tensor)
                    if not torch.equal(parameter, tensor.to(parameter.dtype)):
                        raise RuntimeError(
                            "Qwen checkpoint exact-copy verification failed: " + key
                        )
        receipt.update(
            pretrained=path,
            checkpoint_sha256=digest,
            loaded_tensors=len(expected),
            loaded_parameters=sum((p.numel() for p in expected.values())),
            key_mapping={
                "model.visual." + key[len("embeddings.") :]
                if key.startswith("embeddings.")
                else "model.visual.blocks." + key[len("layers.") :]: key
                for key in expected
            },
        )
    return (embeddings, layers, receipt)
