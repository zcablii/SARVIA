"""Load a public visual encoder without a language model or OpenMMLab."""

import json
from pathlib import Path
import torch
from torch import nn
from .models.transformer import build_core


class SARVIA(nn.Module):
    """Normalized RGB input in [-1,1]; returns a raster-ordered feature map."""

    def __init__(self, directory, *, gradient_checkpointing=False):
        super().__init__()
        directory = Path(directory)
        config = json.loads((directory / "config.json").read_text())
        self.config = config
        self.embeddings, self.layers, self.receipt = build_core(
            directory / config["file"],
            checkpoint_sha256=config["sha256"],
            hidden_size=config["hidden_size"],
            intermediate_size=config["intermediate_size"],
            num_heads=config["num_heads"],
            depth=config["depth"],
            drop_path_rate=0.0,
            with_cp=gradient_checkpointing,
            use_flash_attn=False,
        )
        for block in self.layers:
            block.attn.attention_backend = "auto"

    def forward(self, image):
        tokens, height, width, batch, _, channels = self.embeddings.forward_adapter(
            image
        )
        for block in self.layers:
            tokens = block(tokens, height, width)
        return tokens.transpose(1, 2).reshape(batch, channels, height, width)


def load_model(directory, *, device="cpu", **kwargs):
    return SARVIA(directory, **kwargs).to(device)
