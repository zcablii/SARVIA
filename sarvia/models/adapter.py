# Copyright (c) Shanghai AI Lab. All rights reserved.
"""Spatial adapter used for all six downstream benchmarks."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.init import normal_
from timm.models.layers import trunc_normal_
from mmcv.runner import BaseModule
from .adapter_modules import (
    SpatialPriorModule,
    InteractionBlock,
    deform_inputs,
    LayerNorm,
    MSDeformAttn,
)
from .transformer import build_core


class SARVIAAdapter(BaseModule):
    def __init__(
        self,
        pretrained,
        size="large",
        drop_path_rate=0.1,
        init_values=0.0,
        with_cp=True,
        interaction_indexes=None,
        conv_inplane=64,
        n_points=4,
        cffn_ratio=0.25,
        deform_ratio=0.25,
        normalize_vit_feature=True,
        attention_backend="auto",
        spatial_prior_fp32=True,
    ):
        super().__init__()
        if size not in ("base", "large"):
            raise ValueError("size must be base or large")
        width, depth, heads = (768, 12, 12) if size == "base" else (1024, 24, 16)
        self.embeddings, self.layers, self.pretrained_receipt = build_core(
            pretrained,
            hidden_size=width,
            intermediate_size=width * 4,
            num_heads=heads,
            depth=depth,
            with_cp=with_cp,
            drop_path_rate=drop_path_rate,
            use_flash_attn=False,
        )
        for block in self.layers:
            block.attn.attention_backend = attention_backend
        self.embed_dim, self.num_layers = (width, depth)
        self.drop_path_rate = drop_path_rate
        self.interaction_indexes = interaction_indexes or (
            [[0, 3], [4, 5], [6, 7], [8, 11]]
            if depth == 12
            else [[0, 7], [8, 11], [12, 15], [16, 23]]
        )
        if [
            j
            for first, last in self.interaction_indexes
            for j in range(first, last + 1)
        ] != list(range(depth)):
            raise ValueError("Interaction groups must cover each block exactly once")
        self.out_indices = (0, 1, 2, 3)
        self.add_vit_feature = self.use_final_norm = self.only_feat_out = True
        self.normalize_vit_feature = normalize_vit_feature
        self.level_embed = nn.Parameter(torch.zeros(3, width))
        self.spm = SpatialPriorModule(
            inplanes=conv_inplane,
            embed_dim=width,
            out_indices=self.out_indices,
            with_cp=with_cp,
        )
        if spatial_prior_fp32:
            import types

            self.spm.forward = types.MethodType(_spatial_prior_forward, self.spm)
        self.interactions = nn.Sequential(
            *[
                InteractionBlock(
                    dim=width,
                    num_heads=heads,
                    n_points=n_points,
                    init_values=init_values,
                    drop_path=drop_path_rate,
                    norm_layer=nn.LayerNorm,
                    with_cffn=True,
                    cffn_ratio=cffn_ratio,
                    deform_ratio=deform_ratio,
                    extra_extractor=i == 3,
                    with_cp=with_cp,
                )
                for i in range(4)
            ]
        )
        self.up = nn.ConvTranspose2d(width, width, 2, 2)
        self.norm1, self.norm2, self.norm3, self.norm4 = [
            LayerNorm(width) for _ in range(4)
        ]
        for module in (self.spm, self.interactions, self.up):
            module.apply(self._init_weights)
        self.interactions.apply(self._init_deform_weights)
        normal_(self.level_embed)

    @property
    def dtype(self):
        return next(self.embeddings.parameters()).dtype

    def init_weights(self):
        self._is_init = True

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm) or isinstance(m, LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def _init_deform_weights(self, m):
        if isinstance(m, MSDeformAttn):
            m._reset_parameters()

    def _add_level_embed(self, c2, c3, c4):
        c2 = c2 + self.level_embed[0]
        c3 = c3 + self.level_embed[1]
        c4 = c4 + self.level_embed[2]
        return (c2, c3, c4)

    def forward(self, x):
        deform_inputs1, deform_inputs2 = deform_inputs(x)
        x = x.to(self.dtype)
        c1, c2, c3, c4 = self.spm(x)
        c2, c3, c4 = self._add_level_embed(c2, c3, c4)
        c = torch.cat([c2, c3, c4], dim=1)
        x, H, W, bs, n, dim = self.embeddings.forward_adapter(x)
        for i, layer in enumerate(self.interactions):
            indexes = self.interaction_indexes[i]
            blocks = self.layers[indexes[0] : indexes[-1] + 1]
            x, c = layer(x, c, blocks, deform_inputs1, deform_inputs2, H, W)
        c2 = c[:, 0 : c2.size(1), :]
        c3 = c[:, c2.size(1) : c2.size(1) + c3.size(1), :]
        c4 = c[:, c2.size(1) + c3.size(1) :, :]
        c2 = c2.transpose(1, 2).view(bs, dim, H * 2, W * 2).contiguous()
        c3 = c3.transpose(1, 2).view(bs, dim, H, W).contiguous()
        c4 = c4.transpose(1, 2).view(bs, dim, H // 2, W // 2).contiguous()
        c1 = self.up(c2) + c1
        if getattr(self, "normalize_vit_feature", False):
            feature_dtype = x.dtype
            x = F.layer_norm(x.float(), (dim,), eps=1e-06).to(feature_dtype)
        x3 = x.transpose(1, 2).view(bs, dim, H, W).contiguous()
        x1 = F.interpolate(x3, scale_factor=4, mode="bilinear", align_corners=False)
        x2 = F.interpolate(x3, scale_factor=2, mode="bilinear", align_corners=False)
        x4 = F.interpolate(x3, scale_factor=0.5, mode="bilinear", align_corners=False)
        c1, c2, c3, c4 = (c1 + x1, c2 + x2, c3 + x3, c4 + x4)
        f1 = self.norm1(c1.float()).contiguous()
        f2 = self.norm2(c2.float()).contiguous()
        f3 = self.norm3(c3.float()).contiguous()
        f4 = self.norm4(c4.float()).contiguous()
        return [f1, f2, f3, f4]
        return ([f1, f2, f3, f4], x)


def _spatial_prior_forward(self, image):
    with torch.cuda.amp.autocast(enabled=False):
        return SpatialPriorModule.forward(self, image.float())
