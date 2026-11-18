"""Qwen layer decay without importing the other task framework's model registry."""

from mmcv.runner import OPTIMIZER_BUILDERS
from .layer_decay import ReferenceLayerDecayOptimizerConstructor


@OPTIMIZER_BUILDERS.register_module()
class LayerDecayOptimizerConstructor(ReferenceLayerDecayOptimizerConstructor):
    def layer_id(self, name, num_layers):
        if name.startswith("backbone.embeddings."):
            return 0
        return super().layer_id(name, num_layers)


@OPTIMIZER_BUILDERS.register_module()
class TransferOptimizerConstructor(LayerDecayOptimizerConstructor):
    """Multiply new-module LRs while preserving reference layer/decay rules.

    Unlike SegmentationOptimizerConstructor, this keeps every reference
    weight-decay exemption and layer assignment, including level_embed at layer
    zero.
    """

    def add_params(self, params, module, **kwargs):
        import math

        multiplier = float(self.paramwise_cfg["new_module_lr_mult"])
        if not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("new_module_lr_mult must be finite and positive")
        reference = []
        super().add_params(reference, module, **kwargs)
        for group in reference:
            roles = {}
            for name, parameter in zip(group["param_names"], group["params"]):
                role = (
                    "core"
                    if name.startswith(("backbone.embeddings.", "backbone.layers."))
                    else "adapter"
                    if name.startswith("backbone.")
                    else "head"
                )
                if role not in roles:
                    scale = 1.0 if role == "core" else multiplier
                    roles[role] = dict(
                        group,
                        params=[],
                        param_names=[],
                        role=role,
                        group_name=role + "_" + group["group_name"],
                        lr=group["lr"] * scale,
                        lr_scale=group["lr_scale"] * scale,
                    )
                roles[role]["params"].append(parameter)
                roles[role]["param_names"].append(name)
            params.extend(roles.values())


from mmcv.runner import DefaultOptimizerConstructor, HOOKS, Hook


@OPTIMIZER_BUILDERS.register_module()
class SegmentationOptimizerConstructor(DefaultOptimizerConstructor):
    """Separate pretrained core from newly initialized adapter and task heads.

    The final native block gets base_lr * core_lr_mult. Decay only the core,
    down to embeddings at layer 0. Spatial level embeddings are NEW parameters.
    """

    def add_params(self, params, module, prefix="", is_dcn_module=None):
        settings = self.paramwise_cfg
        depth = int(settings["num_layers"])
        if len(module.backbone.layers) != depth:
            raise ValueError("Configured layer count differs from native backbone")
        decay = float(settings["layer_decay_rate"])
        core = float(settings["core_lr_mult"])
        adapter = float(settings["adapter_lr_mult"])
        if not 0 < decay <= 1 or core <= 0 or adapter <= 0:
            raise ValueError("Invalid learning rate multipliers")
        groups = {}
        seen = set()
        for name, p in module.named_parameters():
            if not p.requires_grad:
                continue
            if id(p) in seen:
                raise ValueError("Parameter assigned more than once: " + name)
            seen.add(id(p))
            if name.startswith("backbone.embeddings."):
                role = "core"
                layer = 0
                scale = core * decay**depth
            elif name.startswith("backbone.layers."):
                role = "core"
                layer = int(name.split(".")[2]) + 1
                if not 1 <= layer <= depth:
                    raise ValueError("Native layer index out of range")
                scale = core * decay ** (depth - layer)
            elif name.startswith("backbone."):
                role = "adapter"
                layer = None
                scale = adapter
            else:
                role = "head"
                layer = None
                scale = 1.0
            no_decay = (
                p.ndim <= 1
                or name.endswith(".bias")
                or "pos_embed" in name
                or ("position_embedding" in name)
            )
            wd = 0.0 if no_decay else self.base_wd
            group_name = f"{role}_{layer}_{('no_decay' if no_decay else 'decay')}"
            if group_name not in groups:
                groups[group_name] = dict(
                    params=[],
                    param_names=[],
                    lr=self.base_lr * scale,
                    lr_scale=scale,
                    weight_decay=wd,
                    group_name=group_name,
                    role=role,
                    layer_id=layer,
                )
            groups[group_name]["params"].append(p)
            groups[group_name]["param_names"].append(name)
        params.extend(groups.values())


def optimizer_audit(optimizer):
    groups = []
    seen = set()
    for g in optimizer.param_groups:
        for p in g["params"]:
            if id(p) in seen:
                raise RuntimeError("Duplicate optimizer parameter")
            seen.add(id(p))
        groups.append(
            dict(
                name=g.get("group_name"),
                role=g.get("role"),
                layer_id=g.get("layer_id"),
                initial_lr=g.get("initial_lr", g["lr"]),
                weight_decay=g["weight_decay"],
                parameter_count=sum((p.numel() for p in g["params"])),
                param_names=g.get("param_names", []),
            )
        )
    return dict(
        groups=groups, trainable_parameters=sum((g["parameter_count"] for g in groups))
    )


@HOOKS.register_module()
class OptimizerAuditHook(Hook):
    def before_run(self, runner):
        from pathlib import Path
        from .data import dump

        report = optimizer_audit(runner.optimizer)
        model = runner.model.module if hasattr(runner.model, "module") else runner.model
        expected = sum((p.numel() for p in model.parameters() if p.requires_grad))
        if expected != report["trainable_parameters"]:
            raise RuntimeError("Optimizer omitted trainable parameters")
        if runner.rank == 0:
            dump(Path(runner.work_dir) / "optimizer_groups.json", report)
            for role in ["core", "adapter", "head"]:
                groups = [g for g in report["groups"] if g["role"] == role]
                rates = [g["initial_lr"] for g in groups]
                if not rates:
                    runner.logger.info("LR audit %s: no trainable parameters", role)
                    continue
                runner.logger.info(
                    "LR audit %s: min=%g max=%g parameters=%s",
                    role,
                    min(rates),
                    max(rates),
                    sum((g["parameter_count"] for g in groups)),
                )
