"""Detached answer NLL observations for adaptive sampling; no second forward.

Loss is averaged over supervised causal answer tokens per example, then over
examples per task. Statistics never change the native optimization objective.
"""

from __future__ import annotations

import math
from types import MethodType

import numpy as np


def empty_loss_statistics():
    return dict(
        fast=None,
        slow=None,
        reference=None,
        raw_loss=None,
        updates=0,
        samples=0,
        pending_sum=0.0,
        pending_square_sum=0.0,
        pending_samples=0,
        standard_error=None,
        progress=0.0,
        utility=0.0,
    )


def validate_totals(values):
    value = np.asarray(values, dtype=np.float64)
    if (
        value.ndim != 2
        or value.shape[1] != 3
        or not np.all(np.isfinite(value))
        or np.any(value < 0)
        or np.any(value[:, 2] != np.floor(value[:, 2]))
    ):
        raise ValueError("Invalid loss sums, square sums or sample counts")
    n = value[:, 2]
    if np.any((n == 0) & (value[:, :2].sum(axis=1) != 0)):
        raise ValueError("Loss sums require observed samples")
    if np.any(
        value[:, 0] ** 2 > value[:, 1] * n + 1e-6 * np.maximum(1.0, value[:, 0] ** 2)
    ):
        raise ValueError("Inconsistent loss second moment")
    return value


def update_loss_statistics(stat, observation, options):
    total, square, n = validate_totals(
        [
            [
                observation["loss_sum"],
                observation["loss_square_sum"],
                observation["loss_samples"],
            ]
        ]
    )[0]
    stat["pending_sum"] += float(total)
    stat["pending_square_sum"] += float(square)
    stat["pending_samples"] += int(n)
    # Rare tasks accumulate actual draws across windows; no invented observations.
    if stat["pending_samples"] < options["min_loss_samples"]:
        return
    count = stat["pending_samples"]
    mean = stat["pending_sum"] / count
    variance = max(0.0, stat["pending_square_sum"] / count - mean * mean)
    error = math.sqrt(variance / max(1, count - 1))
    if stat["reference"] is None:
        stat["reference"] = max(mean, options["loss_epsilon"])
    for name, alpha in (
        ("fast", options["fast_alpha"]),
        ("slow", options["slow_alpha"]),
    ):
        stat[name] = (
            mean if stat[name] is None else (1 - alpha) * stat[name] + alpha * mean
        )
    fast, slow = stat["fast"], stat["slow"]
    # Noise attenuation is a heuristic, not a statistical significance test.
    delta = slow - fast
    gain = math.copysign(
        max(0.0, abs(delta) - options["loss_noise_weight"] * error), delta
    )
    progress = max(-1.0, min(1.0, gain / max(slow, options["loss_epsilon"])))
    residual = min(1.0, max(0.0, fast / stat["reference"]))
    utility = (
        options["mastery_weight"] * 4 * residual * (1 - residual)
        + options["progress_weight"] * max(progress, 0.0) * residual
        + options["forgetting_weight"] * max(-progress, 0.0)
    )
    stat.update(
        raw_loss=mean,
        standard_error=error,
        progress=progress,
        utility=utility,
        samples=count,
        updates=stat["updates"] + 1,
        pending_sum=0.0,
        pending_square_sum=0.0,
        pending_samples=0,
    )


def validate_loss_statistics(statistics, keys, updates, options):
    if not isinstance(statistics, dict) or set(statistics) != set(keys):
        raise ValueError("Loss statistics do not cover all tasks")
    for stat in statistics.values():
        if not isinstance(stat, dict) or set(stat) != set(empty_loss_statistics()):
            raise ValueError("Malformed loss statistics")
        for name in ("updates", "samples", "pending_samples"):
            if type(stat[name]) is not int or stat[name] < 0:
                raise ValueError("Invalid loss count")
        if (
            stat["updates"] > updates
            or stat["pending_samples"] >= options["min_loss_samples"]
        ):
            raise ValueError("Loss count exceeds completed windows")
        validate_totals(
            [[stat["pending_sum"], stat["pending_square_sum"], stat["pending_samples"]]]
        )
        if stat["updates"] == 0:
            if stat["samples"] or any(
                stat[k] is not None
                for k in ("fast", "slow", "reference", "raw_loss", "standard_error")
            ):
                raise ValueError("Unobserved loss state contains measurements")
        else:
            if stat["samples"] < options["min_loss_samples"]:
                raise ValueError("Loss EMA requires sufficient observed samples")
            for key in ("fast", "slow", "reference", "raw_loss", "standard_error"):
                if (
                    type(stat[key]) not in (int, float)
                    or not math.isfinite(stat[key])
                    or stat[key] < 0
                ):
                    raise ValueError("Invalid loss EMA: " + key)
            if stat["reference"] < options["loss_epsilon"]:
                raise ValueError("Invalid loss reference")
        if (
            type(stat["utility"]) not in (int, float)
            or not math.isfinite(stat["utility"])
            or stat["utility"] < 0
            or type(stat["progress"]) not in (int, float)
            or not -1 <= stat["progress"] <= 1
        ):
            raise ValueError("Invalid loss utility/progress")
        if not stat["updates"] and (stat["utility"] or stat["progress"]):
            raise ValueError("Unobserved loss state contains utility")


def validate_pending(state, schedule):
    totals = validate_totals(state.get("loss_pending"))
    if totals.shape != (len(schedule.controller.keys), 3):
        raise ValueError("Pending loss tasks differ from the schedule")
    expected = (
        (state["step"] - state["committed_step"])
        * schedule.batch_size
        * schedule.accumulation_steps
        * schedule.world_size
    )
    if totals[:, 2].sum() != expected:
        raise ValueError("Pending loss draw count differs from optimizer steps")
    return totals.copy()


class GroupCollator:
    """Keep task metadata outside the template/model input contract."""

    def __init__(self, collate, groups):
        self.collate = collate
        self.groups = {tuple(g.group): i for i, g in enumerate(groups)}

    def __call__(self, rows, *args, **kwargs):
        tagged = ["_sarvia_group" in row for row in rows]
        if any(tagged) and not all(tagged):
            raise ValueError("Mixed tagged and untagged adaptive training examples")
        clean = [{k: v for k, v in row.items() if k != "_sarvia_group"} for row in rows]
        batch = self.collate(clean, *args, **kwargs)
        if all(tagged) and rows:
            import torch

            batch["_sarvia_group_ids"] = torch.tensor(
                [self.groups[tuple(row["_sarvia_group"])] for row in rows]
            )
        return batch


class LossCollector:
    """Rank-local microbatch sums; reduce once per optimizer step on all ranks."""

    def __init__(self, groups, device):
        import torch

        self.totals = torch.zeros((len(groups), 4), dtype=torch.float64, device=device)

    def add(self, logits, labels, group_ids):
        import torch
        import torch.nn.functional as F

        if (
            logits is None
            or logits.ndim != 3
            or tuple(logits.shape[:2]) != tuple(labels.shape)
        ):
            raise ValueError(
                "Loss sampling requires aligned causal logits and labels; fused no-logit loss is unsupported"
            )
        if labels.ndim != 2 or group_ids.numel() != labels.shape[0]:
            raise ValueError("Loss sampling requires one task id per unpacked example")
        with torch.no_grad():
            # Swift may already have sliced logits/labels via logits_to_keep.
            # Supervised positions retain the same causal shift in both paths.
            for row in range(labels.shape[0]):
                targets = labels[row, 1:]
                positions = torch.nonzero(targets != -100, as_tuple=True)[0]
                total = torch.zeros((), device=logits.device, dtype=torch.float64)
                for chunk in positions.split(64):
                    if chunk.numel():
                        total += F.cross_entropy(
                            logits[row, chunk].detach().float(),
                            targets[chunk],
                            reduction="sum",
                        ).double()
                mean = total / max(1, positions.numel())
                valid = torch.isfinite(mean) & (mean >= 0) & (positions.numel() > 0)
                safe = torch.where(valid, mean, 0.0)
                values = torch.stack(
                    (safe, safe * safe, torch.ones_like(safe), (~valid).double())
                )
                self.totals.index_add_(
                    0,
                    group_ids[row : row + 1].to(self.totals.device),
                    values[None].to(self.totals.device),
                )

    def flush(self, expected_samples):
        import torch

        totals = self.totals.clone()
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(totals)
        value = totals.cpu().numpy()
        if value[:, 3].sum() or not np.all(np.isfinite(value)):
            raise ValueError(
                "Nonfinite loss or empty supervised answer in adaptive training"
            )
        if value[:, 2].sum() != expected_samples:
            raise ValueError(
                "Observed loss sample count differs from the optimizer draw budget"
            )
        self.totals.zero_()
        return validate_totals(value[:, :3])


def install_loss_capture(trainer, groups):
    """Observe native outputs, leaving native loss and gradients unchanged."""
    import torch

    if (
        getattr(trainer.args, "use_liger_kernel", False)
        or getattr(trainer.args, "tuner_backend", None) == "unsloth"
        or getattr(trainer.template, "padding_free", False)
        or getattr(trainer.args, "packing", False)
    ):
        raise ValueError(
            "Loss sampling requires unpacked causal SFT with output logits"
        )
    collector = LossCollector(groups, trainer.args.device)
    original = trainer.compute_loss
    if getattr(trainer, "_sarvia_loss_capture", False):
        raise ValueError("Loss capture is already installed")

    def compute_loss(bound, model, inputs, return_outputs=False, **kwargs):
        inputs = dict(inputs)
        ids = inputs.pop("_sarvia_group_ids", None)
        observe = bound.model.training and torch.is_grad_enabled()
        if observe and ids is None:
            raise ValueError("Adaptive training batch is missing task identities")
        labels = inputs.get("labels")
        loss, outputs = original(model, inputs, return_outputs=True, **kwargs)
        if observe:
            logits = (
                outputs.get("logits")
                if isinstance(outputs, dict)
                else getattr(outputs, "logits", None)
            )
            if labels is None:
                raise ValueError("Adaptive training requires answer labels")
            collector.add(logits, labels, ids)
        return (loss, outputs) if return_outputs else loss

    trainer.compute_loss = MethodType(compute_loss, trainer)
    trainer.data_collator = GroupCollator(trainer.data_collator, groups)
    trainer._sarvia_loss_capture = True
    return collector
