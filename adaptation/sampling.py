"""Loss-adaptive sampling with immutable, delayed draw windows.

Only the main process owns the controller. Workers receive complete draw
tokens, never a mutable probability table. An update at the end of window k
sets window k+2: k+1 is already sealed before workers can prefetch it. The
loader checks that one complete window exceeds its prefetch bound. Checkpoints
store the probability schedule, not the (potentially prefetched) sampler cursor.
"""

from __future__ import annotations
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from types import MethodType
import numpy as np

DEFAULTS = dict(
    enabled=True,
    mode="loss",
    window_steps=100,
    warmup_windows=2,
    min_updates=2,
    fast_alpha=0.5,
    slow_alpha=0.1,
    exploration=0.1,
    smoothing=0.25,
    max_change_ratio=2.0,
    max_base_ratio=4.0,
    progress_weight=2.0,
    forgetting_weight=2.0,
    mastery_weight=1.0,
    seed=3407,
    source_weights={},
    family_weights={},
    min_loss_samples=32,
    loss_epsilon=1e-06,
    loss_noise_weight=1.0,
)


def adaptive_sampling_options(supplied=None):
    supplied = {} if supplied is None else supplied
    if supplied.get("mode", "loss") != "loss":
        raise ValueError("This implementation supports loss-based sampling")
    if not isinstance(supplied, dict) or set(supplied) - set(DEFAULTS):
        raise ValueError("Unknown adaptive_sampling options")
    result = dict(DEFAULTS, **supplied)
    if type(result["enabled"]) is not bool:
        raise ValueError("adaptive_sampling.enabled must be boolean")
    if (
        type(result["loss_epsilon"]) not in (int, float)
        or not math.isfinite(result["loss_epsilon"])
        or result["loss_epsilon"] <= 0
    ):
        raise ValueError("loss_epsilon must be positive and finite")
    for key in ("window_steps", "warmup_windows", "min_updates", "min_loss_samples"):
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(f"adaptive_sampling.{key} must be a positive integer")
    if type(result["seed"]) is not int or result["seed"] < 0:
        raise ValueError("adaptive_sampling.seed must be a nonnegative integer")
    for key in ("fast_alpha", "slow_alpha", "exploration", "smoothing"):
        if (
            not isinstance(result[key], (int, float))
            or isinstance(result[key], bool)
            or (not 0 < result[key] <= 1)
        ):
            raise ValueError(f"adaptive_sampling.{key} must be in (0, 1]")
    if result["fast_alpha"] <= result["slow_alpha"]:
        raise ValueError("fast_alpha must exceed slow_alpha")
    for key in (
        "max_change_ratio",
        "max_base_ratio",
        "progress_weight",
        "forgetting_weight",
        "mastery_weight",
        "loss_noise_weight",
    ):
        value = result[key]
        minimum = 1 if key.endswith("ratio") else 0
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or (not math.isfinite(value))
            or (value < minimum)
        ):
            raise ValueError(f"adaptive_sampling.{key} must be finite and >= {minimum}")
    for key in ("source_weights", "family_weights"):
        if not isinstance(result[key], dict):
            raise ValueError(f"adaptive_sampling.{key} must be a mapping")
        for name, value in result[key].items():
            if (
                not isinstance(name, str)
                or not name
                or isinstance(value, bool)
                or (not isinstance(value, (int, float)))
                or (not math.isfinite(value))
                or (value < 0)
                or (key == "family_weights" and value == 0)
            ):
                constraint = "nonnegative" if key == "source_weights" else "positive"
                raise ValueError(
                    f"adaptive_sampling.{key} requires finite {constraint} weights"
                )
    if result["source_weights"] and (
        not any((v > 0 for v in result["source_weights"].values()))
    ):
        raise ValueError("source_weights must retain at least one positive source")
    return result


@dataclass(frozen=True)
class SamplingGroup:
    dataset_id: str
    task: str
    difficulty: str
    family: str
    group: tuple[int, int]
    weight: float = 1.0
    baseline: float = 0.0
    score_metric: str = "accuracy"

    @property
    def key(self):
        return json.dumps(
            [self.dataset_id, self.task, self.difficulty], separators=(",", ":")
        )

    @property
    def bucket(self):
        return self.dataset_id


def dataset_groups(dataset):
    """Read sealed task specs; difficulty identifies an actual task recipe."""
    result = []
    for si, ti in dataset.groups:
        source = dataset.sources[si]
        spec = source["tasks"][ti]
        result.append(
            SamplingGroup(
                source["id"],
                spec["name"],
                str(spec.get("difficulty", "default")),
                spec.get("family", "default"),
                (si, ti),
                float(spec.get("weight", 1.0)),
                float(spec.get("baseline", 0.0)),
                spec.get("score_metric", "accuracy"),
            )
        )
    return result


def active_sampling_groups(groups, options):
    """Remove disabled sources while preserving original dataset group indices.

    Zero-valued keys may outlive their groups in a saved controller. Positive
    keys must still match available sources exactly; omitted sources are errors.
    """
    groups = list(groups)
    weights = options.get("source_weights", {})
    sources = {g.dataset_id for g in groups}
    if weights and (
        not sources <= set(weights)
        or any(
            (weight > 0 and source not in sources for source, weight in weights.items())
        )
    ):
        raise ValueError(
            "source_weights must name exactly the available sources; only zero-weight keys may be absent"
        )
    active = [g for g in groups if weights.get(g.dataset_id, 1.0) > 0]
    if not active:
        raise ValueError("source_weights leave no active training groups")
    return active


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _normalise(weights):
    values = np.asarray(weights, dtype=np.float64)
    if (
        values.ndim != 1
        or not len(values)
        or (not np.all(np.isfinite(values)))
        or np.any(values <= 0)
    ):
        raise ValueError("Sampling weights must be finite and positive")
    values = values / values.max()
    values /= values.sum()
    if np.any(values <= 0):
        raise ValueError("Sampling weights underflow")
    return values


def _bounded_distribution(target, lower, upper, mass):
    """Project by multiplicative water filling without breaking fixed quotas."""
    if lower.sum() > mass + 1e-10 or upper.sum() < mass - 1e-10:
        raise ValueError("Infeasible probability bounds")
    lo, hi = (0.0, 1.0)
    while np.minimum(upper, np.maximum(lower, hi * target)).sum() < mass - 1e-14:
        hi *= 2
    for _ in range(100):
        middle = (lo + hi) / 2
        if np.minimum(upper, np.maximum(lower, middle * target)).sum() < mass:
            lo = middle
        else:
            hi = middle
    return np.minimum(upper, np.maximum(lower, (lo + hi) / 2 * target))


class AdaptiveController:
    """Maintain source marginals; adapt tasks across families within a source."""

    def __init__(self, groups, options=None):
        self.options = adaptive_sampling_options(options)
        self.groups = active_sampling_groups(groups, self.options)
        self.keys = [group.key for group in self.groups]
        if not self.groups or len(set(self.keys)) != len(self.keys):
            raise ValueError(
                "Adaptive groups must have unique dataset/task/difficulty keys"
            )
        for group in self.groups:
            if (
                not 0 <= group.baseline < 1
                or not group.family
                or (not group.score_metric)
            ):
                raise ValueError(
                    "Each group needs a family, metric and baseline in [0, 1)"
                )
        sources = list(dict.fromkeys((g.dataset_id for g in self.groups)))
        families = set((g.family for g in self.groups))
        family_weights = self.options["family_weights"]
        disabled_sources = any(
            (v == 0 for v in self.options["source_weights"].values())
        )
        if family_weights and (
            not families <= set(family_weights)
            or (not disabled_sources and set(family_weights) != families)
        ):
            raise ValueError(
                "family_weights must name exactly the active sources/families"
            )
        source_p = dict(
            zip(
                sources,
                _normalise(
                    [self.options["source_weights"].get(s, 1.0) for s in sources]
                ),
            )
        )
        self.buckets = defaultdict(list)
        initial_families = defaultdict(list)
        for index, group in enumerate(self.groups):
            self.buckets[group.bucket].append(index)
            initial_families[group.dataset_id, group.family].append(index)
        self.p0 = np.zeros(len(self.groups), dtype=np.float64)
        for source in sources:
            available = [b for b in initial_families if b[0] == source]
            family_p = _normalise(
                [self.options["family_weights"].get(b[1], 1.0) for b in available]
            )
            for bucket, fraction in zip(available, family_p):
                indices = initial_families[bucket]
                self.p0[indices] = (
                    source_p[source]
                    * fraction
                    * _normalise([self.groups[i].weight for i in indices])
                )
        self.probabilities = self.p0.copy()
        from .loss import empty_loss_statistics

        self.loss_statistics = {key: empty_loss_statistics() for key in self.keys}
        self.updates = 0
        self.contract = _digest(
            dict(
                groups=[asdict(g) for g in self.groups],
                options=self.options,
                budget_scope="dataset",
            )
        )

    def update(self, observations, *, completed_windows):
        """Loss observations are sums of per-example answer-token mean NLL;
        only within-task normalized level and progress affect sampling.
        """
        if set(observations) != set(self.keys):
            raise ValueError("Every adaptive group needs one controller observation")
        from .loss import update_loss_statistics

        for key in self.keys:
            update_loss_statistics(
                self.loss_statistics[key], observations[key], self.options
            )
        self.updates += 1
        if completed_windows < self.options["warmup_windows"]:
            return self.probabilities.copy()
        desired = self.p0.copy()
        utilities = {}
        ready = np.asarray(
            [
                self.loss_statistics[k]["updates"] >= self.options["min_updates"]
                for k in self.keys
            ]
        )
        for key in self.keys:
            utilities[key] = self.loss_statistics[key]["utility"]
        for indices in self.buckets.values():
            indices = np.asarray(indices)
            if not np.all(ready[indices]):
                desired[indices] = self.probabilities[indices]
                continue
            base = self.p0[indices]
            mass = base.sum()
            utility = np.asarray([utilities[self.keys[i]] for i in indices])
            weighted = base * utility
            if weighted.sum() > 1e-14:
                desired[indices] = (
                    self.options["exploration"] * base
                    + (1 - self.options["exploration"])
                    * mass
                    * weighted
                    / weighted.sum()
                )
        target = (1 - self.options["smoothing"]) * self.probabilities + self.options[
            "smoothing"
        ] * desired
        lower = np.maximum(
            self.options["exploration"] * self.p0,
            self.probabilities / self.options["max_change_ratio"],
        )
        upper = np.minimum(
            self.options["max_base_ratio"] * self.p0,
            self.probabilities * self.options["max_change_ratio"],
        )
        result = self.p0.copy()
        for indices in self.buckets.values():
            result[indices] = _bounded_distribution(
                target[indices], lower[indices], upper[indices], self.p0[indices].sum()
            )
        self.probabilities = result
        return result.copy()

    def state_dict(self):
        return dict(
            contract=self.contract,
            updates=self.updates,
            probabilities=self.probabilities.tolist(),
            base_probabilities=self.p0.tolist(),
            groups=[asdict(group) for group in self.groups],
            options=self.options,
            loss_statistics=self.loss_statistics,
        )

    def load_state_dict(self, state):
        if state.get("contract") != self.contract:
            raise ValueError(
                "Adaptive controller configuration/groups/budget scope changed on resume"
            )
        p = np.asarray(state["probabilities"], dtype=np.float64)
        if p.shape != self.p0.shape or np.any(p <= 0) or (not np.all(np.isfinite(p))):
            raise ValueError("Invalid saved adaptive probabilities")
        for indices in self.buckets.values():
            if not math.isclose(
                p[indices].sum(), self.p0[indices].sum(), abs_tol=1e-10
            ):
                raise ValueError("Saved adaptive probabilities violate source quotas")
        self.updates = int(state["updates"])
        from .loss import validate_loss_statistics

        validate_loss_statistics(
            state.get("loss_statistics"), self.keys, self.updates, self.options
        )
        self.loss_statistics = json.loads(json.dumps(state["loss_statistics"]))
        self.probabilities = p


@dataclass(frozen=True)
class AdaptiveDraw:
    index: int
    group: tuple[int, int]
    window: int
    version: int


class AdaptiveIndexedDataset:
    """Worker-side adapter; an immutable token completely specifies a draw."""

    def __init__(self, dataset, *, max_attempts=None, options=None):
        self.dataset = dataset
        self.max_attempts = max_attempts
        self.preview_groups = (
            active_sampling_groups(dataset_groups(dataset), options)
            if options
            and any((v == 0 for v in options.get("source_weights", {}).values()))
            else None
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if isinstance(index, AdaptiveDraw):
            kwargs = (
                {}
                if self.max_attempts is None
                else dict(max_attempts=self.max_attempts)
            )
            return self.dataset.sample(index.index, group=index.group, **kwargs)[0]
        if self.preview_groups is not None:
            kwargs = (
                {}
                if self.max_attempts is None
                else dict(max_attempts=self.max_attempts)
            )
            group = self.preview_groups[index % len(self.preview_groups)].group
            return self.dataset.sample(index, group=group, **kwargs)[0]
        return self.dataset[index]


class StrictEncodedDataset:
    """Strict lazy encoding without allocating an epoch-sized fallback shuffle."""

    def __init__(self, dataset, encode, *, track_groups=False):
        self.dataset, self.encode = (dataset, encode)
        self.track_groups = track_groups

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        result = self.encode(self.dataset[index], return_length=True)
        if self.track_groups and isinstance(index, AdaptiveDraw):
            result = dict(result, _sarvia_group=list(index.group))
        return result


class WindowSchedule:
    def __init__(
        self,
        controller,
        *,
        total_steps,
        batch_size,
        accumulation_steps,
        world_size=1,
        dataset_identity="",
    ):
        self.controller = controller
        self.total_steps, self.batch_size = (int(total_steps), int(batch_size))
        self.accumulation_steps, self.world_size = (
            int(accumulation_steps),
            int(world_size),
        )
        if (
            min(
                self.total_steps,
                self.batch_size,
                self.accumulation_steps,
                self.world_size,
            )
            < 1
        ):
            raise ValueError("Adaptive training requires a positive finite draw budget")
        self.window_steps = controller.options["window_steps"]
        self.window_batches = self.window_steps * self.accumulation_steps
        self.window_draws = self.window_batches * self.batch_size * self.world_size
        self.total_batches = self.total_steps * self.accumulation_steps
        self.seed = controller.options["seed"]
        self.committed_step = 0
        self.loss_pending = np.zeros((len(controller.keys), 3), dtype=np.float64)
        initial = dict(version=0, probabilities=controller.p0.tolist())
        self.windows = {0: dict(initial), 1: dict(initial)}
        self.contract = _digest(
            dict(
                controller=controller.contract,
                total_steps=total_steps,
                batch_size=batch_size,
                accumulation_steps=accumulation_steps,
                world_size=world_size,
                dataset_identity=dataset_identity,
            )
        )

    def validate_prefetch(self, num_workers, prefetch_factor):
        horizon = num_workers * prefetch_factor + self.accumulation_steps + 1
        if self.window_batches <= horizon:
            raise ValueError(
                f"Adaptive window has {self.window_batches} microbatches, but must exceed prefetch bound {horizon}; increase window_steps or reduce workers/prefetch"
            )

    def commit(self, step, observations):
        if step % self.window_steps or step <= self.committed_step:
            raise ValueError(
                "Loss updates must occur at increasing complete window boundaries"
            )
        expected = self.committed_step // self.window_steps + 1
        if step // self.window_steps != expected:
            raise ValueError("A loss aggregation window was skipped")
        if hasattr(self, "loss_pending"):
            if (
                sum((item.get("loss_samples", 0) for item in observations.values()))
                != self.window_draws
            ):
                raise ValueError(
                    "Loss observations must cover the complete draw window"
                )
        completed = step // self.window_steps
        probabilities = self.controller.update(
            observations, completed_windows=completed
        )
        target = completed + 1
        if target in self.windows:
            raise ValueError("Cannot rewrite an already sealed adaptive draw window")
        self.windows[target] = dict(
            version=self.controller.updates, probabilities=probabilities.tolist()
        )
        self.committed_step = step
        if hasattr(self, "loss_pending"):
            self.loss_pending.fill(0)

    def draw_plan(self, window):
        if window not in self.windows:
            raise RuntimeError(
                "Worker prefetch reached an unsealed window; controller/prefetch contract violated"
            )
        recipe = self.windows[window]
        probabilities = np.asarray(recipe["probabilities"])
        entropy = int(_digest([self.seed, "adaptive-window-v1", window])[:16], 16)
        rng = np.random.default_rng(entropy)
        buckets = list(self.controller.buckets.values())
        masses = np.asarray([self.controller.p0[indices].sum() for indices in buckets])
        cumulative = np.cumsum(masses / masses.sum()) * self.window_draws
        cumulative[-1] = self.window_draws
        assignments = np.searchsorted(
            cumulative, np.arange(self.window_draws) + rng.random(), side="right"
        )
        rng.shuffle(assignments)
        groups = np.empty(self.window_draws, dtype=np.int64)
        for bucket, indices in enumerate(buckets):
            locations = np.flatnonzero(assignments == bucket)
            weights = probabilities[indices]
            groups[locations] = rng.choice(
                indices, size=len(locations), p=weights / weights.sum()
            )
        return (int(recipe["version"]), groups)

    def state_dict(self, *, step):
        if not self.committed_step <= step < self.committed_step + self.window_steps:
            raise ValueError(
                "Checkpoint step is inconsistent with completed controller windows"
            )
        result = dict(
            protocol="adaptive_windows_v1",
            contract=self.contract,
            step=int(step),
            committed_step=self.committed_step,
            windows=self.windows,
            controller=self.controller.state_dict(),
        )
        if hasattr(self, "loss_pending"):
            result["loss_pending"] = self.loss_pending.tolist()
        return result

    def load_state_dict(self, state):
        if (
            state.get("protocol") != "adaptive_windows_v1"
            or state.get("contract") != self.contract
        ):
            raise ValueError(
                "Adaptive resume changed dataset, options, budget, batch size or world size"
            )
        windows = {int(k): v for k, v in state["windows"].items()}
        committed = int(state["committed_step"])
        if set(windows) != set(range(committed // self.window_steps + 2)):
            raise ValueError(
                "Adaptive checkpoint has missing or unexpected draw windows"
            )
        if (
            committed % self.window_steps
            or not committed <= state["step"] < committed + self.window_steps
        ):
            raise ValueError("Adaptive checkpoint step/window mismatch")
        for recipe in windows.values():
            p = np.asarray(recipe["probabilities"])
            if (
                p.shape != self.controller.p0.shape
                or not np.all(np.isfinite(p))
                or np.any(p <= 0)
            ):
                raise ValueError("Malformed sealed draw window")
        self.controller.load_state_dict(state["controller"])
        self.windows, self.committed_step = (windows, committed)
        if hasattr(self, "loss_pending"):
            from .loss import validate_pending

            self.loss_pending = validate_pending(state, self)


class AdaptiveBatchSampler:
    """A single indexed epoch; rank shards are disjoint and resume skips draws."""

    def __init__(self, schedule, *, rank=0, skip_batches=0):
        self.schedule, self.rank, self.skip_batches = (schedule, rank, skip_batches)
        self.epoch = 0
        self.batch_size, self.drop_last = (schedule.batch_size, True)
        if (
            not 0 <= rank < schedule.world_size
            or not 0 <= skip_batches <= schedule.total_batches
        ):
            raise ValueError("Invalid rank or adaptive resume batch offset")

    def set_epoch(self, epoch):
        if epoch != 0:
            raise ValueError("Adaptive draw budget must fit one indexed epoch")
        self.epoch = epoch

    def __len__(self):
        return self.schedule.total_batches - self.skip_batches

    def __iter__(self):
        schedule, cached_window, plan, version = (self.schedule, None, None, None)
        for batch in range(self.skip_batches, schedule.total_batches):
            window = batch // schedule.window_batches
            if window != cached_window:
                version, plan = schedule.draw_plan(window)
                cached_window = window
            first = (batch * schedule.world_size + self.rank) * schedule.batch_size
            yield [
                AdaptiveDraw(
                    index,
                    schedule.controller.groups[
                        int(plan[index % schedule.window_draws])
                    ].group,
                    window,
                    version,
                )
                for index in range(first, first + schedule.batch_size)
            ]


def _dataset_identity(dataset):
    directory = getattr(dataset, "directory", None)
    seals = {}
    if directory is not None:
        for name in ("manifest.json", "sources.json"):
            path = Path(directory) / name
            if path.is_file():
                seals[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return _digest(dict(seals=seals, config=getattr(dataset, "config", {})))


def sampling_binding(schedule, train_dataset, args):
    """Bind measured controller state to a run, release and task implementation.

    The launcher supplies the full model/optimizer experiment contract.
    The fallback supports direct Trainer use and lightweight CPU integration.
    """
    from adaptation.state import make_binding

    train_identity = _dataset_identity(train_dataset)
    release = getattr(train_dataset, "release_identity", None)
    if release is None:
        release = _digest(getattr(train_dataset, "release", dict(train=train_identity)))
    task = getattr(train_dataset, "task_identity", None)
    if task is None:
        task = _digest(
            dict(
                config=getattr(train_dataset, "config", {}),
                pack=getattr(train_dataset, "pack", None),
            )
        )
    argument_contract = {}
    for key in (
        "model",
        "model_type",
        "learning_rate",
        "weight_decay",
        "warmup_ratio",
        "warmup_steps",
        "lr_scheduler_type",
        "optim",
        "adam_beta1",
        "adam_beta2",
        "adam_epsilon",
        "seed",
        "data_seed",
        "bf16",
        "fp16",
        "gradient_checkpointing",
    ):
        value = getattr(args, key, None)
        if value is not None:
            argument_contract[key] = (
                value if isinstance(value, (str, bool, float, int)) else str(value)
            )
    run_contract = os.environ.get("SARVIA_RUN_CONTRACT")
    if run_contract is None:
        run_contract = _digest(
            dict(
                schedule=schedule.contract,
                args=argument_contract,
                release=release,
                task=task,
            )
        )
    return make_binding(
        schedule,
        run_id=os.environ.get("SARVIA_RUN_ID", str(Path(args.output_dir).resolve())),
        run_contract=run_contract,
        release_identity=release,
        task_identity=task,
        details=dict(purpose="training"),
    )


def _checkpoint_optimizer_step(directory):
    path = Path(directory) / "trainer_state.json"
    if not path.is_file():
        raise ValueError("Adaptive full resume requires checkpoint/trainer_state.json")
    value = json.loads(path.read_text()).get("global_step")
    if type(value) is not int or value < 0:
        raise ValueError("Trainer checkpoint has an invalid optimizer step")
    name = Path(directory).name
    if (
        name.startswith("checkpoint-")
        and name[11:].isdigit()
        and (value != int(name[11:]))
    ):
        raise ValueError("Trainer checkpoint directory and optimizer step disagree")
    return value


def install_adaptive_training(
    trainer, train_dataset, options, *, resume_checkpoint=None, state_binding=None
):
    """Attach to Swift's native Trainer without replacing its optimization loop."""
    import torch
    from transformers import TrainerCallback
    from adaptation.state import SamplingStateStore

    options = adaptive_sampling_options(options)
    if not options["enabled"]:
        raise ValueError("Adaptive training must be explicitly enabled")
    args = trainer.args
    if (
        getattr(args, "deepspeed", None)
        or getattr(args, "fsdp", None)
        or getattr(args, "group_by_length", False)
        or getattr(args, "ignore_data_skip", False)
        or getattr(args, "auto_find_batch_size", False)
        or (getattr(trainer.template, "sequence_parallel_size", 1) != 1)
    ):
        raise ValueError(
            "Adaptive sampling supports fixed-batch single GPU/DDP, no sequence/tensor parallelism"
        )
    groups = dataset_groups(train_dataset)
    controller = AdaptiveController(groups, options)
    groups = controller.groups
    schedule = WindowSchedule(
        controller,
        total_steps=args.max_steps,
        batch_size=args.per_device_train_batch_size,
        accumulation_steps=args.gradient_accumulation_steps,
        world_size=trainer.accelerator.num_processes,
        dataset_identity=_dataset_identity(train_dataset),
    )
    if (
        len(train_dataset)
        != schedule.total_batches * schedule.batch_size * schedule.world_size
    ):
        raise ValueError(
            "Adaptive dataset length must equal the complete global optimizer draw budget"
        )
    workers = args.dataloader_num_workers
    prefetch = getattr(args, "dataloader_prefetch_factor", None) or 2
    schedule.validate_prefetch(workers, prefetch)
    store = SamplingStateStore(
        Path(args.output_dir) / "adaptive_sampling",
        state_binding or sampling_binding(schedule, train_dataset, args),
    )
    resumed_step, resume_document = (0, None)
    if resume_checkpoint is True:
        from transformers.trainer_utils import get_last_checkpoint

        resume_checkpoint = get_last_checkpoint(args.output_dir)
        if resume_checkpoint is None:
            raise ValueError("No checkpoint is available for adaptive resume")
    elif resume_checkpoint is False:
        resume_checkpoint = None
    if resume_checkpoint is not None:
        path = Path(resume_checkpoint) / "adaptive_sampling.json"
        if not path.is_file():
            raise ValueError(
                "Adaptive full resume requires checkpoint/adaptive_sampling.json"
            )
        resumed_step = _checkpoint_optimizer_step(resume_checkpoint)
        resume_document = store.load_checkpoint(path, expected_step=resumed_step)
        schedule.load_state_dict(resume_document["state"])
    collector = None
    from .loss import install_loss_capture

    collector = install_loss_capture(trainer, groups)

    def publish(action, description):
        """Publish on rank zero and surface filesystem errors on every rank."""
        payload = [None]
        if trainer.accelerator.is_main_process:
            try:
                action()
                payload[0] = dict(error=None)
            except Exception as exc:
                payload[0] = dict(error=f"{type(exc).__name__}: {exc}")
        if torch.distributed.is_initialized():
            torch.distributed.broadcast_object_list(payload, src=0)
        if payload[0] is None or payload[0]["error"]:
            error = (
                "No rank-zero publication result"
                if payload[0] is None
                else payload[0]["error"]
            )
            raise RuntimeError(description + ": " + error)

    def get_train_dataloader(bound_trainer, skip_batches=0):
        from swift.dataloader import DataLoaderShard

        sampler = AdaptiveBatchSampler(
            schedule,
            rank=bound_trainer.accelerator.process_index,
            skip_batches=skip_batches,
        )
        parameters = dict(
            batch_sampler=sampler,
            collate_fn=bound_trainer.data_collator,
            num_workers=workers,
            pin_memory=args.dataloader_pin_memory,
            persistent_workers=args.dataloader_persistent_workers,
        )
        if workers:
            parameters["prefetch_factor"] = prefetch
            context = getattr(args, "dataloader_multiprocessing_context", None)
            if context:
                parameters["multiprocessing_context"] = context
        parameters["generator"] = torch.Generator().manual_seed(options["seed"])
        return DataLoaderShard(
            bound_trainer.train_dataset,
            device=bound_trainer.accelerator.device,
            **parameters,
        )

    class AdaptiveCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            if state.global_step != resumed_step:
                raise ValueError(
                    "Trainer and adaptive checkpoint disagree on consumed optimizer steps"
                )
            if resume_document is None:
                publish(
                    lambda: store.initialize(schedule.state_dict(step=0)),
                    "Sampling initialization failed",
                )
            else:
                publish(
                    lambda: store.resume(
                        resume_document, expected_step=state.global_step
                    ),
                    "Sampling checkpoint resume failed",
                )
            return control

        def on_step_end(self, args, state, control, **kwargs):
            if collector is not None:
                expected = (
                    schedule.batch_size
                    * schedule.accumulation_steps
                    * schedule.world_size
                )
                schedule.loss_pending += collector.flush(expected)
            if state.global_step % options["window_steps"]:
                return control
            completed = state.global_step // options["window_steps"]
            observations = {group.key: {} for group in groups}
            if collector is not None:
                for group, (total, square, count) in zip(groups, schedule.loss_pending):
                    observations[group.key].update(
                        loss_sum=float(total),
                        loss_square_sum=float(square),
                        loss_samples=int(count),
                    )
            payload = [None]
            if trainer.accelerator.is_main_process:
                try:
                    schedule.commit(state.global_step, observations)
                    store.record_update(
                        schedule.state_dict(step=state.global_step),
                        observations=observations,
                    )
                    payload[0] = dict(
                        state=schedule.state_dict(step=state.global_step), error=None
                    )
                except Exception as exc:
                    payload[0] = dict(state=None, error=f"{type(exc).__name__}: {exc}")
            if torch.distributed.is_initialized():
                torch.distributed.broadcast_object_list(payload, src=0)
            if payload[0]["error"]:
                raise RuntimeError(
                    "Adaptive controller update failed: " + payload[0]["error"]
                )
            schedule.load_state_dict(payload[0]["state"])
            metrics = {
                f"adaptive_sampling/planned_probability/{g.dataset_id}/{g.task}/{g.difficulty}": float(
                    p
                )
                for g, p in zip(groups, controller.probabilities)
            }
            for group in groups:
                if collector is not None:
                    for name in (
                        "raw_loss",
                        "fast",
                        "slow",
                        "reference",
                        "progress",
                        "utility",
                        "samples",
                        "standard_error",
                    ):
                        value = controller.loss_statistics[group.key][name]
                        if value is not None:
                            metrics[
                                f"adaptive_sampling/loss/{name}/{group.dataset_id}/{group.task}/{group.difficulty}"
                            ] = value
            metrics["adaptive_sampling/activation_window"] = (
                state.global_step // options["window_steps"] + 1
            )
            trainer.log(metrics)
            return control

        def on_save(self, args, state, control, **kwargs):

            def save():
                path = (
                    Path(args.output_dir)
                    / f"checkpoint-{state.global_step}"
                    / "adaptive_sampling.json"
                )
                if not path.parent.is_dir():
                    raise ValueError(
                        "Trainer checkpoint directory missing for adaptive state"
                    )
                store.save_checkpoint(path, schedule.state_dict(step=state.global_step))

            publish(save, "Sampling checkpoint publication failed")
            return control

    trainer.get_train_dataloader = MethodType(get_train_dataloader, trainer)
    trainer.add_callback(AdaptiveCallback())
    trainer.adaptive_schedule = schedule
    trainer.adaptive_state_store = store
    return schedule
