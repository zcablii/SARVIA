"""Deterministic image and domain tasks with explicit input requirements."""

from __future__ import annotations
import json
from dataclasses import dataclass
from functools import wraps
from typing import Callable
import numpy as np
from PIL import Image
from .spatial_tasks import (
    cropped_patch_inpainting,
    flipped_patch_recognition,
    reference_patch_order_9,
)
from .grounding_tasks import GROUNDING_DEFAULTS, polygon_crop_grounding

QUADRANTS = ("TL", "TR", "BL", "BR")


@dataclass(frozen=True)
class TaskDefinition:
    builder: Callable
    min_pool_size: int = 1
    allowed_options: frozenset = frozenset()
    required_capabilities: tuple[str, ...] = ("model_image",)
    required_metadata: tuple[str, ...] = ()
    datasets: tuple[str, ...] = ()


TASK_REGISTRY: dict[str, TaskDefinition] = {}


def register_task(
    name: str,
    builder: Callable,
    min_pool_size: int = 1,
    allowed_options: tuple[str, ...] = (),
    required_capabilities: tuple[str, ...] = ("model_image",),
    required_metadata: tuple[str, ...] = (),
    datasets: tuple[str, ...] = (),
) -> None:
    """Register a deterministic task with explicit capability and metadata requirements."""
    if (
        not name
        or name in TASK_REGISTRY
        or (not callable(builder))
        or (min_pool_size < 1)
    ):
        raise ValueError(
            "Task registration requires a unique name, callable builder and positive pool size."
        )
    requirements = (required_capabilities, required_metadata, datasets)
    if any(
        (
            isinstance(items, str)
            or not all((isinstance(item, str) and item for item in items))
            for items in requirements
        )
    ):
        raise ValueError("Task requirements must be collections of nonempty strings.")

    @wraps(builder)
    def build(context):
        task = builder(context)
        from .task_coverage import apply_spatial_augmentation

        augmentation_context = dict(
            context, options=dict(context.get("options", {}), name=name)
        )
        return apply_spatial_augmentation(augmentation_context, task)

    TASK_REGISTRY[name] = TaskDefinition(
        build,
        min_pool_size,
        frozenset(allowed_options),
        tuple(required_capabilities),
        tuple(required_metadata),
        tuple(datasets),
    )


def validate_task_context(name: str, context: dict) -> None:
    """Fail before generation when a configured task cannot use this sample."""
    if name not in TASK_REGISTRY:
        raise ValueError(f"Unknown task: {name!r}.")
    definition = TASK_REGISTRY[name]
    dataset = context.get("dataset_id", "<unknown>")
    if definition.datasets and dataset not in definition.datasets:
        raise ValueError(
            f"Task {name!r} does not support dataset {dataset!r}; allowed datasets: {definition.datasets}."
        )
    available = set(context.get("capabilities", ()))
    missing = sorted(set(definition.required_capabilities) - available)
    if missing:
        raise ValueError(
            f"Task {name!r} on dataset {dataset!r} requires capabilities: {missing}."
        )
    metadata = context.get("metadata", {})
    missing = [key for key in definition.required_metadata if metadata.get(key) is None]
    if missing:
        raise ValueError(
            f"Task {name!r} on dataset {dataset!r} requires metadata fields: {missing}."
        )


def _tiles(array):
    h, w = array.shape[:2]
    return [
        array[: h // 2, : w // 2],
        array[: h // 2, w // 2 :],
        array[h // 2 :, : w // 2],
        array[h // 2 :, w // 2 :],
    ]


def reference_patch_order(image: Image.Image, rng: np.random.Generator) -> dict | None:
    if image.width % 2 or image.height % 2:
        raise ValueError("Patch-order image dimensions must be even.")
    pieces = _tiles(np.asarray(image))
    if len({piece.tobytes() for piece in pieces}) != 4:
        return None
    order = rng.permutation(4)
    if np.array_equal(order, np.arange(4)):
        order = np.roll(order, 1)
    montage = np.concatenate(
        [
            np.concatenate([pieces[order[0]], pieces[order[1]]], axis=1),
            np.concatenate([pieces[order[2]], pieces[order[3]]], axis=1),
        ],
        axis=0,
    )
    answer = (np.argsort(order) + 1).tolist()
    return {
        "images": [image, Image.fromarray(montage)],
        "prompt": "Image 1 is the original; image 2 has its 2×2 patches shuffled. Number positions 1–4 left-to-right, top-to-bottom. Return only a JSON list of image-2 positions that reconstruct image 1 in that order.",
        "answer": json.dumps(answer),
        "operations": {
            "shuffled_original_quadrants": (order + 1).tolist(),
            "answer_original_order_shuffled_positions": answer,
        },
    }


def exact_crop_occurs(image: Image.Image, crop: Image.Image) -> bool:
    """Check every pixel-aligned origin without constructing sliding-window tensors.

    A high-transition crop row is a cheap exact byte-search anchor. Every anchor
    match is verified against the complete RGB crop, so there are no hash or
    same-coordinate assumptions. Repeated/constant rows remain correct.
    """
    full = np.asarray(image.convert("RGB"))
    part = np.asarray(crop.convert("RGB"))
    height, width = part.shape[:2]
    if height > full.shape[0] or width > full.shape[1] or height == 0 or (width == 0):
        return False
    transitions = np.count_nonzero(part[:, 1:] != part[:, :-1], axis=(1, 2))
    anchor = int(np.argmax(transitions))
    needle = part[anchor].tobytes()
    for y in range(full.shape[0] - height + 1):
        line = full[y + anchor].tobytes()
        offset = line.find(needle)
        while offset != -1:
            x, channel = divmod(offset, 3)
            if (
                channel == 0
                and x <= full.shape[1] - width
                and np.array_equal(full[y : y + height, x : x + width], part)
            ):
                return True
            offset = line.find(needle, offset + 1)
    return False


def crop_match(
    image: Image.Image,
    distractors: list[Image.Image],
    rng: np.random.Generator,
    crop_fraction: float = 0.5,
) -> dict | None:
    if len(distractors) != 2 or not 0.1 <= crop_fraction <= 0.8:
        raise ValueError(
            "Crop-match requires exactly two distractors and crop_fraction in [0.1,0.8]."
        )
    if len({im.tobytes() for im in [image, *distractors]}) != 3:
        return None
    width, height = (
        max(1, round(image.width * crop_fraction)),
        max(1, round(image.height * crop_fraction)),
    )
    x = int(rng.integers(0, image.width - width + 1))
    y = int(rng.integers(0, image.height - height + 1))
    box = [x, y, x + width, y + height]
    crop = image.crop(box)
    if any((exact_crop_occurs(other, crop) for other in distractors)):
        return None
    originals = [image, *distractors]
    order = rng.permutation(3)
    answer = int(np.flatnonzero(order == 0)[0]) + 1
    return {
        "images": [crop, *[originals[i] for i in order]],
        "prompt": "Image 1 is a crop; images 2–4 are candidates 1–3. Which candidate contains the crop without rotation? Answer only 1, 2, or 3.",
        "answer": str(answer),
        "operations": {
            "crop_box": box,
            "crop_fraction": crop_fraction,
            "candidate_order_source_then_distractors": order.tolist(),
            "source_candidate_position": answer,
        },
    }


def sar_quadrant_mean(
    array: np.ndarray,
    image: Image.Image,
    db_min: float = -70,
    db_max: float = -10,
    tie_margin: float = 0.05,
    representation: str = "amplitude_rgb",
) -> dict | None:
    if not np.isfinite(array).all() or not 0 <= tie_margin < 1:
        raise ValueError(
            "Quadrant target needs a finite array and tie_margin in [0,1)."
        )
    power = np.abs(array.astype(np.complex128)) ** 2
    means = np.array([part.mean() for part in _tiles(power)], np.float64)
    order = np.argsort(means)
    strongest = int(order[-1])
    gap = (means[strongest] - means[order[-2]]) / max(means[strongest], 1e-24)
    if gap <= tie_margin:
        return None
    displayed_db = (
        np.asarray(image)[:, :, 0].astype(np.float64) / 255 * (db_max - db_min) + db_min
    )
    displayed_power = 10 ** (displayed_db / 10)
    visible_means = np.array([part.mean() for part in _tiles(displayed_power)])
    visible_order = np.argsort(visible_means)
    visible_gap = (
        visible_means[visible_order[-1]] - visible_means[visible_order[-2]]
    ) / max(visible_means.max(), 1e-24)
    if int(visible_order[-1]) != strongest or visible_gap <= tie_margin:
        return None
    if representation == "vitp_multiscale":
        display_description = (
            f"Use the red channel: log power from {db_min:g} to {db_max:g} dB. "
        )
    elif representation == "amplitude_rgb":
        display_description = (
            f"Grayscale shows log power from {db_min:g} to {db_max:g} dB. "
        )
    else:
        raise ValueError(f"Unsupported quadrant image representation: {representation}")
    return {
        "images": [image],
        "prompt": display_description
        + "Which quadrant has the highest mean linear power (squared amplitude)? Answer only TL, TR, BL, or BR.",
        "answer": QUADRANTS[strongest],
        "operations": {
            "quadrant_mean_power": means.tolist(),
            "rendered_reconstructed_mean_power": visible_means.tolist(),
            "relative_top_gap": float(gap),
            "rendered_relative_top_gap": float(visible_gap),
            "tie_margin": tie_margin,
            "target": QUADRANTS[strongest],
        },
    }


def _reference_builder(context):
    task = reference_patch_order(context["model_image"], context["rng"])
    if task:
        if context.get("raw_kind") == "none":
            task["prompt"] = task["prompt"].replace("SAR image", "image")
        task.update(image_sources=[context["source"], None], candidates=[])
    return task


def _crop_builder(context):
    options = context["options"]
    if options.get("candidates", 3) != 3:
        raise ValueError("crop_match currently supports exactly 3 candidates.")
    chip = context["source"]
    unique = {
        other["image"].tobytes(): other
        for other in context["pool"]
        if other["sha256"] != chip["sha256"]
        and other["image"].tobytes() != chip["image"].tobytes()
    }
    if len(unique) < 2:
        return None
    choices = context["rng"].choice(len(unique), size=2, replace=False)
    distractors = [list(unique.values())[int(i)] for i in choices]
    task = crop_match(
        chip["image"],
        [d["image"] for d in distractors],
        context["rng"],
        crop_fraction=float(options.get("crop_fraction", 0.5)),
    )
    if task:
        if context.get("raw_kind") == "none":
            task["prompt"] = task["prompt"].replace("SAR images", "images")
        originals = [chip, *distractors]
        ordered = [
            originals[i]
            for i in task["operations"]["candidate_order_source_then_distractors"]
        ]
        task.update(image_sources=[None, *ordered], candidates=ordered)
    return task


def _quadrant_builder(context):
    rendering = context["source"]["rendering"]
    task = sar_quadrant_mean(
        context["raw_sar"],
        context["model_image"],
        db_min=rendering["db_min"],
        db_max=rendering["db_max"],
        tie_margin=float(context["options"].get("tie_margin", 0.05)),
        representation=rendering.get("representation", "amplitude_rgb"),
    )
    if task:
        task.update(image_sources=[context["source"]], candidates=[])
    return task


def _spatial_builder(context, builder):
    options = {key: value for key, value in context["options"].items() if key != "name"}
    task = builder(context["model_image"], context["rng"], **options)
    if task:
        task.update(image_sources=[None] * len(task["images"]), candidates=[])
    return task


def _reference_nine_builder(context):
    return _spatial_builder(context, reference_patch_order_9)


def _flip_builder(context):
    return _spatial_builder(context, flipped_patch_recognition)


def _inpainting_builder(context):
    return _spatial_builder(context, cropped_patch_inpainting)


def _grounding_builder(context):
    return _spatial_builder(context, polygon_crop_grounding)


register_task("reference_patch_order", _reference_builder)
register_task(
    "crop_match",
    _crop_builder,
    min_pool_size=3,
    allowed_options=("crop_fraction", "candidates"),
)
register_task(
    "sar_quadrant_mean",
    _quadrant_builder,
    allowed_options=("tie_margin",),
    required_capabilities=("model_image", "complex_sar", "intensity_visibility"),
)
register_task("reference_patch_order_9", _reference_nine_builder)
register_task("flipped_patch_recognition", _flip_builder)
register_task(
    "cropped_patch_inpainting", _inpainting_builder, allowed_options=("max_attempts",)
)
register_task(
    "polygon_crop_grounding",
    _grounding_builder,
    allowed_options=tuple(GROUNDING_DEFAULTS),
)
from .domain_spatial import register_spatial_tasks
from .domain_multiview import register_multiview_tasks

register_spatial_tasks(register_task)
register_multiview_tasks(register_task)
