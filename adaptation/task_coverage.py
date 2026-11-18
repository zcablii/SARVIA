"""Explicit task coverage policy and invertible display-space augmentation.

Transforms never change raw SAR. Only spatial tasks whose targets are equivariant
to the square's rotations/reflections are supported; axis-based extents are not.
"""

from __future__ import annotations
from copy import deepcopy
import hashlib
import json
import numpy as np
from PIL import Image

QUADRANTS = ("TL", "TR", "BL", "BR")
SPATIAL_AUGMENTATION_TASKS = frozenset(
    {
        "sar_quadrant_mean",
        "sar_local_heterogeneity",
        "sar_scattering_concentration",
        "sar_persistent_edges",
        "sar_bright_cluster",
        "sar_texture_direction",
        "sar_low_return_shape",
    }
)
DIRECTIONS = ("horizontal", "diagonal_down_right", "vertical", "diagonal_up_right")


def spatial_augmentation_options(config):
    supplied = (
        config.get("data", {}).get("generation", {}).get("spatial_augmentation", {})
    )
    if (
        not isinstance(supplied, dict)
        or set(supplied) - {"enabled"}
        or type(supplied.get("enabled", False)) is not bool
    ):
        raise ValueError("spatial_augmentation requires a boolean enabled option")
    return dict(enabled=supplied.get("enabled", False))


def coverage_options(config):
    supplied = config.get("data", {}).get("generation", {}).get("task_coverage", {})
    defaults = dict(enabled=False, min_train_anchors=8, min_answer_classes=2)
    if not isinstance(supplied, dict) or set(supplied) - set(defaults):
        raise ValueError("Unknown task_coverage options")
    options = defaults | supplied
    if type(options["enabled"]) is not bool:
        raise ValueError("task_coverage.enabled must be boolean")
    for key in ("min_train_anchors", "min_answer_classes"):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError(f"task_coverage.{key} must be a positive integer")
    return options


def quadrant_permutation(transform):
    """Return old quadrant indexes in new TL/TR/BL/BR order."""
    if type(transform) is not int or not 0 <= transform < 8:
        raise ValueError("Spatial transform must be an integer in [0,8)")
    grid = np.rot90(np.arange(4).reshape(2, 2), transform % 4)
    if transform >= 4:
        grid = np.fliplr(grid)
    return grid.ravel().tolist()


def transform_answer(name, answer, transform):
    order = quadrant_permutation(transform)
    mapping = {QUADRANTS[old]: QUADRANTS[new] for new, old in enumerate(order)}
    if name == "sar_texture_direction":
        angle = (DIRECTIONS.index(answer) * 45 - 90 * (transform % 4)) % 180
        if transform >= 4:
            angle = (180 - angle) % 180
        return DIRECTIONS[int(angle // 45)]
    if name == "sar_low_return_shape":
        result = json.loads(answer)
        result["location"] = mapping[result["location"]]
        return json.dumps(result, separators=(",", ":"))
    return mapping[answer]


def transform_image(image, transform):
    result = image
    if transform % 4:
        result = result.transpose(
            {
                1: Image.Transpose.ROTATE_90,
                2: Image.Transpose.ROTATE_180,
                3: Image.Transpose.ROTATE_270,
            }[transform % 4]
        )
    if transform >= 4:
        result = result.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return result


def undo_spatial_augmentation(task):
    """Restore original views from recorded geometry for independent verification.

    Pixel ordering is derived solely from the transform identifier, never from
    the answer. Callers can recompute the base answer and map it forward with
    transform_answer, then compare it to the supplied augmented answer.
    """
    receipt = task["operations"].get("spatial_augmentation", {})
    if not receipt.get("applied"):
        return task
    transform = receipt["transform"]
    order = quadrant_permutation(transform)
    view_order = (
        [0, *[i + 1 for i in order]]
        if len(task["images"]) == 5
        else list(range(len(task["images"])))
    )
    images = [None] * len(task["images"])
    for index, old_index in enumerate(view_order):
        restored = task["images"][index]
        if transform >= 4:
            restored = restored.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        images[old_index] = transform_image(restored, -transform % 4)
    return dict(
        task,
        images=images,
        operations=deepcopy(receipt["original_operations"]),
        answer=receipt["base_answer"],
    )


def _point(row, col, shape, transform):
    h, w = shape
    for _ in range(transform % 4):
        row, col, h, w = (w - 1 - col, row, w, h)
    if transform >= 4:
        col = w - 1 - col
    return [float(row), float(col)]


def apply_spatial_augmentation(context, task):
    """Apply a seeded D4 draw after building; ineligible tasks return None.

    Five-panel layouts are reordered after transforming each panel so their
    contract remains full, TL, TR, BL, BR. Native measurements and display
    metadata are remapped while original evidence remains in the receipt.
    """
    name = context.get("options", {}).get("name")
    if (
        task is None
        or name not in SPATIAL_AUGMENTATION_TASKS
        or (not spatial_augmentation_options(context.get("config", {}))["enabled"])
    ):
        return task
    original = task["operations"]
    shapes = original.get("display", {}).get("source_shapes")
    shape = shapes[0] if shapes else list(context["raw_sar"].shape[-2:])
    parameters = original.get("parameters", {})
    reason = (
        "odd_native_grid"
        if any((dimension % 2 for dimension in shape))
        and name != "sar_texture_direction"
        else None
    )
    if any(
        (
            parameters.get(key, 1) % 2 == 0
            for key in ("smooth_window", "background_window")
        )
    ):
        reason = "non_equivariant_even_window"
    if reason:
        result = dict(task, operations=deepcopy(original))
        result["operations"]["spatial_augmentation"] = dict(
            version=1,
            applied=False,
            reason=reason,
            base_answer=task["answer"],
            reachable_answers=[task["answer"]],
        )
        return result
    transform = int(context["rng"].integers(8))
    order = quadrant_permutation(transform)
    view_order = (
        [0, *[i + 1 for i in order]]
        if len(task["images"]) == 5
        else list(range(len(task["images"])))
    )
    images = [transform_image(task["images"][i], transform) for i in view_order]
    operations = deepcopy(original)
    answer = transform_answer(name, task["answer"], transform)
    for key in (
        "raw_scores",
        "visible_scores",
        "quadrant_mean_power",
        "rendered_reconstructed_mean_power",
    ):
        if key in operations:
            operations[key] = [operations[key][i] for i in order]
    for key in ("raw_details", "visible_details", "visible_smoothed_details"):
        if key not in operations:
            continue
        details = operations[key]
        details["answer"] = answer
        if "angle_degrees" in details:
            angle = (details["angle_degrees"] - 90 * (transform % 4)) % 180
            details["angle_degrees"] = (180 - angle) % 180 if transform >= 4 else angle
        if "centroid_row_col" in details:
            details["centroid_row_col"] = _point(
                *details["centroid_row_col"], shape, transform
            )
    output_shape = list(reversed(shape)) if transform % 2 else list(shape)
    if shapes:
        operations["display"]["source_shapes"] = [
            list(reversed(shapes[i])) if transform % 2 else list(shapes[i])
            for i in view_order
        ]
    if "image_regions" in operations:
        from .domain_spatial import quadrant_regions

        operations["image_regions"] = (
            [[0, 0, *output_shape], *quadrant_regions(output_shape)]
            if len(images) == 5
            else [[0, 0, *output_shape]] * len(images)
        )
    for key in ("answer", "target"):
        if key in operations:
            operations[key] = answer
    source = context.get("source", {})
    operations["spatial_augmentation"] = dict(
        version=1,
        applied=True,
        transform=transform,
        convention="rotate_counterclockwise_quarter_turns_then_horizontal_reflection",
        quarter_turns=transform % 4,
        reflect_horizontal=transform >= 4,
        original_quadrant_indices_in_output_order=order,
        original_view_indices_in_output_order=view_order,
        base_answer=task["answer"],
        answer=answer,
        reachable_answers=sorted(
            {transform_answer(name, task["answer"], i) for i in range(8)}
        ),
        original_operations=deepcopy(original),
        source_reference=dict(
            chip_id=source.get("row", {}).get("chip_id"),
            raw_sar_path=context.get("raw_sar_path"),
            source_image_path=source.get("source_image_path"),
            source_hashes=source.get("source_hashes", {}),
        ),
        original_image_sha256=[
            hashlib.sha256(image.tobytes()).hexdigest() for image in task["images"]
        ],
        raw_sar_modified=False,
    )
    operations["image_sha256"] = [
        hashlib.sha256(image.tobytes()).hexdigest() for image in images
    ]
    result = dict(
        task,
        images=images,
        answer=answer,
        operations=operations,
        image_sources=[None] * len(images),
    )
    if name != "sar_quadrant_mean":
        from .domain_spatial import spatial_prompt

        result["prompt"] = spatial_prompt(name, operations)
    return result


def coverage_decision(config, split, anchor_count, reachable_answers):
    options = coverage_options(config)
    reasons = []
    if anchor_count < options["min_train_anchors"]:
        reasons.append("insufficient_distinct_anchors")
    if len(reachable_answers) < options["min_answer_classes"]:
        reasons.append("insufficient_answer_classes")
    disabled = split == "train" and options["enabled"] and bool(reasons)
    return dict(
        disabled=disabled,
        reasons=reasons,
        admission_basis="training_only"
        if split == "train"
        else "validation_diagnostic_only",
    )
