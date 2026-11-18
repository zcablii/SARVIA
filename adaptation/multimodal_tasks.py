"""SAR and optical spatial tasks with hash-bound paired geometry."""

from __future__ import annotations
from copy import deepcopy
from functools import lru_cache
import hashlib
import itertools
import json
import re
import numpy as np
from PIL import Image

NAMES = (
    "sarpre_patch_order",
    "sarpre_crop_match",
    "sarpre_grounding",
    "sarpre_missing_region",
    "sarpre_reference_flip",
)
OPTIONS = (
    "grid",
    "mode",
    "modality",
    "reference_modality",
    "direction",
    "output",
    "crop_fraction",
    "minimum_seam_gap",
    "minimum_texture_std",
    "max_registration_error_pixels",
)


class TaskEvidenceError(ValueError):
    """Expected sample ineligibility caused by absent or inadequate evidence."""


def pixel_hash(image):
    return hashlib.sha256(
        np.asarray(image.convert("RGB"), dtype=np.uint8).tobytes()
    ).hexdigest()


def _hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _full_valid(context, modality):
    from adaptation.validity import is_assumed_valid

    key = "valid_area" if modality == "sar" else "optical_valid_area"
    receipt = context.get("metadata", {}).get(key)
    if not isinstance(receipt, dict):
        raise TaskEvidenceError(
            f"{modality}: missing dataset-specific validity evidence"
        )
    total = receipt.get("total_pixels")
    assumed = is_assumed_valid(receipt, context.get("dataset_id"), modality)
    if (
        not receipt.get("method")
        or type(total) is not int
        or total <= 0
        or (receipt.get("valid_pixels") != total)
        or (receipt.get("valid_fraction") != 1)
        or (not (assumed or _hash(receipt.get("mask_sha256"))))
    ):
        raise TaskEvidenceError(
            f"{modality}: 100% valid pixels and mask evidence required"
        )
    if receipt.get("acquisition_footprint_verified") is False and (not assumed):
        raise TaskEvidenceError(
            f"{modality}: acquisition validity is explicitly unknown"
        )
    return receipt


def _image(context, modality):
    key = "model_image" if modality == "sar" else "optical_image"
    image = context.get(key)
    if image is None and modality == "optical":
        raise TaskEvidenceError("optical: no admitted optical display is available")
    if not isinstance(image, Image.Image) or min(image.size) < 24:
        raise ValueError(
            f"{modality}: a PIL display of at least 24 pixels per axis is required"
        )
    _full_valid(context, modality)
    return image.convert("RGB")


def validate_pair(context, maximum_error=2.0):
    """Fail closed on missing or stale evidence; never compute fake registration."""
    sar, optical = (_image(context, "sar"), _image(context, "optical"))
    metadata = context.get("metadata", {})
    geometry, registration = (
        metadata.get("pair_geometry"),
        metadata.get("registration"),
    )
    if not isinstance(geometry, dict) or not isinstance(registration, dict):
        raise TaskEvidenceError("Pair geometry and registration receipts are required")
    if geometry.get("status") == "assumed" or registration.get("status") == "assumed":
        from adaptation.validity import PAIR_POLICY
        from adaptation.io import digest

        binding = metadata.get("official_pair_assumption", {})
        if (
            context.get("dataset_id") != "sarlo"
            or geometry.get("policy") != PAIR_POLICY
            or registration.get("policy") != PAIR_POLICY
            or (binding.get("policy") != PAIR_POLICY)
            or (
                binding.get("source_revision")
                != "5ae1729db47e54aeb9d48acfedb8ecb3c0ea7379"
            )
            or (binding.get("sample_id") != context.get("row", {}).get("chip_id"))
            or (not _hash(binding.get("sar_png_sha256")))
            or (not _hash(binding.get("source_archive_sha256")))
            or (sar.size != optical.size)
            or (geometry.get("image_size") != list(sar.size))
            or (registration.get("image_size") != list(sar.size))
            or (geometry.get("evidence_sha256") != digest(binding))
            or (registration.get("evidence_sha256") != digest(binding))
            or (registration.get("max_error_pixels") is not None)
            or (registration.get("sar_pixel_sha256") != pixel_hash(sar))
            or (registration.get("optical_pixel_sha256") != pixel_hash(optical))
            or context.get("review_shared_view", False)
        ):
            raise TaskEvidenceError(
                "Official pair assumption is absent, stale or belongs to different pixels"
            )
        return dict(
            pair_geometry=deepcopy(geometry),
            registration=deepcopy(registration),
            sar_valid_area=deepcopy(metadata["valid_area"]),
            optical_valid_area=deepcopy(metadata["optical_valid_area"]),
            real_optical_pair=True,
            geometry_assumed=True,
            guard_pixels=2.0,
            measured_error_pixels=None,
        )
    if (
        geometry.get("status") != "verified"
        or geometry.get("model") != "aligned_common_grid"
        or geometry.get("image_size") != list(sar.size)
        or (sar.size != optical.size)
        or (not _hash(geometry.get("evidence_sha256")))
    ):
        raise TaskEvidenceError(
            "Pair must have verified geometry on the current common display grid"
        )
    error = registration.get("max_error_pixels")
    if (
        registration.get("status") != "verified"
        or not registration.get("method")
        or type(error) not in (int, float)
        or (not np.isfinite(error))
        or (not 0 <= error <= maximum_error)
        or (registration.get("image_size") != list(sar.size))
        or (not _hash(registration.get("evidence_sha256")))
        or (registration.get("sar_pixel_sha256") != pixel_hash(sar))
        or (registration.get("optical_pixel_sha256") != pixel_hash(optical))
    ):
        raise TaskEvidenceError(
            "Pair registration is missing, inaccurate, or belongs to different pixels"
        )
    diagnostic = bool(context.get("review_shared_view", False))
    if geometry.get("pair_kind", "sar_optical") != (
        "shared_sar_display" if diagnostic else "sar_optical"
    ):
        raise TaskEvidenceError(
            "Shared SAR displays cannot be passed off as an optical pair"
        )
    return {
        "pair_geometry": deepcopy(geometry),
        "registration": deepcopy(registration),
        "sar_valid_area": deepcopy(metadata["valid_area"]),
        "optical_valid_area": deepcopy(metadata["optical_valid_area"]),
        "real_optical_pair": not diagnostic,
        "guard_pixels": float(error),
        "geometry_assumed": False,
        "measured_error_pixels": float(error),
    }


def _parameters(context):
    options = dict(context.get("options", {}))
    unknown = set(options) - {"name", *OPTIONS}
    if unknown:
        raise ValueError(f"Unknown SARPre task options: {sorted(unknown)}")
    result = dict(
        grid=2,
        mode="reference",
        modality="sar",
        reference_modality="sar",
        direction="sar_to_optical",
        output="coarse",
        crop_fraction=0.5,
        minimum_seam_gap=0.01,
        minimum_texture_std=2.0,
        max_registration_error_pixels=2.0,
    )
    result.update({k: v for k, v in options.items() if k != "name"})
    if type(result["grid"]) is not int or result["grid"] not in (2, 3):
        raise ValueError("grid must be 2 or 3")
    for key, choices in {
        "mode": ("reference", "anchor", "no_reference"),
        "modality": ("sar", "optical", "mixed"),
        "reference_modality": ("sar", "optical"),
        "direction": ("sar_to_optical", "optical_to_sar", "sar_to_sar"),
        "output": ("coarse", "box"),
    }.items():
        if result[key] not in choices:
            raise ValueError(f"Invalid {key}: {result[key]}")
    for key in (
        "crop_fraction",
        "minimum_seam_gap",
        "minimum_texture_std",
        "max_registration_error_pixels",
    ):
        if type(result[key]) not in (int, float) or not np.isfinite(result[key]):
            raise ValueError(f"{key} must be finite numeric data")
    if not 0.25 <= result["crop_fraction"] <= 0.75:
        raise ValueError("crop_fraction must be in [.25,.75]")
    if (
        not 0 < result["minimum_seam_gap"] < 1
        or not 0 <= result["minimum_texture_std"] <= 64
    ):
        raise ValueError("Invalid visibility/uniqueness thresholds")
    if not 0 <= result["max_registration_error_pixels"] <= 2:
        raise ValueError("Registration tolerance must be in [0,2] display pixels")
    return result


def _geometry(image, grid):
    w, h = image.size
    width, height = (w // grid * grid, h // grid * grid)
    x, y = ((w - width) // 2, (h - height) // 2)
    box = [x, y, x + width, y + height]
    tw, th = (width // grid, height // grid)
    boxes = [
        [x + c * tw, y + r * th, x + (c + 1) * tw, y + (r + 1) * th]
        for r in range(grid)
        for c in range(grid)
    ]
    return (box, boxes)


def _visible(images, minimum):
    return len({pixel_hash(image) for image in images}) == len(images) and all(
        (
            float(np.asarray(im.convert("L"), dtype=float).std()) >= minimum
            for im in images
        )
    )


def _montage(pieces, grid):
    arrays = [np.asarray(image) for image in pieces]
    return Image.fromarray(
        np.concatenate(
            [
                np.concatenate(arrays[r * grid : (r + 1) * grid], axis=1)
                for r in range(grid)
            ],
            axis=0,
        )
    )


def seam_costs(pieces):
    """Deterministic boundary continuity in normalized grayscale, no learned features."""
    features = []
    for image in pieces:
        x = np.asarray(image.convert("L"), dtype=float)
        features.append((x - x.mean()) / max(x.std(), 1.0))
    n = len(features)
    horizontal = np.empty((n, n))
    vertical = np.empty((n, n))
    for i, a in enumerate(features):
        for j, b in enumerate(features):
            horizontal[i, j] = np.mean((a[:, -1] - b[:, 0]) ** 2)
            vertical[i, j] = np.mean((a[-1] - b[0]) ** 2)
    return (horizontal, vertical)


@lru_cache(maxsize=8)
def _permutations(n, anchor):
    permutations = _all_permutations(n)
    if anchor is not None:
        permutations = permutations[permutations[:, anchor] == anchor]
    permutations.flags.writeable = False
    return permutations


@lru_cache(maxsize=2)
def _all_permutations(n):
    permutations = np.asarray(list(itertools.permutations(range(n))), dtype=np.int8)
    permutations.flags.writeable = False
    return permutations


def seam_uniqueness(pieces, grid, anchor=None):
    """Enumerate every oriented arrangement (at most 9!) and reject ambiguity.

    Returns the best and runner-up. This eligibility rule is deliberately
    stronger than merely retaining the original permutation as a target.
    """
    horizontal, vertical = seam_costs(pieces)
    permutations = _permutations(grid * grid, anchor)
    scores = np.zeros(len(permutations), dtype=float)
    for r in range(grid):
        for c in range(grid):
            position = r * grid + c
            if c + 1 < grid:
                scores += horizontal[
                    permutations[:, position], permutations[:, position + 1]
                ]
            if r + 1 < grid:
                scores += vertical[
                    permutations[:, position], permutations[:, position + grid]
                ]
    first_index = int(np.argmin(scores))
    first_score = float(scores[first_index])
    scores[first_index] = np.inf
    second_index = int(np.argmin(scores))
    scores[first_index] = first_score
    indexes = np.asarray([first_index, second_index])
    first, second = (float(scores[i]) for i in indexes)
    return dict(
        best_order=permutations[indexes[0]].astype(int).tolist(),
        best_score=first,
        runner_up_score=second,
        relative_gap=(second - first) / max(abs(second), 1e-12),
        arrangements_checked=len(permutations),
        criterion="normalized_grayscale_boundary_mse",
    )


def _has_improving_swap(pieces, grid, anchor=None):
    """A cheaper exact rejection: one better swap proves the original is not best.

    Passing this check still requires the original exhaustive uniqueness test.
    The tolerance prevents near-ties from being decided by summation roundoff.
    """
    horizontal, vertical = seam_costs(pieces)
    n = grid * grid
    edges = [
        (r * grid + c, r * grid + c + 1, horizontal)
        for r in range(grid)
        for c in range(grid - 1)
    ]
    edges += [
        (r * grid + c, (r + 1) * grid + c, vertical)
        for r in range(grid - 1)
        for c in range(grid)
    ]
    original = sum((matrix[a, b] for a, b, matrix in edges))
    tolerance = max(1e-12, abs(original) * 1e-10)
    for a in range(n):
        for b in range(a + 1, n):
            if anchor in (a, b):
                continue
            order = list(range(n))
            order[a], order[b] = (order[b], order[a])
            score = sum((matrix[order[x], order[y]] for x, y, matrix in edges))
            if score < original - tolerance:
                return True
    return False


def _result(context, name, images, prompt, answer, operations):
    operations = dict(
        version=1,
        task=name,
        indexing="one_based_row_major",
        coordinate_convention="zero_based_half_open_xyxy",
        **operations,
    )
    operations["input_pixel_sha256"] = [pixel_hash(image) for image in images]
    operations["source_pixel_sha256"] = pixel_hash(context["model_image"])
    operations["sar_valid_area"] = deepcopy(
        context.get("metadata", {}).get("valid_area")
    )
    operations["shared_view_diagnostic"] = bool(
        context.get("review_shared_view", False)
    )
    return dict(
        images=images,
        prompt=prompt,
        answer=answer,
        operations=operations,
        image_sources=[context.get("source") for _ in images],
        candidates=[],
    )


def patch_order(context):
    p = _parameters(context)
    rng = context["rng"]
    grid = p["grid"]
    n = grid * grid
    kind, mode, reference_kind = (p["modality"], p["mode"], p["reference_modality"])
    needed = {kind} if kind != "mixed" else {"sar", "optical"}
    if mode == "reference":
        needed.add(reference_kind)
    pair = (
        validate_pair(context, p["max_registration_error_pixels"])
        if len(needed) > 1
        else None
    )
    views = {modality: _image(context, modality) for modality in needed}
    first = next(iter(views.values()))
    box, boxes = _geometry(first, grid)
    if any((image.size != first.size for image in views.values())):
        raise ValueError("All patch views must share a display grid")
    if kind == "mixed":
        count = int(rng.integers(2, n - 1))
        optical_indexes = set(rng.choice(n, count, replace=False).tolist())
        modalities = ["optical" if i in optical_indexes else "sar" for i in range(n)]
    else:
        modalities = [kind] * n
    pieces = [views[m].crop(b) for m, b in zip(modalities, boxes)]
    if not _visible(pieces, p["minimum_texture_std"]):
        return None
    anchor = int(rng.integers(n)) if mode == "anchor" else None
    eligibility = None
    if mode != "reference":
        if grid == 3 and _has_improving_swap(pieces, grid, anchor):
            return None
        eligibility = seam_uniqueness(pieces, grid, anchor)
        if (
            eligibility["best_order"] != list(range(n))
            or eligibility["relative_gap"] < p["minimum_seam_gap"]
        ):
            return None
    order = np.arange(n)
    change = np.asarray([i for i in range(n) if i != anchor])
    order[change] = rng.permutation(change)
    if np.array_equal(order, np.arange(n)):
        order[change] = np.roll(change, 1)
    shuffled = _montage([pieces[int(i)] for i in order], grid)
    answer = (np.argsort(order) + 1).tolist()
    images = (
        [views[reference_kind].crop(box), shuffled]
        if mode == "reference"
        else [shuffled]
    )
    prefix = (
        "Image 1 is the full reference; image 2 is the shuffled grid. "
        if mode == "reference"
        else "The image contains shuffled, unrotated patches. "
    )
    if anchor is not None:
        prefix += f"Patch at position {anchor + 1} is already in its original position and must stay there. "
    prompt = (
        prefix
        + f"Recover the {grid}x{grid} spatial layout. Number positions 1-{n} left-to-right, top-to-bottom. Return only a JSON list of shuffled positions in original spatial order. "
    )
    if mode != "reference":
        prompt += "Use continuity of boundaries between neighboring patches; do not rotate or flip patches."
    return _result(
        context,
        NAMES[0],
        images,
        prompt,
        json.dumps(answer),
        dict(
            parameters=p,
            center_crop_box_xyxy=box,
            source_boxes_xyxy=boxes,
            source_modalities=modalities,
            shuffled_original_patches=(order + 1).tolist(),
            anchor_position=None if anchor is None else anchor + 1,
            eligibility=eligibility,
            pair_evidence=pair,
        ),
    )


def _direction(context, p, *, allow_same=False):
    if p["direction"] == "sar_to_sar":
        if not allow_same:
            raise ValueError("sar_to_sar is supported only by the reference-flip task")
        image = _image(context, "sar")
        return ("sar", "sar", image, image, None)
    pair = validate_pair(context, p["max_registration_error_pixels"])
    query_kind, target_kind = p["direction"].split("_to_")
    return (
        query_kind,
        target_kind,
        _image(context, query_kind),
        _image(context, target_kind),
        pair,
    )


def _safe_boxes(image, grid, error):
    _, boxes = _geometry(image, grid)
    guard = int(np.ceil(error)) + 2
    return [
        [a + guard, b + guard, c - guard, d - guard]
        for a, b, c, d in boxes
        if c - a > 2 * guard + 8 and d - b > 2 * guard + 8
    ]


def crop_match(context):
    p = _parameters(context)
    rng = context["rng"]
    qkind, tkind, query, target, pair = _direction(context, p)
    boxes = _safe_boxes(query, 2, pair["guard_pixels"])
    if len(boxes) < 3:
        return None
    selected = rng.choice(len(boxes), 3, replace=False).tolist()
    candidate_boxes = [boxes[i] for i in selected]
    positive = int(rng.integers(3))
    x0, y0, x1, y1 = candidate_boxes[positive]
    w, h = (
        max(8, int((x1 - x0) * p["crop_fraction"])),
        max(8, int((y1 - y0) * p["crop_fraction"])),
    )
    x = int(rng.integers(x0, x1 - w + 1))
    y = int(rng.integers(y0, y1 - h + 1))
    crop_box = [x, y, x + w, y + h]
    candidates = [target.crop(box) for box in candidate_boxes]
    if not _visible(candidates, p["minimum_texture_std"]) or not _visible(
        [query.crop(crop_box)], p["minimum_texture_std"]
    ):
        return None
    prompt = f"Image 1 is a {qkind} crop. Images 2-4 are {tkind} candidate regions 1-3. Which candidate covers the crop's geographic region, without rotation? Match spatial structure across the two image types. Return only 1, 2, or 3."
    return _result(
        context,
        NAMES[1],
        [query.crop(crop_box), *candidates],
        prompt,
        str(positive + 1),
        dict(
            parameters=p,
            query_box_xyxy=crop_box,
            candidate_boxes_xyxy=candidate_boxes,
            candidate_modality=tkind,
            query_modality=qkind,
            candidate_source="disjoint_regions_of_one_pair",
            pair_evidence=pair,
        ),
    )


def grounding(context):
    p = _parameters(context)
    rng = context["rng"]
    qkind, tkind, query, target, pair = _direction(context, p)
    boxes = _safe_boxes(query, p["grid"], pair["guard_pixels"])
    if len(boxes) != p["grid"] ** 2:
        return None
    index = int(rng.integers(len(boxes)))
    box = boxes[index]
    if not _visible([query.crop(b) for b in boxes], p["minimum_texture_std"]):
        return None
    if p["output"] == "coarse":
        answer = str(index + 1)
        instruction = f"Divide image 1 into a {p['grid']}x{p['grid']} equal grid, numbered left-to-right, top-to-bottom. Which cell contains image 2's region? Return only a number 1-{len(boxes)}."
    else:
        answer = json.dumps(
            [
                dict(
                    bbox_2d=[
                        round(v * 1000 / query.size[i % 2]) for i, v in enumerate(box)
                    ],
                    label="query",
                )
            ]
        )
        instruction = 'Locate the geographic region of image 2 in image 1. Return only JSON [{"bbox_2d":[left,top,right,bottom],"label":"query"}], using coordinates normalized to 0-1000. The box denotes the corresponding region on the paired grid; appearance differences may remain.'
    return _result(
        context,
        NAMES[2],
        [target, query.crop(box)],
        f"Image 1 is {tkind}; image 2 is a corresponding {qkind} crop. " + instruction,
        answer,
        dict(
            parameters=p,
            query_box_xyxy=box,
            grid_position=index + 1,
            reference_modality=tkind,
            query_modality=qkind,
            pair_evidence=pair,
            coordinate_tolerance_1000=None
            if pair.get("geometry_assumed")
            else [
                int(np.ceil(pair["registration"]["max_error_pixels"] * 1000 / s))
                for s in query.size
            ],
        ),
    )


def missing_region(context):
    p = _parameters(context)
    rng = context["rng"]
    qkind, tkind, query, target, pair = _direction(context, p)
    boxes = _safe_boxes(query, 2, pair["guard_pixels"])
    if len(boxes) != 4:
        return None
    index = int(rng.integers(4))
    box = boxes[index]
    candidates = [target.crop(b) for b in boxes]
    if not _visible(candidates, p["minimum_texture_std"]):
        return None
    order = rng.permutation(4)
    answer = int(np.flatnonzero(order == index)[0]) + 1
    masked = np.asarray(query).copy()
    x0, y0, x1, y1 = box
    masked[y0:y1, x0:x1] = 0
    prompt = f"Image 1 is a {qkind} view with a black missing region; image 2 is its full {tkind} spatial reference. Images 3-6 are candidate regions 1-4 from that reference. Which candidate corresponds to the black region? Choose the corresponding region; it is not a literal pixel replacement. Return only 1, 2, 3, or 4."
    return _result(
        context,
        NAMES[3],
        [Image.fromarray(masked), target, *[candidates[int(i)] for i in order]],
        prompt,
        str(answer),
        dict(
            parameters=p,
            missing_box_xyxy=box,
            mask_color=[0, 0, 0],
            candidate_boxes_xyxy=[boxes[int(i)] for i in order],
            candidate_modality=tkind,
            reference_modality=tkind,
            masked_modality=qkind,
            pair_evidence=pair,
        ),
    )


def reference_flip(context):
    p = _parameters(context)
    rng = context["rng"]
    qkind, tkind, query, reference, pair = _direction(context, p, allow_same=True)
    box, boxes = _geometry(query, p["grid"])
    index = int(rng.integers(len(boxes)))
    axis = int(rng.integers(2))
    patch = query.crop(boxes[index])
    pixels = np.asarray(patch)
    flipped = np.flip(pixels, axis=axis)
    if (
        not _visible([patch], p["minimum_texture_std"])
        or np.array_equal(pixels, flipped)
        or np.array_equal(np.flip(pixels, 0), np.flip(pixels, 1))
    ):
        return None
    modified = np.asarray(query).copy()
    x0, y0, x1, y1 = boxes[index]
    modified[y0:y1, x0:x1] = flipped
    direction = "vertical" if axis == 0 else "horizontal"
    prompt = f"""Image 1 is the full {tkind} reference; image 2 is the corresponding {qkind} view. Exactly one patch in image 2's {p["grid"]}x{p["grid"]} grid is flipped. Number patches left-to-right, top-to-bottom. Vertical swaps top/bottom; horizontal swaps left/right. Return only JSON [patch_index, "vertical" or "horizontal"]."""
    return _result(
        context,
        NAMES[4],
        [reference.crop(box), Image.fromarray(modified).crop(box)],
        prompt,
        json.dumps([index + 1, direction]),
        dict(
            parameters=p,
            flipped_box_xyxy=boxes[index],
            center_crop_box_xyxy=box,
            flip_axis=axis,
            query_modality=qkind,
            reference_modality=tkind,
            pair_evidence=pair,
        ),
    )


BUILDERS = dict(
    zip(NAMES, (patch_order, crop_match, grounding, missing_region, reference_flip))
)


def default_task_specs():
    """Complete explicit variants for recipe validation and per-variant sampling.

    ``builder`` is the registered task type; ``name`` identifies its stable
    curriculum stratum. Unavailable modalities must be skipped by capability
    admission, never substituted with synthetic optical imagery.
    """
    specs = []

    def add(builder, suffix, options, family, difficulty, baseline, metric="accuracy"):
        specs.append(
            dict(
                name=builder + "_" + suffix,
                builder=builder,
                family=family,
                difficulty=difficulty,
                baseline=baseline,
                score_metric=metric,
                weight=1.0,
                options=options,
            )
        )

    for grid in (2, 3):
        for mode in ("reference", "anchor", "no_reference"):
            for modality in ("sar", "optical", "mixed"):
                references = (
                    ("sar", "optical")
                    if mode == "reference"
                    else ("optical" if modality == "optical" else "sar",)
                )
                for reference in references:
                    suffix = f"{grid}x{grid}_{mode}_{modality}"
                    if mode == "reference":
                        suffix += "_ref_" + reference
                    difficulty = (
                        grid
                        - 2
                        + {"reference": 0, "anchor": 1, "no_reference": 2}[mode]
                    )
                    if modality == "mixed" or (
                        mode == "reference" and reference != modality
                    ):
                        difficulty += 1
                    add(
                        NAMES[0],
                        suffix,
                        dict(
                            grid=grid,
                            mode=mode,
                            modality=modality,
                            reference_modality=reference,
                        ),
                        "spatial_order",
                        difficulty,
                        (2 if mode == "anchor" else 1) / (grid * grid),
                        "position_accuracy",
                    )
    for direction in ("sar_to_optical", "optical_to_sar"):
        add(
            NAMES[1], direction, dict(direction=direction), "crossmodal_match", 1, 1 / 3
        )
        add(
            NAMES[3],
            direction,
            dict(direction=direction),
            "crossmodal_missing",
            0,
            1 / 4,
        )
        for grid in (2, 3):
            add(
                NAMES[4],
                f"{direction}_{grid}x{grid}",
                dict(direction=direction, grid=grid),
                "crossmodal_flip",
                grid - 1,
                1 / (2 * grid * grid),
            )
            for output in ("coarse", "box"):
                add(
                    NAMES[2],
                    f"{direction}_{grid}x{grid}_{output}",
                    dict(direction=direction, grid=grid, output=output),
                    "crossmodal_grounding",
                    grid - 1 + (output == "box"),
                    1 / (grid * grid) if output == "coarse" else 0,
                    "accuracy" if output == "coarse" else "bbox_iou",
                )
    for grid in (2, 3):
        add(
            NAMES[4],
            f"sar_to_sar_{grid}x{grid}",
            dict(direction="sar_to_sar", grid=grid),
            "spatial_flip",
            grid - 2,
            1 / (2 * grid * grid),
        )
    return specs


def build_task(name, context, *, review_only=False):
    if name not in BUILDERS:
        raise ValueError(f"Unknown SARPre task: {name}")
    if context.get("review_shared_view") and (not review_only):
        raise ValueError(
            "Shared-view diagnostics cannot enter the registered training task path"
        )
    return BUILDERS[name](context)


def _register():
    from adaptation.tasks import TASK_REGISTRY, register_task

    for name in NAMES:
        if name in TASK_REGISTRY:
            continue

        def builder(context, task_name=name):
            return build_task(task_name, context)

        register_task(
            name,
            builder,
            allowed_options=OPTIONS,
            required_capabilities=("model_image",),
            required_metadata=("valid_area",),
        )


_register()
