"""Deterministic paired-source, scale, raw-property and synthetic-shift tasks."""

from copy import deepcopy
import json
import numpy as np
from PIL import Image, ImageDraw
from adaptation.multimodal_tasks import (
    _image,
    _geometry,
    _visible,
    _result,
    validate_pair,
    pixel_hash,
    TaskEvidenceError,
)

OPTIONS = (
    "direction",
    "crop_fraction",
    "statistic",
    "minimum_gap",
    "step_pixels",
    "modality",
    "scale",
)
BUILDERS = (
    "sarpre_pair_retrieval",
    "sarpre_optical_sar_query",
    "sarpre_relative_shift",
    "sarpre_multiscale_match",
)


def disjoint_receipt(a, b, buffer_m=50.0):
    """Conservative geodesic enclosing circles of declared source footprints."""
    from shapely.geometry import shape
    from pyproj import Geod

    geod = Geod(ellps="WGS84")
    circles = []
    for context in (a, b):
        geometry = context.get("metadata", {}).get("geometry")
        if not geometry:
            return None
        polygon = shape(geometry)
        if polygon.is_empty or not polygon.is_valid or polygon.geom_type != "Polygon":
            return None
        center = polygon.centroid
        vertices = list(polygon.exterior.coords)
        radius = max((abs(geod.inv(center.x, center.y, x, y)[2]) for x, y in vertices))
        if not np.isfinite(radius):
            return None
        circles.append((center.x, center.y, radius))
    distance = abs(geod.inv(*circles[0][:2], *circles[1][:2])[2])
    if (
        not np.isfinite(distance)
        or distance <= circles[0][2] + circles[1][2] + 2 * buffer_m
    ):
        return None
    return dict(
        method="WGS84_geodesic_declared_footprint_enclosing_circles",
        center_distance_m=distance,
        radii_m=[c[2] for c in circles],
        buffer_m=buffer_m,
    )


def pair_retrieval(context):
    p = dict(direction="sar_to_optical", crop_fraction=0.5) | {
        k: v for k, v in context["options"].items() if k != "name"
    }
    query_kind, target_kind = p["direction"].split("_to_")
    pair = validate_pair(context)
    query = _image(context, query_kind)
    negatives = []
    geography = []
    for candidate in context["pool"]:
        if (
            candidate["row"]["chip_id"] == context["row"]["chip_id"]
            or candidate["sha256"] == context["sha256"]
        ):
            continue
        proof = disjoint_receipt(context, candidate)
        if proof is None:
            continue
        validate_pair(candidate)
        target = _image(candidate, target_kind)
        if not _visible([target], 2.0):
            continue
        negatives.append(candidate)
        geography.append(proof)
        if len(negatives) == 2:
            break
    if len(negatives) < 2:
        return None
    rng = context["rng"]
    w = max(24, int(query.width * p["crop_fraction"]))
    h = max(24, int(query.height * p["crop_fraction"]))
    x = int(rng.integers(query.width - w + 1))
    y = int(rng.integers(query.height - h + 1))
    box = [x, y, x + w, y + h]
    candidates = [context, *negatives]
    order = rng.permutation(3)
    images = [_image(candidates[int(i)], target_kind) for i in order]
    if (
        len({pixel_hash(im) for im in images}) != 3
        or not _visible(images, 2.0)
        or (not _visible([query.crop(box)], 2.0))
    ):
        return None
    answer = str(int(np.flatnonzero(order == 0)[0]) + 1)
    task = _result(
        context,
        BUILDERS[0],
        [query.crop(box), *images],
        f"Image 1 is a {query_kind} crop. Images 2-4 are {target_kind} candidates 1-3. Which candidate is its paired source region? Return only 1, 2, or 3.",
        answer,
        dict(
            parameters=p,
            pair_evidence=pair,
            query_box_xyxy=box,
            query_modality=query_kind,
            candidate_modality=target_kind,
            candidate_source_ids=[candidates[int(i)]["row"]["chip_id"] for i in order],
            positive_source_id=context["row"]["chip_id"],
            negative_geography=geography,
        ),
    )
    task.update(
        candidates=negatives,
        image_sources=[context, *[candidates[int(i)] for i in order]],
    )
    return task


def property_scores(values, statistic):
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    if mean <= 0 or not np.isfinite(values).all():
        raise ValueError("Raw property needs finite nonempty return")
    if statistic == "mean_power":
        return mean
    if statistic == "heterogeneity":
        return float(values.var() / mean**2)
    if statistic == "concentration":
        flat = values.ravel()
        count = max(1, int(np.ceil(len(flat) * 0.01)))
        return float(np.partition(flat, len(flat) - count)[-count:].sum() / flat.sum())
    raise ValueError("Unknown raw property")


def optical_sar_query(context):
    p = dict(statistic="mean_power", minimum_gap=0.03) | {
        k: v for k, v in context["options"].items() if k != "name"
    }
    pair = validate_pair(context)
    if context["raw_kind"] != "complex_sar":
        raise TaskEvidenceError(
            "Optical SAR query requires two-dimensional complex SAR"
        )
    raw = np.asarray(context["raw_sar"], dtype=np.complex128)
    if raw.ndim != 2:
        raise TaskEvidenceError("Complex SAR grid is not two dimensional")
    power = np.abs(raw) ** 2
    sar = _image(context, "sar")
    optical = _image(context, "optical")
    _, boxes = _geometry(sar, 2)
    raw_boxes = [
        [
            round(v * raw.shape[1 if i % 2 == 0 else 0] / sar.size[i % 2])
            for i, v in enumerate(box)
        ]
        for box in boxes
    ]
    scores = [
        property_scores(power[b[1] : b[3], b[0] : b[2]], p["statistic"])
        for b in raw_boxes
    ]
    visible = [
        property_scores(
            np.asarray(sar.crop(b).convert("L"), dtype=float) ** 2 + 1e-12,
            p["statistic"],
        )
        for b in boxes
    ]
    order = np.argsort(scores)
    visible_order = np.argsort(visible)
    gap = float(np.min(np.diff(np.sort(scores))) / max(np.max(np.abs(scores)), 1e-12))
    if gap < p["minimum_gap"] or not np.array_equal(order, visible_order):
        return None
    index = int(context["rng"].integers(4))
    answer = str(int(np.flatnonzero(order == index)[0]) + 1)
    marked = optical.copy()
    ImageDraw.Draw(marked).rectangle(boxes[index], outline="red", width=3)
    labels = dict(
        mean_power="mean squared SAR amplitude",
        heterogeneity="SAR intensity heterogeneity (variance divided by squared mean)",
        concentration="fraction of SAR intensity in the brightest one percent of pixels",
    )
    return _result(
        context,
        BUILDERS[1],
        [marked, sar],
        f"Image 1 is optical with a red region; image 2 is its paired SAR view. Rank the marked region among the four quadrants by {labels[p['statistic']]}. Return only 1 (lowest), 2, 3, or 4 (highest).",
        answer,
        dict(
            parameters=p,
            pair_evidence=pair,
            query_box_xyxy=boxes[index],
            native_boxes_xyxy=raw_boxes,
            raw_scores=scores,
            display_scores=visible,
            relative_gap=gap,
            query_index=index,
            raw_units="within_sample_uncalibrated_intensity",
        ),
    )


def relative_shift(context):
    p = dict(direction="sar_to_optical", step_pixels=16) | {
        k: v for k, v in context["options"].items() if k != "name"
    }
    pair = validate_pair(context)
    a, b = p["direction"].split("_to_")
    reference = _image(context, a)
    target = _image(context, b)
    step = p["step_pixels"]
    choices = [(x, y) for x in (-step, 0, step) for y in (-step, 0, step) if x or y]
    dx, dy = choices[int(context["rng"].integers(len(choices)))]
    margin = step + 4
    reference_box = [
        margin,
        margin,
        reference.width - margin,
        reference.height - margin,
    ]
    target_box = [
        reference_box[0] + dx,
        reference_box[1] + dy,
        reference_box[2] + dx,
        reference_box[3] + dy,
    ]
    images = [reference.crop(reference_box), target.crop(target_box)]
    if not all((_visible([im], 2.0) for im in images)):
        return None
    answer = json.dumps([dx, dy])
    return _result(
        context,
        BUILDERS[2],
        images,
        f"Image 1 is {a}; image 2 is a {b} region with a known synthetic crop offset. Which translation of image 2 content undoes this offset on the paired display grid? x right-positive, y down-positive. Each component is {-step}, 0, or {step}, and they are not both zero. Return only JSON [x,y].",
        answer,
        dict(
            parameters=p,
            pair_evidence=pair,
            reference_modality=a,
            target_modality=b,
            reference_box_xyxy=reference_box,
            target_box_xyxy=target_box,
            imposed_shift_xy=[dx, dy],
            imposed_crop_origin_offset_xy=[dx, dy],
            content_displacement_xy=[-dx, -dy],
            correction_xy=[dx, dy],
            base_registration_error_pixels=None
            if pair.get("geometry_assumed")
            else pair["measured_error_pixels"],
        ),
    )


def multiscale_match(context):
    p = dict(modality="sar", scale=0.5) | {
        k: v for k, v in context["options"].items() if k != "name"
    }
    image = _image(context, p["modality"])
    _, boxes = _geometry(image, 2)
    rng = context["rng"]
    chosen = rng.choice(4, 3, replace=False)
    positive = int(rng.integers(3))
    candidates = [image.crop(boxes[int(i)]) for i in chosen]
    if not _visible(candidates, 2.0):
        return None
    query = candidates[positive].resize(
        (
            max(24, round(candidates[positive].width * p["scale"])),
            max(24, round(candidates[positive].height * p["scale"])),
        ),
        Image.Resampling.BILINEAR,
    )
    counterfactuals = [
        im.resize(query.size, Image.Resampling.BILINEAR) for im in candidates
    ]
    if (
        not _visible([query], 2.0)
        or len({pixel_hash(im) for im in candidates}) != 3
        or len({pixel_hash(im) for im in counterfactuals}) != 3
    ):
        return None
    return _result(
        context,
        BUILDERS[3],
        [query, *candidates],
        "Image 1 is a resized region. Images 2-4 are candidate regions 1-3. Which candidate has the same spatial content despite the scale change? Return only 1, 2, or 3.",
        str(positive + 1),
        dict(
            parameters=p,
            query_modality=p["modality"],
            candidate_boxes_xyxy=[boxes[int(i)] for i in chosen],
            positive_candidate=positive + 1,
            interpolation="PIL_BILINEAR",
        ),
    )


FUNCTIONS = dict(
    zip(BUILDERS, (pair_retrieval, optical_sar_query, relative_shift, multiscale_match))
)
if True:
    from adaptation.tasks import register_task, TASK_REGISTRY
    from adaptation.schema import ALLOWED_OPTIONS

    for name, function in FUNCTIONS.items():
        if name not in TASK_REGISTRY:
            register_task(
                name,
                function,
                allowed_options=ALLOWED_OPTIONS[name],
                required_capabilities=("model_image",),
                required_metadata=("valid_area",),
                min_pool_size=3 if name == BUILDERS[0] else 1,
            )
