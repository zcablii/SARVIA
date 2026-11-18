"""Deterministic polygon cutouts with pixel-derived Qwen3.5 grounding targets.

All source coordinates are integer pixel indices. Bounding boxes enclose the
rasterized polygon and use half-open right/bottom edges; normalized coordinates
round half up after division by the original image width/height. The reference
image is never annotated, masked, cropped or resized by this task.
"""

from __future__ import annotations
import hashlib
import json
import math
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion
from scipy.signal import correlate
from scipy.spatial import ConvexHull, QhullError

GROUNDING_PROMPT = 'Image 1 is the original. Image 2 is a polygon-shaped cutout from image 1, with black padding outside the polygon and no rotation. Locate the cutout in image 1. Return its tight axis-aligned bounding box with integer coordinates normalized to 0–1000 relative to image 1: [{"bbox_2d": [x1, y1, x2, y2], "label": "query"}]. Output only this JSON list.'
GROUNDING_DEFAULTS = dict(
    min_crop_fraction=0.2,
    max_crop_fraction=0.45,
    min_vertices=3,
    max_vertices=8,
    min_texture_std=8.0,
    min_visible_texture_std=8.0,
    min_match_rmse=0.03,
    min_mask_fraction=0.3,
    max_attempts=32,
)


def validate_grounding_options(options):
    """Validate task-only overrides before any image is read or sampled."""
    unknown = set(options) - set(GROUNDING_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown polygon grounding options: {sorted(unknown)}")
    values = dict(GROUNDING_DEFAULTS, **options)
    for name, low, high in (
        ("min_vertices", 3, 16),
        ("max_vertices", 3, 16),
        ("max_attempts", 1, 128),
    ):
        value = values[name]
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or (not low <= value <= high)
        ):
            raise ValueError(f"{name} must be an integer in [{low},{high}].")
    for name in set(values) - {"min_vertices", "max_vertices", "max_attempts"}:
        value = values[name]
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or (not np.isfinite(value))
        ):
            raise ValueError(f"{name} must be a finite number.")
    if not 0 < values["min_crop_fraction"] <= values["max_crop_fraction"] < 1:
        raise ValueError(
            "Crop fractions must satisfy 0 < min_crop_fraction <= max_crop_fraction < 1."
        )
    if values["min_vertices"] > values["max_vertices"]:
        raise ValueError("min_vertices must not exceed max_vertices.")
    if any(
        (
            not 0 <= values[name] <= 255
            for name in ("min_texture_std", "min_visible_texture_std")
        )
    ):
        raise ValueError("Texture thresholds must be in [0,255].")
    if not 0 < values["min_match_rmse"] <= 1 or not 0 < values["min_mask_fraction"] < 1:
        raise ValueError(
            "min_match_rmse must be in (0,1]; min_mask_fraction must be in (0,1)."
        )
    return values


def _match_receipt(pixels, mask, origin):
    """Exhaustive RGB masked RMSE, considering every other integer origin."""
    x, y = origin
    height, width = mask.shape
    values = pixels.astype(np.float64) / 255.0
    patch = values[y : y + height, x : x + width]
    weight = mask.astype(np.float64)
    error = correlate(np.square(values).sum(axis=2), weight, mode="valid", method="fft")
    for channel in range(3):
        error -= 2 * correlate(
            values[:, :, channel],
            patch[:, :, channel] * weight,
            mode="valid",
            method="fft",
        )
    error += np.square(patch[mask]).sum()
    error /= int(mask.sum()) * 3
    error[abs(error) < 1e-12] = 0.0
    error[y, x] = np.inf
    nearest = np.unravel_index(np.argmin(error), error.shape)
    minimum = float(math.sqrt(max(0.0, error[nearest])))
    return dict(
        closest_alternative_rmse=minimum,
        closest_alternative_origin_xy=[int(nearest[1]), int(nearest[0])],
        alternative_origins_checked=int(error.size - 1),
        method="exhaustive_masked_rgb_rmse_fft_float64",
        squared_error_zero_tolerance=1e-12,
        domain="submitted_rgb_pixels_before_model_processor",
    )


def _visibility(reference, query, mask, box, minimum, matching, threshold):
    from qwen_vl_utils.vision_process import fetch_image

    resize_options = dict(min_pixels=4096, max_pixels=200704)
    visible_source = fetch_image(
        {"image": reference, **resize_options}, image_patch_size=16
    )
    visible_query = fetch_image({"image": query, **resize_options}, image_patch_size=16)
    query_mask = Image.fromarray(mask.astype(np.uint8) * 255).resize(
        visible_query.size, Image.Resampling.NEAREST
    )
    interior = binary_erosion(np.asarray(query_mask) != 0)
    if int(interior.sum()) < 4:
        return None
    query_std = float(
        np.asarray(visible_query.convert("L"), dtype=np.float64)[interior].std()
    )
    if query_std < minimum:
        return None
    full_mask = Image.new("L", reference.size)
    full_mask.paste(Image.fromarray(mask.astype(np.uint8) * 255), tuple(box[:2]))
    processed_mask = full_mask.resize(visible_source.size, Image.Resampling.NEAREST)
    processed_box = processed_mask.getbbox()
    if processed_box is None:
        return None
    local_mask = np.asarray(processed_mask.crop(processed_box)) != 0
    source_interior = binary_erosion(local_mask)
    if int(source_interior.sum()) < 4:
        return None
    source_crop = visible_source.crop(processed_box)
    source_std = float(
        np.asarray(source_crop.convert("L"), dtype=np.float64)[source_interior].std()
    )
    if source_std < minimum:
        return None
    if visible_source.size == reference.size:
        visible_match = dict(matching)
    else:
        visible_match = _match_receipt(
            np.asarray(visible_source), local_mask, processed_box[:2]
        )
    if visible_match["closest_alternative_rmse"] < threshold:
        return None
    visible_match["domain"] = "qwen35_resized_reference_rgb_same_polygon_mask"
    return dict(
        utility="qwen_vl_utils.vision_process.fetch_image",
        image_patch_size=16,
        min_pixels=4096,
        max_pixels=200704,
        source_size=list(visible_source.size),
        query_size=list(visible_query.size),
        resample="PIL_default_bicubic",
        mask_resample="nearest",
        texture_region="one_pixel_eroded_polygon_interior",
        query_texture_std=query_std,
        source_texture_std=source_std,
        source_crop_box_xyxy=list(processed_box),
        matching=visible_match,
        scope="CPU resized RGB visibility; no latent-feature or semantic uniqueness claim",
    )


def polygon_crop_grounding(
    image: Image.Image, rng: np.random.Generator, **options
) -> dict | None:
    """Return an untouched reference and opaque polygon cutout, or reject the draw.

    Sizes and origins are sampled uniformly on their discrete feasible ranges.
    Convex vertices come from angularly jittered points on an ellipse followed by
    integer rasterization. All alternatives at the same scale are checked;
    neither labels nor an external model supply geometry or acceptance evidence.
    """
    opts = validate_grounding_options(options)
    if not isinstance(image, Image.Image) or min(image.size) < 8:
        raise ValueError(
            "Polygon grounding needs a PIL image with dimensions at least 8."
        )
    reference = image.copy() if image.mode == "RGB" else image.convert("RGB")
    pixels = np.asarray(reference)
    gray = np.asarray(reference.convert("L"), dtype=np.float64)
    bounds = [
        (
            max(4, math.floor(size * opts["min_crop_fraction"])),
            min(size - 1, math.floor(size * opts["max_crop_fraction"])),
        )
        for size in image.size
    ]
    if any((low > high for low, high in bounds)):
        raise ValueError("Crop fractions leave no nondegenerate integer polygon size.")
    for attempt in range(opts["max_attempts"]):
        width, height = [int(rng.integers(low, high + 1)) for low, high in bounds]
        x = int(rng.integers(image.width - width + 1))
        y = int(rng.integers(image.height - height + 1))
        count = int(rng.integers(opts["min_vertices"], opts["max_vertices"] + 1))
        angles = (
            np.arange(count) + rng.uniform(-0.3, 0.3, count)
        ) * 2 * np.pi / count + rng.uniform(0, 2 * np.pi)
        points = np.column_stack((np.cos(angles), np.sin(angles)))
        points = np.rint(
            (points - points.min(axis=0))
            / np.ptp(points, axis=0)
            * [width - 1, height - 1]
        ).astype(int)
        try:
            hull = ConvexHull(points)
        except QhullError:
            continue
        if len(hull.vertices) != count:
            continue
        points = points[hull.vertices]
        canvas = Image.new("L", (width, height))
        ImageDraw.Draw(canvas).polygon([tuple(point) for point in points], fill=255)
        mask = np.asarray(canvas) != 0
        fraction = float(mask.mean())
        texture = float(gray[y : y + height, x : x + width][mask].std())
        if fraction < opts["min_mask_fraction"] or texture < opts["min_texture_std"]:
            continue
        matching = _match_receipt(pixels, mask, (x, y))
        if matching["closest_alternative_rmse"] < opts["min_match_rmse"]:
            continue
        crop = pixels[y : y + height, x : x + width]
        cutout = np.zeros_like(crop)
        cutout[mask] = crop[mask]
        query = Image.fromarray(cutout)
        box = [x, y, x + width, y + height]
        visibility = _visibility(
            reference,
            query,
            mask,
            box,
            opts["min_visible_texture_std"],
            matching,
            opts["min_match_rmse"],
        )
        if visibility is None:
            continue
        normalized = [
            math.floor(1000 * value / dimension + 0.5)
            for value, dimension in zip(box, [image.width, image.height] * 2)
        ]
        if normalized[0] >= normalized[2] or normalized[1] >= normalized[3]:
            continue
        flattened = mask.ravel().astype(np.uint8)
        changes = np.flatnonzero(flattened[1:] != flattened[:-1]) + 1
        runs = np.diff(np.concatenate(([0], changes, [len(flattened)]))).tolist()
        if flattened[0]:
            runs.insert(0, 0)
        vertices = (points + [x, y]).tolist()
        return dict(
            images=[reference, query],
            prompt=GROUNDING_PROMPT,
            answer=json.dumps([{"bbox_2d": normalized, "label": "query"}]),
            operations=dict(
                source_image_size=list(image.size),
                polygon_vertices_xy=vertices,
                crop_box_xyxy=box,
                bbox_2d=normalized,
                coordinate_max=1000,
                bbox_convention="xyxy_half_open_raster_mask_bounds",
                normalization="round_half_up_1000_times_coordinate_divided_by_original_axis_size",
                query_size=[width, height],
                fill_color=[0, 0, 0],
                query_mode="RGB",
                mask_rle=runs,
                mask_rle_order="row_major_alternating_zero_one_start_zero",
                mask_size=[width, height],
                mask_sha256=hashlib.sha256(flattened.tobytes()).hexdigest(),
                mask_rasterization="PIL_ImageDraw_polygon_integer_vertices_fill_255_no_antialias",
                mask_fraction=fraction,
                texture_std=texture,
                matching=matching,
                model_visibility=visibility,
                resize="none",
                rotation_degrees=0,
                sampling="uniform_integer_dimensions_and_origin_angularly_jittered_convex_ellipse",
                size_rounding="floor_fraction_times_axis_size_minimum_four_pixels",
                options=opts,
                attempts_used=attempt + 1,
                max_attempts=opts["max_attempts"],
            ),
        )
    return None
