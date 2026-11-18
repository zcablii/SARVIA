"""Single-image SAR structure targets; no material or object semantic labels."""

from __future__ import annotations
import json
import numpy as np
from scipy import ndimage as ndi
from .domain_tools import (
    selected_power,
    render_power_views,
    reconstruct_power_view,
    decisive_argmax,
)

QUADRANTS = ("TL", "TR", "BL", "BR")
COMMON_OPTIONS = (
    "minimum_gap",
    "lower_percentile",
    "upper_percentile",
    "polarization",
    "temporal",
)


def quadrant_regions(shape):
    h, w = shape
    return [
        [0, 0, h // 2, w // 2],
        [0, w // 2, h // 2, w],
        [h // 2, 0, h, w // 2],
        [h // 2, w // 2, h, w],
    ]


def split_quadrants(power):
    return [power[a:c, b:d] for a, b, c, d in quadrant_regions(power.shape)]


def heterogeneity_score(power, parameters):
    mean = float(np.mean(power))
    return float(np.var(power) / mean**2) if mean > 0 else 0.0


def concentration_score(power, parameters):
    flat = power.ravel()
    count = max(1, int(np.ceil(parameters["top_fraction"] * flat.size)))
    return (
        float(np.partition(flat, flat.size - count)[-count:].sum() / flat.sum())
        if flat.sum() > 0
        else 0.0
    )


def smooth(power, window):
    return ndi.uniform_filter(power.astype(np.float64), size=window, mode="reflect")


def log_power(power):
    return np.log(
        np.maximum(power, max(float(power.max()) * 1e-12, np.finfo(float).tiny))
    )


def persistent_edge_score(power, parameters):
    """Mean common gradient strength, gated by axial gradient alignment at two scales."""
    gradients = [np.gradient(log_power(smooth(power, k))) for k in parameters["scales"]]
    gy1, gx1 = gradients[0]
    gy2, gx2 = gradients[1]
    a, b = (np.hypot(gy1, gx1), np.hypot(gy2, gx2))
    denom = a * b
    alignment = np.divide(
        np.abs(gy1 * gy2 + gx1 * gx2), denom, out=np.zeros_like(a), where=denom > 1e-20
    )
    common = np.minimum(a, b)
    active = (alignment >= parameters["alignment_cosine"]) & (
        common >= parameters["gradient_floor"]
    )
    return float(np.mean(common * active))


def component_sizes(mask, min_area):
    labels, _ = ndi.label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    ids = np.flatnonzero(sizes >= min_area)
    return (labels, sizes, ids)


def bright_cluster_score(power, parameters):
    target = smooth(power, parameters["smooth_window"])
    background = smooth(power, parameters["background_window"])
    mask = target > parameters["bright_ratio"] * background
    _, _, ids = component_sizes(mask, parameters["min_area"])
    return float(len(ids) / power.size)


def direction_details(power, parameters):
    gy, gx = np.gradient(log_power(smooth(power, parameters["smooth_window"])))
    tensor = np.array(
        [[np.mean(gx * gx), np.mean(gx * gy)], [np.mean(gx * gy), np.mean(gy * gy)]]
    )
    values, vectors = np.linalg.eigh(tensor)
    energy = float(values.sum())
    coherence = float((values[1] - values[0]) / energy) if energy > 1e-12 else 0.0
    angle = float(np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0])) % 180)
    bins = np.array([0.0, 45.0, 90.0, 135.0])
    distance = np.abs((angle - bins + 90) % 180 - 90)
    index = int(np.argmin(distance))
    answer = ("horizontal", "diagonal_down_right", "vertical", "diagonal_up_right")[
        index
    ]
    if (
        coherence < parameters["min_coherence"]
        or distance[index] > parameters["max_angle_error_deg"]
    ):
        answer = None
    return dict(
        answer=answer,
        angle_degrees=angle,
        coherence=coherence,
        tensor_eigenvalues=values.tolist(),
        axis="image_x_right_y_down",
    )


def low_shape_details(power, parameters):
    target = smooth(power, parameters["smooth_window"])
    mask = target < parameters["low_ratio"] * float(np.median(target))
    labels, sizes, ids = component_sizes(mask, parameters["min_area"])
    winner = decisive_argmax(sizes[ids], parameters["minimum_gap"])
    if winner is None:
        return {"answer": None}
    yy, xx = np.nonzero(labels == ids[winner])
    covariance = np.cov(np.stack([yy, xx]), bias=True)
    values = np.linalg.eigvalsh(covariance)
    elongation = float(np.sqrt((values[1] + 1 / 12) / (values[0] + 1 / 12)))
    if elongation >= parameters["elongated_ratio"]:
        shape = "elongated"
    elif elongation <= parameters["compact_ratio"]:
        shape = "compact"
    else:
        return {"answer": None, "elongation": elongation}
    cy, cx = (float(yy.mean()), float(xx.mean()))
    h, w = power.shape
    if min(abs(cy - h / 2), abs(cx - w / 2)) < parameters["centroid_margin_pixels"]:
        return {"answer": None, "elongation": elongation}
    location = QUADRANTS[2 * int(cy >= h / 2) + int(cx >= w / 2)]
    answer = json.dumps({"location": location, "shape": shape}, separators=(",", ":"))
    return dict(
        answer=answer,
        centroid_row_col=[cy, cx],
        elongation=elongation,
        area_pixels=int(len(yy)),
        threshold=float(np.median(target)) * parameters["low_ratio"],
    )


def extent_score(power, parameters):
    mask = smooth(power, parameters["smooth_window"]) > parameters["absolute_threshold"]
    labels, sizes, ids = component_sizes(mask, parameters["min_area"])
    if not len(ids):
        return 0.0
    largest = decisive_argmax(sizes[ids], parameters["minimum_gap"])
    if largest is None:
        return float("nan")
    yy, xx = np.nonzero(labels == ids[largest])
    coords = yy if parameters["axis"] == "row" else xx
    return float((coords.max() - coords.min() + 1) * parameters["spacing_m"])


def _integer_option(options, name, default, minimum=1):
    value = options.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return value


def _parameters(name, context, power):
    options = context.get("options", {})
    params = {}
    if name == "sar_scattering_concentration":
        params["top_fraction"] = float(options.get("top_fraction", 0.01))
        if not 0 < params["top_fraction"] < 1:
            raise ValueError("top_fraction must be in (0,1).")
    if name == "sar_persistent_edges":
        scales = options.get("scales", [3, 9])
        if (
            not isinstance(scales, (list, tuple))
            or len(scales) != 2
            or any(
                (
                    isinstance(x, bool)
                    or not isinstance(x, int)
                    or x < 1
                    or (x % 2 != 1)
                    for x in scales
                )
            )
            or (scales[0] >= scales[1])
        ):
            raise ValueError("scales requires two increasing positive odd windows.")
        params.update(
            scales=list(scales),
            alignment_cosine=float(options.get("alignment_cosine", 0.8)),
            gradient_floor=float(options.get("gradient_floor", 0.01)),
        )
        if not 0 <= params["alignment_cosine"] <= 1 or params["gradient_floor"] < 0:
            raise ValueError("Invalid edge alignment or gradient floor.")
    if name in (
        "sar_texture_direction",
        "sar_bright_cluster",
        "sar_low_return_shape",
        "sar_region_extent",
    ):
        params["smooth_window"] = _integer_option(options, "smooth_window", 3)
    if name == "sar_texture_direction":
        params.update(
            min_coherence=float(options.get("min_coherence", 0.25)),
            max_angle_error_deg=float(options.get("max_angle_error_deg", 15)),
        )
        if (
            not 0 < params["min_coherence"] <= 1
            or not 0 < params["max_angle_error_deg"] < 22.5
        ):
            raise ValueError(
                "Direction thresholds must reject isotropic fields and bin boundaries."
            )
    if name in ("sar_bright_cluster", "sar_low_return_shape", "sar_region_extent"):
        params["min_area"] = _integer_option(options, "min_area", 8, minimum=2)
    if name in ("sar_bright_cluster", "sar_region_extent"):
        params["bright_ratio"] = float(options.get("bright_ratio", 2))
        if params["bright_ratio"] <= 1:
            raise ValueError("bright_ratio must exceed 1.")
    if name == "sar_bright_cluster":
        params["background_window"] = _integer_option(options, "background_window", 21)
        if params["background_window"] <= params["smooth_window"]:
            raise ValueError("background_window must exceed smooth_window.")
    if name in ("sar_low_return_shape", "sar_region_extent"):
        params["minimum_gap"] = float(options.get("minimum_gap", 0.05))
    if name == "sar_low_return_shape":
        params.update(
            low_ratio=float(options.get("low_ratio", 0.5)),
            elongated_ratio=float(options.get("elongated_ratio", 2)),
            compact_ratio=float(options.get("compact_ratio", 1.5)),
            centroid_margin_pixels=2.0,
        )
        if (
            not 0 < params["low_ratio"] < 1
            or not 1 <= params["compact_ratio"] < params["elongated_ratio"]
        ):
            raise ValueError("Invalid low-return threshold or shape ratio bounds.")
    if name == "sar_region_extent":
        params["axis"] = options.get("axis", "col")
        if params["axis"] not in ("row", "col"):
            raise ValueError("axis must be row or col.")
        spacing = [
            float(context["metadata"][f"{axis}_spacing_m"]) for axis in ("row", "col")
        ]
        if not np.isfinite(spacing).all() or min(spacing) <= 0:
            raise ValueError("Pixel spacings must be positive and finite.")
        params.update(
            row_spacing_m=spacing[0],
            col_spacing_m=spacing[1],
            spacing_m=spacing[0 if params["axis"] == "row" else 1],
            absolute_threshold=float(np.median(smooth(power, params["smooth_window"])))
            * params["bright_ratio"],
        )
    if any((isinstance(v, float) and (not np.isfinite(v)) for v in params.values())):
        raise ValueError("SAR parameters must be finite.")
    return params


def spatial_prompt(name, operations):
    p = operations["parameters"]
    display = operations["display"]
    shapes = display["source_shapes"]
    scale = f"Shared log-power scale: black {display['db_min']:g} dB, white {display['db_max']:g} dB. "
    grid = f"{shapes[0][0]}x{shapes[0][1]}"
    if len(shapes) == 5:
        crops = [f"{height}x{width}" for height, width in shapes[1:]]
        crop_grids = (
            crops[0]
            if len(set(crops)) == 1
            else ", ".join(
                (f"{label} {shape}" for label, shape in zip(QUADRANTS, crops))
            )
        )
        grid = f"full {grid}; crops {crop_grids}"
    native_scale = f"Measure on native SAR pixels (rows x columns): {grid}. "
    if name not in ("sar_local_heterogeneity", "sar_scattering_concentration"):
        native_scale += "Mean filters reflect boundaries. "
    if name == "sar_texture_direction":
        return scale + (
            f"Images: SAR relative power, then its power-mean smoothed view. Which direction follows the dominant texture or edge tangent? Use the minimum-gradient structure-tensor direction of log power after {p['smooth_window']}-pixel mean smoothing. "
            + native_scale
            + "Image x points right, y down. Return only horizontal, vertical, diagonal_down_right, or diagonal_up_right."
        )
    if name == "sar_low_return_shape":
        return scale + (
            f"Images: SAR relative power, then its power-mean smoothed view. Find the largest 8-connected low-return region (>= {p['min_area']} pixels), below {p['low_ratio']} times median power after {p['smooth_window']}-pixel mean smoothing. "
            + native_scale
            + f'Return JSON with "location" (centroid quadrant: TL/TR/BL/BR) and "shape": compact if covariance-axis ratio <= {p["compact_ratio"]}, elongated if >= {p["elongated_ratio"]}.'
        )
    question = {
        "sar_local_heterogeneity": "Which quadrant has the most heterogeneous power, measured by population Var(I)/mean(I)^2?",
        "sar_scattering_concentration": f"Which quadrant has the highest power share in its brightest {100 * p.get('top_fraction', 0.01):g}% of pixels (round count up)?",
        "sar_persistent_edges": f"Which quadrant has the strongest persistent boundaries? Score: mean minimum log-power gradient magnitude across {p.get('scales')} pixel power-mean windows; keep axial alignment cosine >= {p.get('alignment_cosine')} and minimum magnitude >= {p.get('gradient_floor')}.",
        "sar_bright_cluster": f"Which quadrant has the most bright clusters per pixel? Count 8-connected regions of >= {p.get('min_area')} pixels where {p.get('smooth_window')}-pixel mean power > {p.get('bright_ratio')} times local {p.get('background_window')}-pixel mean power.",
        "sar_region_extent": f"Which quadrant has the greatest {p.get('axis')}-axis pixel-footprint span for its largest bright component? Components are 8-connected, >= {p.get('min_area')} pixels; {p.get('smooth_window')}-pixel mean power > {p.get('bright_ratio')} times the full-image median of smoothed power.",
    }[name]
    prompt = scale + (
        "Images: full SAR power, then TL/TR/BL/BR crops. "
        + question
        + " "
        + native_scale
        + "Return only TL, TR, BL, or BR."
    )
    if name == "sar_region_extent":
        prompt += f" Image-plane pixel spacing: rows {p['row_spacing_m']:g} m, columns {p['col_spacing_m']:g} m. Spans are not ground distances or physical object sizes."
    return prompt


def _build(context, name, score=None, details=None):
    options = context.get("options", {})
    if any((isinstance(value, (bool, np.bool_)) for value in options.values())):
        raise ValueError("SAR numeric task options do not accept booleans.")
    power, selection = selected_power(
        context, options.get("polarization"), options.get("temporal")
    )
    params = _parameters(name, context, power)
    gap = float(options.get("minimum_gap", 0.05))
    decisive_argmax([1, 0], gap)
    if score:
        views = [power, *split_quadrants(power)]
        regions = [[0, 0, *power.shape], *quadrant_regions(power.shape)]
        labels = ["Full power image", *QUADRANTS]
    else:
        views = [power, smooth(power, params["smooth_window"])]
        regions = [[0, 0, *power.shape]] * 2
        labels = ["Full power image", "Power-mean smoothed view"]
    size = int(context["model_image"].width)
    images, display = render_power_views(
        views,
        size,
        float(options.get("lower_percentile", 0)),
        float(options.get("upper_percentile", 100)),
    )
    reconstructed = [
        reconstruct_power_view(im, display, source.shape)
        for im, source in zip(images, views)
    ]
    operations = dict(
        domain_task=name,
        power_selection=selection,
        display=display,
        parameters=params,
        minimum_gap=gap,
        image_labels=labels,
        image_regions=regions,
        visible_answer_verified=True,
    )
    if score:
        scores = [score(v, params) for v in views[1:]]
        visible_params = dict(params)
        if name == "sar_region_extent":
            visible_params["absolute_threshold"] = (
                float(np.median(smooth(reconstructed[0], params["smooth_window"])))
                * params["bright_ratio"]
            )
            operations["span_reference"] = "image_plane_pixel_footprint"
        visible = [score(v, visible_params) for v in reconstructed[1:]]
        answer_index = decisive_argmax(scores, gap)
        if answer_index is None or decisive_argmax(visible, gap) != answer_index:
            return None
        answer = QUADRANTS[answer_index]
        operations.update(raw_scores=scores, visible_scores=visible)
    else:
        raw_details = details(power, params)
        visible_details = details(reconstructed[0], params)
        answer = raw_details["answer"]
        if answer is None or answer != visible_details["answer"]:
            return None
        operations.update(raw_details=raw_details, visible_details=visible_details)
    operations["answer"] = answer
    return dict(
        images=images,
        prompt=spatial_prompt(name, operations),
        answer=answer,
        operations=operations,
        image_sources=[None] * len(images),
        candidates=[],
    )


def local_heterogeneity(context):
    return _build(context, "sar_local_heterogeneity", heterogeneity_score)


def scattering_concentration(context):
    return _build(context, "sar_scattering_concentration", concentration_score)


def persistent_edges(context):
    return _build(context, "sar_persistent_edges", persistent_edge_score)


def bright_cluster(context):
    return _build(context, "sar_bright_cluster", bright_cluster_score)


def texture_direction(context):
    return _build(context, "sar_texture_direction", details=direction_details)


def low_return_shape(context):
    return _build(context, "sar_low_return_shape", details=low_shape_details)


def region_extent(context):
    return _build(context, "sar_region_extent", extent_score)


def register_spatial_tasks(register_task):
    specific = {
        "sar_local_heterogeneity": (local_heterogeneity, ()),
        "sar_scattering_concentration": (scattering_concentration, ("top_fraction",)),
        "sar_persistent_edges": (
            persistent_edges,
            ("scales", "alignment_cosine", "gradient_floor"),
        ),
        "sar_texture_direction": (
            texture_direction,
            ("smooth_window", "min_coherence", "max_angle_error_deg"),
        ),
        "sar_bright_cluster": (
            bright_cluster,
            ("smooth_window", "background_window", "bright_ratio", "min_area"),
        ),
        "sar_low_return_shape": (
            low_return_shape,
            (
                "smooth_window",
                "low_ratio",
                "min_area",
                "elongated_ratio",
                "compact_ratio",
            ),
        ),
        "sar_region_extent": (
            region_extent,
            ("smooth_window", "bright_ratio", "min_area", "axis"),
        ),
    }
    for name, (builder, extra) in specific.items():
        register_task(
            name,
            builder,
            allowed_options=COMMON_OPTIONS + extra,
            required_capabilities=("model_image", "raw_sar"),
            required_metadata=("row_spacing_m", "col_spacing_m")
            if name == "sar_region_extent"
            else (),
        )
