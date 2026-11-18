"""Deterministic polarization and temporal SAR tasks on verified native data.

All views retain one common dB scale. Temporal comparisons require actual
image alignment evidence in addition to metadata agreement. Kuro's sec1/sec2
are unordered reference observations, never an inferred chronological series.
"""

from __future__ import annotations
from copy import deepcopy
from functools import partial
import hashlib
import json
import re
import numpy as np
from scipy.ndimage import gaussian_filter
from .domain_tools import (
    selected_power,
    render_power_views,
    reconstruct_power_view,
    require_full_valid,
)

QUADRANTS = ("TL", "TR", "BL", "BR")
ORBIT_REFERENCE = "https://sentiwiki.copernicus.eu/web/s1-products"
COMMON_OPTIONS = ("minimum_gap", "image_size", "max_shift", "min_alignment_correlation")
EXTRA_OPTIONS = {
    "sar_polarization_ratio": (),
    "sar_cross_polarization_match": ("crop_fraction", "minimum_structure_gap"),
    "sar_polarization_texture": (),
    "sar_pair_change": ("change_threshold_db",),
    "sar_temporal_stability": ("change_threshold_db",),
    "sar_reference_change": ("change_threshold_db", "reference_tolerance_db"),
    "sar_low_return_persistence": (
        "change_threshold_db",
        "reference_tolerance_db",
        "low_quantile",
    ),
    "sar_texture_change": ("texture_change_fraction", "reference_tolerance_fraction"),
    "sar_polarization_change": ("change_threshold_db", "reference_tolerance_db"),
}
DEFAULTS = dict(
    minimum_gap=0.05,
    image_size=448,
    max_shift=4,
    min_alignment_correlation=0.35,
    crop_fraction=0.5,
    minimum_structure_gap=0.08,
    change_threshold_db=2.0,
    reference_tolerance_db=1.5,
    low_quantile=0.25,
    texture_change_fraction=0.25,
    reference_tolerance_fraction=0.25,
)


def parameters(task, supplied):
    if task not in EXTRA_OPTIONS:
        raise ValueError(f"Unknown multiview task: {task}")
    allowed = COMMON_OPTIONS + EXTRA_OPTIONS[task]
    extra = set(supplied) - {"name", *allowed}
    if extra:
        raise ValueError(f"Unknown multiview options: {sorted(extra)}")
    result = {key: supplied.get(key, DEFAULTS[key]) for key in allowed}
    for key, value in result.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or (not np.isfinite(value))
        ):
            raise ValueError(f"{key} must be finite numeric data.")
    if (
        not isinstance(result["image_size"], int)
        or result["image_size"] < 32
        or result["image_size"] % 2
    ):
        raise ValueError("image_size must be an even integer >=32.")
    if not isinstance(result["max_shift"], int) or not 0 <= result["max_shift"] <= 12:
        raise ValueError("max_shift must be an integer in [0,12].")
    if (
        not 0 < result["minimum_gap"] < 1
        or not 0 < result["min_alignment_correlation"] <= 1
    ):
        raise ValueError("Invalid selection/alignment thresholds.")
    for key in (
        "change_threshold_db",
        "reference_tolerance_db",
        "texture_change_fraction",
        "reference_tolerance_fraction",
        "minimum_structure_gap",
    ):
        if key in result and result[key] <= 0:
            raise ValueError(f"{key} must be positive.")
    if not 0.1 <= result.get("crop_fraction", 0.5) <= 0.5:
        raise ValueError("crop_fraction must be in [.1,.5].")
    if not 0 < result.get("low_quantile", 0.25) < 0.5:
        raise ValueError("low_quantile must be between 0 and .5.")
    return result


def _quadrants(array):
    h, w = array.shape
    return [
        array[: h // 2, : w // 2],
        array[: h // 2, w // 2 :],
        array[h // 2 :, : w // 2],
        array[h // 2 :, w // 2 :],
    ]


def _corr(a, b):
    x = np.asarray(a, dtype=float).ravel()
    y = np.asarray(b, dtype=float).ravel()
    x = x - x.mean()
    y = y - y.mean()
    denominator = np.sqrt(np.sum(x * x) * np.sum(y * y))
    return float(np.sum(x * y) / denominator) if denominator > 1e-12 else 0.0


def _structure(power):
    log = np.log(np.asarray(power, dtype=float))
    return gaussian_filter(log, 1, mode="reflect") - gaussian_filter(
        log, 8, mode="reflect"
    )


def align_power_views(powers, *, max_shift=4, min_correlation=0.35):
    """Find bounded integer translations and crop common, original valid pixels.

    Correlation uses high-pass log-power structure and samples every other pixel.
    A one-pixel wider search rejects shifts beyond the permitted bound. This is
    a quality gate and integer alignment, not a claim of subpixel coregistration.
    """
    arrays = [np.asarray(p, dtype=float) for p in powers]
    if not arrays or any(
        (
            p.ndim != 2
            or p.shape != arrays[0].shape
            or (not np.isfinite(p).all())
            or np.any(p <= 0)
            for p in arrays
        )
    ):
        raise ValueError("Alignment requires equal finite positive 2-D power views.")
    h, w = arrays[0].shape
    radius = max_shift + 1
    margin = radius + 8
    if min(h, w) < 2 * margin + 32:
        return (None, {"reason": "insufficient_alignment_support"})
    features = [_structure(p) for p in arrays]
    template = features[0][margin : h - margin : 2, margin : w - margin : 2]
    offsets = [[0, 0]]
    correlations = [1.0]
    margins = [None]
    for feature in features[1:]:
        scores = []
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                crop = feature[
                    margin + dy : h - margin + dy : 2, margin + dx : w - margin + dx : 2
                ]
                scores.append((_corr(template, crop), dy, dx))
        scores.sort(key=lambda v: (v[0], -abs(v[1]) - abs(v[2])), reverse=True)
        best, dy, dx = scores[0]
        peak_margin = best - scores[1][0]
        if (
            best < min_correlation
            or max(abs(dy), abs(dx)) > max_shift
            or peak_margin < 0.001
        ):
            return (
                None,
                dict(
                    reason="alignment_quality",
                    best_correlation=best,
                    best_offset=[dy, dx],
                ),
            )
        offsets.append([dy, dx])
        correlations.append(best)
        margins.append(peak_margin)
    border = max_shift + 1
    out_h = (h - 2 * border) // 2 * 2
    out_w = (w - 2 * border) // 2 * 2
    boxes = [
        [border + dx, border + dy, border + dx + out_w, border + dy + out_h]
        for dy, dx in offsets
    ]
    aligned = [p[y0:y1, x0:x1].copy() for p, (x0, y0, x1, y1) in zip(arrays, boxes)]
    return (
        aligned,
        dict(
            method="bounded_integer_translation_highpass_log_power",
            offsets=offsets,
            correlations=correlations,
            peak_margins=margins,
            crop_boxes_xyxy=boxes,
            max_shift=max_shift,
            minimum_correlation=min_correlation,
            search_radius=radius,
            minimum_peak_margin=0.001,
            gaussian_sigmas=[1, 8],
            correlation_stride=2,
            shape=[out_h, out_w],
            units="source_pixels",
            subpixel_registration_claimed=False,
        ),
    )


def _source(context):
    return context.get("source", context)


def _identity(context):
    s = _source(context)
    metadata = context.get("metadata", s.get("metadata", {}))
    row = s.get("row", {})
    return dict(
        chip_id=str(row.get("chip_id", metadata.get("sample_id", ""))),
        collect_id=str(row.get("collect_id", "")),
        sha256=s.get("sha256"),
        source_hashes=dict(s.get("source_hashes", {})),
        raw_members=list(s.get("raw_members", [])),
        split=metadata.get("split", s.get("split")),
        file_id=metadata.get("file_id"),
        acquisition_time=metadata.get("S1_time"),
    )


def _frame(context, polarization, temporal, label):
    require_full_valid(context)
    power, selection = selected_power(
        context, polarization=polarization, temporal=temporal
    )
    receipt = dict(
        _identity(context),
        selection=selection,
        polarization=polarization,
        temporal=temporal,
        label=label,
        power_sha256=hashlib.sha256(
            np.asarray(power, dtype="<f8").tobytes()
        ).hexdigest(),
    )
    return (power, receipt)


def _orbit(metadata):
    fid = metadata.get("file_id", "")
    match = re.fullmatch(
        "(S1[AB])_([A-Z0-9]+)_GRD[A-Z]_1SDV_(\\d{8}T\\d{6})_(\\d{8}T\\d{6})_(\\d{6})_[A-Z0-9]+_[A-Z0-9]+",
        str(fid),
    )
    if not match or metadata.get("time_source") != "zarr_time_and_file_id":
        return None
    platform, mode, stamp, _, orbit = match.groups()
    actual = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}T{stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}"
    if actual != metadata.get("S1_time"):
        return None
    relative = (int(orbit) - {"S1A": 73, "S1B": 27}[platform]) % 175 + 1
    return dict(
        platform=platform,
        mode=mode,
        absolute_orbit=int(orbit),
        relative_orbit=relative,
        formula_reference=ORBIT_REFERENCE,
    )


def _terra_group(context, count):
    origin = _source(context)
    ident = _identity(context)
    base = context["metadata"]
    orbit = _orbit(base)
    if (
        not orbit
        or not ident["collect_id"]
        or (not ident["split"])
        or (base.get("geometry_source") != "zarr_x_y_and_scalar_crs")
    ):
        return None
    peers = []
    seen = set()
    for other in [origin, *context.get("pool", context.get("candidate_contexts", []))]:
        other = other.get("source", other)
        meta = other.get("metadata", {})
        item = _identity(other)
        if (
            item["chip_id"] in seen
            or item["collect_id"] != ident["collect_id"]
            or item["split"] != ident["split"]
        ):
            continue
        other_orbit = _orbit(meta)
        if (
            other.get("raw_kind") != "terramesh_s1grd_db"
            or not other_orbit
            or (other_orbit["mode"], other_orbit["relative_orbit"])
            != (orbit["mode"], orbit["relative_orbit"])
            or (meta.get("geometry_source") != "zarr_x_y_and_scalar_crs")
        ):
            continue
        if any(
            (
                meta.get(k) is None or base.get(k) is None
                for k in ("crs", "bounds", "geotransform")
            )
        ):
            continue
        if any(
            (
                not np.allclose(meta[k], base[k], rtol=0, atol=1e-06)
                for k in ("crs", "bounds", "geotransform")
            )
        ):
            continue
        try:
            require_full_valid(other)
        except ValueError:
            continue
        if not item["sha256"] or not item["source_hashes"]:
            continue
        seen.add(item["chip_id"])
        peers.append(other)
    peers.sort(
        key=lambda p: (_identity(p)["acquisition_time"], _identity(p)["chip_id"])
    )
    if len({_identity(p)["acquisition_time"] for p in peers}) != len(peers):
        return None
    if len({_identity(p)["sha256"] for p in peers}) != len(peers):
        return None
    if not any((_identity(p)["chip_id"] == ident["chip_id"] for p in peers)):
        return None
    if len(peers) < count:
        return None
    if count == 2:
        other = next(
            (p for p in peers if _identity(p)["chip_id"] != ident["chip_id"]), None
        )
        chosen = [origin, other]
        chosen.sort(key=lambda p: _identity(p)["acquisition_time"])
    else:
        if len(peers) != 4:
            return None
        chosen = peers
    return chosen


def _cached_alignment(context, powers, frames, params):
    """Cache at most eight metadata-only receipts on this ephemeral source.

    Callers have already repeated source validity, grouping and power hashes.
    Independent review bypasses this optimization explicitly.
    """
    kwargs = dict(
        max_shift=params["max_shift"],
        min_correlation=params["min_alignment_correlation"],
    )
    if context.get("disable_alignment_cache", False):
        return align_power_views(powers, **kwargs)
    key = (
        "bounded_integer_translation_highpass_log_power_v1",
        tuple(
            (
                (frame["power_sha256"], tuple(power.shape))
                for frame, power in zip(frames, powers)
            )
        ),
        kwargs["max_shift"],
        kwargs["min_correlation"],
    )
    cache = _source(context).setdefault("_multiview_alignment_cache", {})
    if key not in cache:
        aligned, receipt = align_power_views(powers, **kwargs)
        cache[key] = deepcopy(receipt)
        while len(cache) > 8:
            del cache[next(iter(cache))]
        return (aligned, deepcopy(receipt))
    receipt = deepcopy(cache[key])
    boxes = receipt.get("crop_boxes_xyxy")
    if boxes is None:
        return (None, receipt)
    if len(boxes) != len(powers):
        raise ValueError("Cached alignment frame count is invalid.")
    aligned = []
    for power, box in zip(powers, boxes):
        x0, y0, x1, y1 = box
        if (
            not 0 <= x0 < x1 <= power.shape[1]
            or not 0 <= y0 < y1 <= power.shape[0]
            or [y1 - y0, x1 - x0] != receipt["shape"]
        ):
            raise ValueError("Cached alignment crop geometry is invalid.")
        aligned.append(power[y0:y1, x0:x1].copy())
    return (aligned, receipt)


def prepare_multiview(context, task, params):
    """Validate native sources and form aligned powers; no answer is calculated."""
    require_full_valid(context)
    kind = context["raw_kind"]
    frames = []
    powers = []
    candidates = []

    def append(ctx, pol, temp, label):
        p, r = _frame(ctx, pol, temp, label)
        powers.append(p)
        frames.append(r)

    if task in (
        "sar_polarization_ratio",
        "sar_cross_polarization_match",
        "sar_polarization_texture",
    ):
        if kind not in ("terramesh_s1grd_db", "kurosiwo_slc") or (
            task == "sar_polarization_ratio" and kind != "terramesh_s1grd_db"
        ):
            raise ValueError(
                "This polarization task is incompatible with the raw dataset."
            )
        temporal = (
            context.get("rendering", {}).get("temporal", "flood")
            if kind == "kurosiwo_slc"
            else None
        )
        append(context, "VV", temporal, "VV")
        append(context, "VH", temporal, "VH")
    elif task in ("sar_pair_change", "sar_temporal_stability"):
        if kind != "terramesh_s1grd_db":
            raise ValueError("Terra temporal tasks require native TerraMesh.")
        group = _terra_group(context, 2 if task == "sar_pair_change" else 4)
        if group is None:
            return None
        for i, item in enumerate(group):
            append(
                item,
                "VV",
                None,
                f"Date {i + 1} · {_identity(item)['acquisition_time']}",
            )
            frames[-1]["orbit"] = _orbit(item["metadata"])
            frames[-1]["grid"] = {
                key: item["metadata"][key] for key in ("crs", "bounds", "geotransform")
            }
            if _identity(item)["chip_id"] != _identity(context)["chip_id"]:
                candidates.append(item)
    else:
        if kind != "kurosiwo_slc":
            raise ValueError("Reference tasks require native Kuro Siwo.")
        if context["metadata"].get("temporal_order") != ["flood", "sec1", "sec2"]:
            raise ValueError("Kuro temporal order evidence is missing or unsupported.")
        for pol in ("VV", "VH") if task == "sar_polarization_change" else ("VV",):
            for temporal, label in [("sec1", "A"), ("sec2", "B"), ("flood", "C")]:
                append(context, pol, temporal, f"{label} · {pol}")
    aligned, alignment = _cached_alignment(context, powers, frames, params)
    if aligned is None:
        return None
    return dict(
        powers=aligned, frames=frames, candidates=candidates, alignment=alignment
    )


def _select(scores, gap, minimum=0.0, invert=False):
    a = np.asarray(scores, float)
    if not np.isfinite(a).all() or len(a) < 2:
        return None
    order = np.argsort(a if not invert else -a)
    top = int(order[-1])
    other = int(order[-2])
    diff = abs(float(a[top] - a[other]))
    scale = max(abs(float(a[top])), abs(float(a[other])), 1e-09)
    if diff <= max(1e-07, gap * scale) or (not invert and a[top] < minimum):
        return None
    return top


def multiview_metrics(task, powers, params):
    """Raw numerical definitions. The review module reimplements these independently."""
    means = np.asarray([[tile.mean() for tile in _quadrants(p)] for p in powers])
    cvs = np.asarray(
        [
            [tile.var(ddof=0) / tile.mean() ** 2 for tile in _quadrants(p)]
            for p in powers
        ]
    )
    db = 10 * np.log10(means)
    metrics = dict(mean_power=means.tolist(), cv2=cvs.tolist())
    if task == "sar_polarization_ratio":
        metrics["ratio_db"] = (db[1] - db[0]).tolist()
    elif task == "sar_polarization_texture":
        metrics["global_cv2"] = [float(p.var() / p.mean() ** 2) for p in powers]
    elif task == "sar_pair_change":
        metrics["change_db"] = (db[1] - db[0]).tolist()
    elif task == "sar_temporal_stability":
        metrics["range_db"] = np.ptp(db, axis=0).tolist()
    elif task in (
        "sar_reference_change",
        "sar_low_return_persistence",
        "sar_polarization_change",
    ):
        metrics["reference_difference_db"] = (db[1] - db[0]).tolist()
        metrics["change_from_a_db"] = (db[2] - db[0]).tolist()
        metrics["change_from_b_db"] = (db[2] - db[1]).tolist()
        if task == "sar_low_return_persistence":
            metrics["low_threshold_power"] = float(
                np.quantile(means[:2], params["low_quantile"])
            )
        if task == "sar_polarization_change":
            metrics["vh_reference_difference_db"] = (db[4] - db[3]).tolist()
            metrics["vh_change_from_a_db"] = (db[5] - db[3]).tolist()
            metrics["vh_change_from_b_db"] = (db[5] - db[4]).tolist()
    elif task == "sar_texture_change":
        denominator = np.maximum((cvs[0] + cvs[1]) / 2, 1e-08)
        metrics["reference_cv2_difference_fraction"] = (
            np.abs(cvs[1] - cvs[0]) / denominator
        ).tolist()
        metrics["cv2_change_fraction"] = (
            (cvs[2] - (cvs[0] + cvs[1]) / 2) / denominator
        ).tolist()
    return metrics


def select_multiview_answer(task, metrics, params, query_quadrant=None):
    """Return (answer, query quadrant), rejecting ties and insufficient changes."""
    gap = params["minimum_gap"]
    index = None
    if task == "sar_polarization_ratio":
        index = _select(np.power(10.0, np.asarray(metrics["ratio_db"]) / 10), gap)
    elif task == "sar_polarization_texture":
        i = _select(metrics["global_cv2"], gap)
        return (("VV", "VH")[i], None) if i is not None else (None, None)
    elif task == "sar_pair_change":
        index = _select(
            np.abs(metrics["change_db"]), gap, params["change_threshold_db"]
        )
    elif task == "sar_temporal_stability":
        if max(metrics["range_db"]) < params["change_threshold_db"]:
            return (None, None)
        index = _select(metrics["range_db"], gap, invert=True)
    elif task == "sar_texture_change":
        change = np.abs(metrics["cv2_change_fraction"])
        valid = (
            np.asarray(metrics["reference_cv2_difference_fraction"])
            <= params["reference_tolerance_fraction"]
        )
        index = _select(
            np.where(valid, change, 0), gap, params["texture_change_fraction"]
        )
    else:
        da = np.asarray(metrics["change_from_a_db"])
        db = np.asarray(metrics["change_from_b_db"])
        refs = (
            np.abs(metrics["reference_difference_db"])
            <= params["reference_tolerance_db"]
        )
        consistent = (da * db > 0) & refs
        strength = np.minimum(np.abs(da), np.abs(db))
        threshold = params["change_threshold_db"]
        if task == "sar_reference_change":
            index = _select(np.where(consistent, strength, 0), gap, threshold)
        elif task == "sar_low_return_persistence":
            means = np.asarray(metrics["mean_power"])
            low = metrics["low_threshold_power"]
            persistent = (means[:3].max(axis=0) < low * (1 - gap)) & refs
            new = (
                (means[2] < low * (1 - gap))
                & (means[:2].min(axis=0) > low * (1 + gap))
                & consistent
                & (da < -threshold)
                & (db < -threshold)
            )
            possible = np.flatnonzero(persistent | new)
            if query_quadrant is not None:
                possible = (
                    np.asarray([QUADRANTS.index(query_quadrant)])
                    if (persistent | new)[QUADRANTS.index(query_quadrant)]
                    else []
                )
            if len(possible) == 0:
                return (None, None)
            q = int(possible[0])
            return ("newly_low" if new[q] else "persistent_low", QUADRANTS[q])
        elif task == "sar_polarization_change":
            va = np.asarray(metrics["vh_change_from_a_db"])
            vb = np.asarray(metrics["vh_change_from_b_db"])
            valid = (
                consistent
                & (strength >= threshold)
                & (va * vb > 0)
                & (np.minimum(np.abs(va), np.abs(vb)) >= threshold)
                & (
                    np.abs(metrics["vh_reference_difference_db"])
                    <= params["reference_tolerance_db"]
                )
            )
            possible = np.flatnonzero(valid)
            if query_quadrant is not None:
                possible = (
                    np.asarray([QUADRANTS.index(query_quadrant)])
                    if valid[QUADRANTS.index(query_quadrant)]
                    else []
                )
            if len(possible) == 0:
                return (None, None)
            q = int(possible[0])
            return ("same_sign" if da[q] * va[q] > 0 else "opposite_sign", QUADRANTS[q])
    if task == "sar_pair_change" and index is not None:
        return (
            json.dumps(
                {
                    "quadrant": QUADRANTS[index],
                    "direction": "increase"
                    if metrics["change_db"][index] > 0
                    else "decrease",
                },
                separators=(",", ":"),
            ),
            None,
        )
    return (QUADRANTS[index], None) if index is not None else (None, None)


def _crop_options(powers, params, rng):
    h, w = powers[0].shape
    n = max(16, int(min(h, w) * params["crop_fraction"]) // 2 * 2)
    centers = [
        (h // 4, w // 4),
        (h // 4, 3 * w // 4),
        (3 * h // 4, w // 4),
        (3 * h // 4, 3 * w // 4),
    ]
    boxes = [[x - n // 2, y - n // 2, x + n // 2, y + n // 2] for y, x in centers]
    vv = [powers[0][y0:y1, x0:x1] for x0, y0, x1, y1 in boxes]
    vh = [powers[1][y0:y1, x0:x1] for x0, y0, x1, y1 in boxes]
    for q in rng.permutation(4):
        scores = [_corr(_structure(vv[q]), _structure(candidate)) for candidate in vh]
        distractors = [x for x in range(4) if x != q]
        rng.shuffle(distractors)
        order = [int(q), *distractors[:2]]
        rng.shuffle(order)
        if (
            scores[q] < params["min_alignment_correlation"]
            or scores[q] - max((scores[x] for x in distractors))
            < params["minimum_structure_gap"]
        ):
            continue
        return (
            [vv[q], *[vh[j] for j in order]],
            dict(
                query_quadrant=QUADRANTS[q],
                candidate_quadrants=[QUADRANTS[j] for j in order],
                crop_boxes_xyxy=boxes,
                view_crop_boxes_xyxy=[boxes[q], *[boxes[j] for j in order]],
                view_frame_indices=[0, 1, 1, 1],
                structure_scores=[scores[j] for j in order],
            ),
            str(order.index(int(q)) + 1),
        )
    return None


def multiview_prompt(task, operations):
    intro = "Shared log-power scale. "
    display = operations.get("display", {})
    if (
        task != "sar_cross_polarization_match"
        and "db_min" in display
        and ("db_max" in display)
    ):
        intro = f"Shared log-power scale: black {display['db_min']:.8g} dB, white {display['db_max']:.8g} dB. "
    instructions = {
        "sar_polarization_ratio": "Images 1/2 show VV/VH. Which quadrant has the largest ratio of mean linear VH power to mean linear VV power? Answer only TL, TR, BL, or BR.",
        "sar_polarization_texture": "Images 1/2 show VV/VH. Which band has greater whole-image linear-power variance divided by squared mean power? Answer only VV or VH.",
        "sar_cross_polarization_match": "Image 1 is a VV query crop; images 2–4 are VH candidates 1–3 from the same aligned scene. Which candidate matches its spatial structure? Answer only 1, 2, or 3.",
        "sar_pair_change": 'Images 1/2 show earlier/later VV. Which quadrant changes most in mean linear power (absolute dB ratio) from 1 to 2? Answer only compact JSON with "quadrant" (TL/TR/BL/BR) and "direction" (increase/decrease).',
        "sar_temporal_stability": "Images 1–4 show VV in time order. Which quadrant has the smallest dB range of mean linear power? Answer only TL, TR, BL, or BR.",
        "sar_reference_change": "Images 1/2 are unordered VV references A/B; image 3 is C. Which quadrant changes most from both agreeing references in one direction, using the smaller absolute dB ratio of mean linear powers? Answer only TL, TR, BL, or BR.",
        "sar_texture_change": "Images 1/2 are unordered VV references A/B; image 3 is C. Which quadrant has the largest absolute fractional change in linear-power variance divided by squared mean, relative to the average of the agreeing references? Answer only TL, TR, BL, or BR.",
    }
    q = operations.get("query_quadrant", "TL")
    if task == "sar_low_return_persistence":
        threshold = operations["raw_metrics"]["low_threshold_power"]
        text = f"Images 1/2 are unordered VV references A/B; image 3 is C. In quadrant {q}, is mean relative linear power below {threshold:.8g} in all three (persistent_low), or only C after decreasing from both references (newly_low)? Answer only persistent_low or newly_low."
    elif task == "sar_polarization_change":
        text = f"Images 1–3 show VV A/B/C; images 4–6 show VH A/B/C. A/B are unordered references; C is the observation. In quadrant {q}, do mean linear-power changes from both references to C have the same or opposite signs across VV/VH? Answer only same_sign or opposite_sign."
    else:
        text = instructions[task]
    return intro + text


def _build_multiview(context, task):
    params = parameters(task, context.get("options", {}))
    prepared = prepare_multiview(context, task, params)
    if prepared is None:
        return None
    powers = prepared["powers"]
    operations = dict(
        domain_task=task,
        version=1,
        parameters=params,
        frames=prepared["frames"],
        alignment=prepared["alignment"],
        units="relative_linear_power_from_native_storage",
        statistic_definition=dict(
            quadrants="equal_halves_of_aligned_common_crop",
            variance="population_ddof_0",
            cv2="variance_power / mean_power ** 2",
            db_change="10log10(mean_power_observation / mean_power_reference)",
            reference_semantics="sec1_and_sec2_unordered_no_acquisition_dates_inferred",
        ),
        temporal_reference_order="unordered_A_B_then_C"
        if context["raw_kind"] == "kurosiwo_slc"
        else "verified_acquisition_time",
        view_frame_indices=list(range(len(powers))),
        image_labels=[f["label"] for f in prepared["frames"]],
    )
    if task == "sar_cross_polarization_match":
        cropped = _crop_options(powers, params, context["rng"])
        if cropped is None:
            return None
        powers, extra, answer = cropped
        operations.update(extra)
        operations["image_labels"] = [
            "VV query",
            *[f"VH candidate {i + 1}" for i in range(3)],
        ]
    else:
        raw_metrics = multiview_metrics(task, powers, params)
        answer, query = select_multiview_answer(task, raw_metrics, params)
        if answer is None:
            return None
        operations["raw_metrics"] = raw_metrics
        if query is not None:
            operations["query_quadrant"] = query
    images, display = render_power_views(
        powers, params["image_size"], lower_percentile=0, upper_percentile=100
    )
    visible = [
        reconstruct_power_view(image, display, shape=p.shape)
        for image, p in zip(images, powers)
    ]
    operations["display"] = display
    if task == "sar_cross_polarization_match":
        scores = [_corr(_structure(visible[0]), _structure(p)) for p in visible[1:]]
        pos = int(answer) - 1
        others = [scores[i] for i in range(3) if i != pos]
        if (
            scores[pos] < params["min_alignment_correlation"]
            or scores[pos] - max(others) < params["minimum_structure_gap"]
        ):
            return None
        operations["raw_metrics"] = {
            "structure_scores": operations.pop("structure_scores")
        }
        operations["display_metrics"] = {"structure_scores": scores}
    else:
        metrics = multiview_metrics(task, visible, params)
        shown, _ = select_multiview_answer(
            task, metrics, params, operations.get("query_quadrant")
        )
        if shown != answer:
            return None
        operations["display_metrics"] = metrics
    operations["image_sha256"] = [
        hashlib.sha256(np.asarray(im).tobytes()).hexdigest() for im in images
    ]
    return dict(
        images=images,
        prompt=multiview_prompt(task, operations),
        answer=answer,
        operations=operations,
        image_sources=[None] * len(images),
        candidates=prepared["candidates"],
    )


def build_multiview(context, task):
    if task != "sar_pair_change":
        return _build_multiview(context, task)
    parameters(task, context.get("options", {}))
    require_full_valid(context)
    if context.get("raw_kind") != "terramesh_s1grd_db":
        raise ValueError("Terra temporal tasks require native TerraMesh.")
    identity = _identity(context)
    source = _source(context)
    seen = set()
    peers = []
    for peer in context.get("pool", context.get("candidate_contexts", [])):
        peer = peer.get("source", peer)
        other = _identity(peer)
        if (
            other["chip_id"] == identity["chip_id"]
            or other["chip_id"] in seen
            or other["collect_id"] != identity["collect_id"]
            or (other["split"] != identity["split"])
        ):
            continue
        seen.add(other["chip_id"])
        peers.append(peer)
    peers.sort(key=lambda s: _identity(s)["chip_id"])
    for index in context["rng"].permutation(len(peers)):
        candidate = peers[int(index)]
        result = _build_multiview(dict(context, pool=[source, candidate]), task)
        if result is not None:
            result["operations"]["pair_selection_policy"] = (
                "seeded_eligible_peers_first_observable"
            )
            return result
    return None


def register_multiview_tasks(register_task):
    for task, extras in EXTRA_OPTIONS.items():
        register_task(
            task,
            partial(build_multiview, task=task),
            min_pool_size=4
            if task == "sar_temporal_stability"
            else 2
            if task == "sar_pair_change"
            else 1,
            allowed_options=COMMON_OPTIONS + extras,
            required_capabilities=("model_image", "raw_sar"),
        )
