"""Opt-in real SAR/optical interleaving, bound to the existing pair policy.

All labels are spatial identities or explicitly named display statistics. No
cross-sensor pixel similarity is used as a registration measurement.
"""

import hashlib
import json
import numpy as np
from PIL import Image, ImageDraw
from adaptation.multimodal_tasks import (
    _geometry,
    _image,
    _result,
    _safe_boxes,
    _visible,
    validate_pair,
)

BUILDERS = (
    "sarpre_polygon_grounding",
    "sarpre_mixed_crop_match",
    "sarpre_interleaved_correspondence",
    "sarpre_crossmodal_region_query",
)


def _options(context, builder):
    from adaptation.schema import validate_spec

    supplied = {k: v for k, v in context.get("options", {}).items() if k != "name"}
    validate_spec(dict(name=builder, builder=builder, options=supplied))
    return (
        dict(
            direction="sar_to_optical",
            query_modality="sar",
            shape="rectangle",
            statistic="mean_brightness",
            minimum_gap=0.03,
        )
        | supplied
    )


def _views(context):
    pair = validate_pair(context)
    return ({m: _image(context, m) for m in ("sar", "optical")}, pair)


def _mask(size, shape, rng):
    w, h = size
    if shape == "rectangle":
        return (np.ones((h, w), dtype=bool), [])
    x0, y0 = (int(rng.integers(max(1, w // 4))), int(rng.integers(max(1, h // 4))))
    x1, y1 = (
        w - 1 - int(rng.integers(max(1, w // 4))),
        h - 1 - int(rng.integers(max(1, h // 4))),
    )
    points = [[x0, 0], [w - 1, y0], [x1, h - 1], [0, y1]]
    canvas = Image.new("L", size)
    ImageDraw.Draw(canvas).polygon([tuple(p) for p in points], fill=255)
    return (np.asarray(canvas) != 0, points)


def _cutout(view, box, shape, rng):
    crop = view.crop(box)
    mask, points = _mask(crop.size, shape, rng)
    if float(np.asarray(crop.convert("L"), float)[mask].std()) < 2.0:
        return None
    pixels = np.asarray(crop).copy()
    pixels[~mask] = 0
    return (
        Image.fromarray(pixels),
        dict(
            box_xyxy=list(box),
            shape=shape,
            local_vertices_xy=points,
            mask_sha256=hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest(),
        ),
    )


def _subbox(box, rng, fraction=0.6):
    x0, y0, x1, y1 = box
    w, h = (max(8, int((x1 - x0) * fraction)), max(8, int((y1 - y0) * fraction)))
    x, y = (int(rng.integers(x0, x1 - w + 1)), int(rng.integers(y0, y1 - h + 1)))
    return [x, y, x + w, y + h]


def _balanced_modalities(rng):
    return [str(m) for m in rng.permutation(["sar", "sar", "optical", "optical"])]


def polygon_grounding(context):
    from adaptation.grounding_tasks import polygon_crop_grounding, _match_receipt

    p = _options(context, BUILDERS[0])
    views, pair = _views(context)
    q, r = p["direction"].split("_to_")
    generated = polygon_crop_grounding(views[q], context["rng"])
    if generated is None:
        return None
    geometry = generated["operations"]
    box = geometry["crop_box_xyxy"]
    mask = np.zeros((box[3] - box[1], box[2] - box[0]), dtype=np.uint8)
    start = 0
    for i, length in enumerate(geometry["mask_rle"]):
        mask.ravel()[start : start + length] = i % 2
        start += length
    target_crop = np.asarray(views[r].convert("L"))[box[1] : box[3], box[0] : box[2]]
    if float(target_crop[mask.astype(bool)].std()) < 8.0:
        return None
    target_matching = _match_receipt(np.asarray(views[r]), mask.astype(bool), box[:2])
    if target_matching["closest_alternative_rmse"] < 0.03:
        return None
    return _result(
        context,
        BUILDERS[0],
        [views[r], generated["images"][1]],
        f'Image 1 is a full {r} reference. Image 2 is an unrotated polygon cutout from the paired {q} view, with black padding outside the polygon. Locate its corresponding geographic region in image 1. Return the tight axis-aligned box of the polygon on the paired grid, with integer coordinates normalized to 0-1000: [{{"bbox_2d":[left,top,right,bottom],"label":"query"}}]. Output only this JSON list.',
        generated["answer"],
        dict(
            parameters=p,
            pair_evidence=pair,
            query_modality=q,
            reference_modality=r,
            polygon=geometry,
            target_within_modality_matching=target_matching,
            measured_registration_error_pixels=pair["measured_error_pixels"],
        ),
    )


def mixed_crop_match(context):
    p = _options(context, BUILDERS[1])
    views, pair = _views(context)
    rng = context["rng"]
    boxes = _safe_boxes(views["sar"], 2, pair["guard_pixels"])
    if len(boxes) != 4:
        return None
    modalities = _balanced_modalities(rng)
    positive = int(rng.integers(4))
    candidate_order = rng.permutation(4).tolist()
    query_box = _subbox(boxes[positive], rng)
    query = _cutout(views[p["query_modality"]], query_box, p["shape"], rng)
    candidates = [views[modalities[i]].crop(boxes[i]) for i in candidate_order]
    if query is None or not all(
        (_visible([v.crop(b) for b in boxes], 2.0) for v in views.values())
    ):
        return None
    answer = str(candidate_order.index(positive) + 1)
    return _result(
        context,
        BUILDERS[1],
        [query[0], *candidates],
        f"Image 1 is a {p['query_modality']} {p['shape']} crop. Images 2-5 are candidate regions 1-4 mixing SAR and optical views. Which candidate contains the same geographic region? The matching candidate may use either modality. Black padding is outside the query polygon. Return only 1, 2, 3, or 4.",
        answer,
        dict(
            parameters=p,
            pair_evidence=pair,
            query=query[1],
            query_modality=p["query_modality"],
            candidate_boxes_xyxy=[boxes[i] for i in candidate_order],
            candidate_modalities=[modalities[i] for i in candidate_order],
        ),
    )


def interleaved_correspondence(context):
    p = _options(context, BUILDERS[2])
    views, pair = _views(context)
    rng = context["rng"]
    boxes = _safe_boxes(views["sar"], 2, pair["guard_pixels"])
    if len(boxes) != 4 or not all(
        (_visible([v.crop(b) for b in boxes], 2.0) for v in views.values())
    ):
        return None
    modalities = _balanced_modalities(rng)
    query_order, candidate_order = (
        rng.permutation(4).tolist(),
        rng.permutation(4).tolist(),
    )
    queries = [
        _cutout(views[modalities[i]], _subbox(boxes[i], rng), p["shape"], rng)
        for i in query_order
    ]
    if any((q is None for q in queries)):
        return None
    opposite = {"sar": "optical", "optical": "sar"}
    candidate_modalities = [opposite[modalities[i]] for i in candidate_order]
    candidates = [
        views[m].crop(boxes[i]) for m, i in zip(candidate_modalities, candidate_order)
    ]
    answer = json.dumps([candidate_order.index(i) + 1 for i in query_order])
    return _result(
        context,
        BUILDERS[2],
        [*[q[0] for q in queries], *candidates],
        "Images 1-4 are query regions 1-4 mixing SAR and optical. Images 5-8 are candidate regions 1-4, also mixing SAR and optical. Match every query to the candidate containing the same geographic region in the OTHER modality. Each candidate is used once. Queries can be smaller than their candidate regions; black polygon padding is not scene content. Return only a JSON list of four candidate indices in query order.",
        answer,
        dict(
            parameters=p,
            pair_evidence=pair,
            queries=[q[1] for q in queries],
            query_modalities=[modalities[i] for i in query_order],
            candidate_boxes_xyxy=[boxes[i] for i in candidate_order],
            candidate_modalities=candidate_modalities,
        ),
    )


def region_query(context):
    p = _options(context, BUILDERS[3])
    views, pair = _views(context)
    rng = context["rng"]
    q, r = p["direction"].split("_to_")
    _, boxes = _geometry(views[r], 2)
    if not all((_visible([v.crop(b) for b in boxes], 2.0) for v in views.values())):
        return None
    arrays = [np.asarray(views[r].crop(b).convert("L"), dtype=float) for b in boxes]
    scores = [
        float(a.mean() if p["statistic"] == "mean_brightness" else a.std())
        for a in arrays
    ]
    gap = float(np.min(np.diff(np.sort(scores))) / max(max(scores), 1e-12))
    if gap < p["minimum_gap"]:
        return None
    chosen = int(rng.integers(4))
    box = _subbox(boxes[chosen], rng)
    query = _cutout(views[q], box, "rectangle", rng)
    if query is None:
        return None
    answer = str(int(np.flatnonzero(np.argsort(scores) == chosen)[0]) + 1)
    description = (
        "mean grayscale display brightness"
        if p["statistic"] == "mean_brightness"
        else "grayscale display contrast (pixel standard deviation)"
    )
    return _result(
        context,
        BUILDERS[3],
        [views[r], query[0]],
        f"Image 1 is the full {r} reference; image 2 is a crop from the paired {q} view. Locate the reference quadrant containing the query region. Rank that WHOLE quadrant among the four equal reference quadrants by {description}, using only image 1 for the statistic. Return only 1 (lowest), 2, 3, or 4 (highest). These are display-pixel statistics.",
        answer,
        dict(
            parameters=p,
            pair_evidence=pair,
            query=query[1],
            query_modality=q,
            reference_modality=r,
            reference_boxes_xyxy=boxes,
            display_scores=scores,
            relative_gap=gap,
            statistic_units="PIL_RGB_to_L_uint8_display_pixels",
            physical_backscatter_claims=False,
        ),
    )


FUNCTIONS = dict(
    zip(
        BUILDERS,
        (polygon_grounding, mixed_crop_match, interleaved_correspondence, region_query),
    )
)


def default_task_specs():
    result = []

    def add(builder, suffix, family, options, baseline):
        result.append(
            dict(
                name=builder + "_" + suffix,
                builder=builder,
                family=family,
                difficulty="interleaved",
                weight=1.0,
                baseline=baseline,
                score_metric="accuracy",
                options=options,
            )
        )

    for direction in ("sar_to_optical", "optical_to_sar"):
        add(
            BUILDERS[0],
            direction,
            "crossmodal_grounding",
            dict(direction=direction),
            0.0,
        )
        for statistic in ("mean_brightness", "contrast"):
            add(
                BUILDERS[3],
                direction + "_" + statistic,
                "crossmodal_display_property",
                dict(direction=direction, statistic=statistic, minimum_gap=0.03),
                0.25,
            )
    for shape in ("rectangle", "polygon"):
        for modality in ("sar", "optical"):
            add(
                BUILDERS[1],
                modality + "_" + shape,
                "crossmodal_match",
                dict(query_modality=modality, shape=shape),
                0.25,
            )
        add(BUILDERS[2], shape, "crossmodal_match", dict(shape=shape), 0.25)
    return result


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
            )
