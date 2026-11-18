"""Offline contracts for the existing task builders and free-generation scorer.

These descriptions freeze definitions, not data eligibility. They import only
the standard library and never load a source, generate a question, register a
plugin, or assert that a real optical pair has passed admission.
"""

from __future__ import annotations
from copy import deepcopy
import math

CONTRACT_VERSION = 1
QUADRANTS = ["TL", "TR", "BL", "BR"]
POWER_KINDS = [
    "complex_sar",
    "amplitude",
    "intensity",
    "db",
    "terramesh_s1grd_db",
    "kurosiwo_slc",
]
SPATIAL_EXTRA = {
    "sar_local_heterogeneity": (),
    "sar_scattering_concentration": ("top_fraction",),
    "sar_persistent_edges": ("scales", "alignment_cosine", "gradient_floor"),
    "sar_texture_direction": ("smooth_window", "min_coherence", "max_angle_error_deg"),
    "sar_bright_cluster": (
        "smooth_window",
        "background_window",
        "bright_ratio",
        "min_area",
    ),
    "sar_low_return_shape": (
        "smooth_window",
        "low_ratio",
        "min_area",
        "elongated_ratio",
        "compact_ratio",
    ),
    "sar_region_extent": ("smooth_window", "bright_ratio", "min_area", "axis"),
}
MULTIVIEW_EXTRA = {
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
SPATIAL_DEFAULTS = dict(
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
SPATIAL_BUILDERS = (
    "sarpre_patch_order",
    "sarpre_crop_match",
    "sarpre_grounding",
    "sarpre_missing_region",
    "sarpre_reference_flip",
)
PAIR_BUILDERS = (
    "sarpre_pair_retrieval",
    "sarpre_optical_sar_query",
    "sarpre_relative_shift",
    "sarpre_multiscale_match",
)
INTERLEAVED_BUILDERS = (
    "sarpre_polygon_grounding",
    "sarpre_mixed_crop_match",
    "sarpre_interleaved_correspondence",
    "sarpre_crossmodal_region_query",
)
EXTRA_OPTIONS = {}
ALLOWED_OPTIONS = {
    **EXTRA_OPTIONS,
    "reference_patch_order": (),
    "reference_patch_order_9": (),
    "crop_match": ("crop_fraction", "candidates"),
    "flipped_patch_recognition": (),
    "cropped_patch_inpainting": ("max_attempts",),
    "sar_quadrant_mean": ("tie_margin",),
    "polygon_crop_grounding": (
        "min_crop_fraction",
        "max_crop_fraction",
        "min_vertices",
        "max_vertices",
        "min_texture_std",
        "min_visible_texture_std",
        "min_match_rmse",
        "min_mask_fraction",
        "max_attempts",
    ),
    **{
        name: (
            "minimum_gap",
            "lower_percentile",
            "upper_percentile",
            "polarization",
            "temporal",
        )
        + extra
        for name, extra in SPATIAL_EXTRA.items()
    },
    **{
        name: ("minimum_gap", "image_size", "max_shift", "min_alignment_correlation")
        + extra
        for name, extra in MULTIVIEW_EXTRA.items()
    },
    **{name: tuple(SPATIAL_DEFAULTS) for name in SPATIAL_BUILDERS},
    "sarpre_pair_retrieval": ("direction", "crop_fraction"),
    "sarpre_optical_sar_query": ("statistic", "minimum_gap"),
    "sarpre_relative_shift": ("direction", "step_pixels"),
    "sarpre_multiscale_match": ("modality", "scale"),
    "sarpre_polygon_grounding": ("direction",),
    "sarpre_mixed_crop_match": ("query_modality", "shape"),
    "sarpre_interleaved_correspondence": ("shape",),
    "sarpre_crossmodal_region_query": ("direction", "statistic", "minimum_gap"),
}


def _metrics(builder, options):
    if builder in (
        "reference_patch_order",
        "reference_patch_order_9",
        "sarpre_patch_order",
    ):
        return ["accuracy", "position_accuracy"]
    if builder == "polygon_crop_grounding" or (
        builder == "sarpre_grounding" and options.get("output", "coarse") == "box"
    ):
        return ["accuracy", "bbox_iou", "exact_match"]
    return ["accuracy"]


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


def validate_spec(spec):
    """Reject unknown definitions, options and unavailable scorer metric names.

    This validates definition-level fields and image-independent option constraints.
    Dataset-dependent parameter and eligibility checks still belong to the builder.
    """
    if (
        not isinstance(spec, dict)
        or not isinstance(spec.get("name"), str)
        or (not spec["name"])
    ):
        raise ValueError("Task spec requires a nonempty name")
    builder = spec.get("builder", spec["name"])
    if not isinstance(builder, str) or builder not in ALLOWED_OPTIONS:
        raise ValueError(f"Unknown task builder: {builder!r}")
    options = spec.get("options", {})
    if not isinstance(options, dict) or set(options) - set(ALLOWED_OPTIONS[builder]):
        raise ValueError(f"Unknown or invalid task options for {builder}")
    if spec.get("score_metric", "accuracy") not in _metrics(builder, options):
        raise ValueError(
            f"Unsupported score_metric for {builder}: {spec.get('score_metric')!r}"
        )
    for key, default in [("weight", 1.0), ("baseline", 0.0)]:
        value = spec.get(key, default)
        _number(value, key)
        if (
            key == "weight"
            and value <= 0
            or (key == "baseline" and (not 0 <= value < 1))
        ):
            raise ValueError(f"Invalid {key}: {value}")
    if spec.get("baseline_mode", "fixed") not in ("fixed", "train_majority"):
        raise ValueError("baseline_mode must be fixed or train_majority")
    if "family" in spec and (not isinstance(spec["family"], str) or not spec["family"]):
        raise ValueError("family must be a nonempty string")
    if "difficulty" in spec and (
        type(spec["difficulty"]) not in (str, int, float)
        or (
            isinstance(spec["difficulty"], (int, float))
            and (not math.isfinite(spec["difficulty"]))
        )
    ):
        raise ValueError("difficulty must be a finite number or string")
    for key, value in options.items():
        if isinstance(value, float) and (not math.isfinite(value)):
            raise ValueError(f"{key} must be finite")
    if builder in SPATIAL_BUILDERS:
        p = dict(SPATIAL_DEFAULTS, **options)
        if type(p["grid"]) is not int or p["grid"] not in (2, 3):
            raise ValueError("grid must be 2 or 3")
        for key, choices in dict(
            mode=("reference", "anchor", "no_reference"),
            modality=("sar", "optical", "mixed"),
            reference_modality=("sar", "optical"),
            direction=("sar_to_optical", "optical_to_sar", "sar_to_sar"),
            output=("coarse", "box"),
        ).items():
            if p[key] not in choices:
                raise ValueError(f"Invalid {key}")
        if (
            builder not in ("sarpre_patch_order", "sarpre_reference_flip")
            and p["direction"] == "sar_to_sar"
        ):
            raise ValueError(
                "sar_to_sar is supported only by reference_flip among directional tasks"
            )
        for key in (
            "crop_fraction",
            "minimum_seam_gap",
            "minimum_texture_std",
            "max_registration_error_pixels",
        ):
            _number(p[key], key)
        if not 0.25 <= p["crop_fraction"] <= 0.75 or not 0 < p["minimum_seam_gap"] < 1:
            raise ValueError("Invalid crop_fraction or minimum_seam_gap")
        if (
            not 0 <= p["minimum_texture_std"] <= 64
            or not 0 <= p["max_registration_error_pixels"] <= 2
        ):
            raise ValueError("Invalid texture or registration threshold")
    if builder in PAIR_BUILDERS:
        if options.get("direction", "sar_to_optical") not in (
            "sar_to_optical",
            "optical_to_sar",
        ):
            raise ValueError("Invalid paired direction")
        if not 0.25 <= options.get("crop_fraction", 0.5) <= 1.0:
            raise ValueError("Invalid paired crop fraction")
        if options.get("statistic", "mean_power") not in (
            "mean_power",
            "heterogeneity",
            "concentration",
        ):
            raise ValueError("Invalid SAR property")
        if not 0 < options.get("minimum_gap", 0.03) < 1:
            raise ValueError("Invalid raw property gap")
        step = options.get("step_pixels", 16)
        if type(step) is not int or not 1 <= step <= 64:
            raise ValueError("Invalid synthetic shift")
        if options.get("modality", "sar") not in ("sar", "optical") or options.get(
            "scale", 0.5
        ) not in (0.5, 1.5):
            raise ValueError("Invalid scale match")
    if builder in INTERLEAVED_BUILDERS:
        if options.get("direction", "sar_to_optical") not in (
            "sar_to_optical",
            "optical_to_sar",
        ):
            raise ValueError("Invalid interleaved direction")
        if options.get("query_modality", "sar") not in ("sar", "optical"):
            raise ValueError("Invalid query modality")
        if options.get("shape", "rectangle") not in ("rectangle", "polygon"):
            raise ValueError("Invalid query shape")
        if options.get("statistic", "mean_brightness") not in (
            "mean_brightness",
            "contrast",
        ):
            raise ValueError("Invalid display statistic")
        _number(options.get("minimum_gap", 0.03), "minimum_gap")
        if not 0 < options.get("minimum_gap", 0.03) < 1:
            raise ValueError("Invalid display statistic gap")
    if builder == "crop_match":
        _number(options.get("crop_fraction", 0.5), "crop_fraction")
        if (
            not 0.1 <= options.get("crop_fraction", 0.5) <= 0.8
            or options.get("candidates", 3) != 3
        ):
            raise ValueError(
                "crop_match requires 3 candidates and crop_fraction in [.1,.8]"
            )
    if builder == "cropped_patch_inpainting":
        attempts = options.get("max_attempts", 32)
        if type(attempts) is not int or not 1 <= attempts <= 128:
            raise ValueError("max_attempts must be an integer in [1,128]")
