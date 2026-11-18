"""Unit-aware, immutable SAR power selection and auditable shared displays."""

from __future__ import annotations
import numpy as np
from PIL import Image


def require_full_valid(context):
    receipt = context.get("metadata", {}).get("valid_area")
    raw = context.get("raw_sar")
    if not hasattr(raw, "shape") or not hasattr(raw, "ndim"):
        raw = np.asarray(raw)
    if (
        not isinstance(receipt, dict)
        or not receipt.get("method")
        or receipt.get("valid_fraction") != 1.0
        or (not isinstance(receipt.get("total_pixels"), (int, np.integer)))
        or (receipt["total_pixels"] <= 0)
        or (receipt.get("valid_pixels") != receipt["total_pixels"])
        or (raw.ndim < 2)
        or (list(raw.shape[-2:]) != receipt.get("shape"))
        or (int(np.prod(raw.shape[-2:])) != receipt["total_pixels"])
    ):
        raise ValueError(
            "Raw SAR tasks require matching evidence of 100% valid pixels."
        )
    return receipt


def selected_power(context, polarization=None, temporal=None):
    """Return relative power; never modify raw SAR or guess an unknown unit."""
    require_full_valid(context)
    raw = np.asarray(context["raw_sar"])
    kind = context.get("raw_kind")
    if not np.isfinite(raw).all():
        raise ValueError("Raw SAR must contain finite values in all bands and dates.")
    rendering = context.get("rendering", {})
    inherited_time = rendering.get("temporal", 0) if kind == "kurosiwo_slc" else 0
    index = inherited_time if temporal is None else temporal
    if isinstance(index, str) and index in ("flood", "sec1", "sec2"):
        index = ("flood", "sec1", "sec2").index(index)
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise ValueError("temporal must be an integer index.")
    pol = str(
        polarization
        if polarization is not None
        else rendering.get("polarization", "VV")
    ).upper()
    if kind in ("terramesh_s1grd_db", "kurosiwo_slc") and np.iscomplexobj(raw):
        raise ValueError("Native real-valued SAR bands cannot be complex.")
    if kind == "terramesh_s1grd_db":
        if (
            raw.ndim != 4
            or raw.shape[:2] != (1, 2)
            or index != 0
            or (pol not in ("VV", "VH"))
        ):
            raise ValueError(
                "TerraMesh requires [1,2,H,W], VV/VH, and temporal index 0."
            )
        values = raw[0, ("VV", "VH").index(pol)].astype(np.float64)
        formula = "10**(dB/10)"
    elif kind == "kurosiwo_slc":
        if (
            raw.ndim != 4
            or raw.shape[:2] != (3, 4)
            or index not in (0, 1, 2)
            or (pol not in ("VV", "VH"))
        ):
            raise ValueError(
                "KuroSiwo requires [3,4,H,W], VV/VH, and temporal index 0..2."
            )
        if np.any(raw[:, [1, 2]] <= 0):
            raise ValueError(
                "KuroSiwo amplitude must be positive; zero is native nodata."
            )
        values = raw[index, 2 if pol == "VV" else 1].astype(np.float64)
        formula = "amplitude**2"
    else:
        if (
            raw.ndim != 2
            or index != 0
            or kind not in ("complex_sar", "amplitude", "intensity", "db")
        ):
            raise ValueError(
                "Unsupported raw_kind, temporal index, or raw SAR dimensions."
            )
        actual_pol = context.get("metadata", {}).get("polarization")
        if polarization is not None and str(actual_pol).replace(":", "").upper() != pol:
            raise ValueError(
                "Requested polarization is not established by source metadata."
            )
        pol = actual_pol
        if kind == "complex_sar":
            if not np.iscomplexobj(raw):
                raise ValueError("complex_sar requires a complex array.")
            values = np.abs(raw.astype(np.complex128))
            formula = "abs(z)**2"
        else:
            if np.iscomplexobj(raw):
                raise ValueError("Scalar raw SAR units require real arrays.")
            values = raw.astype(np.float64)
            formula = {
                "amplitude": "amplitude**2",
                "intensity": "intensity",
                "db": "10**(dB/10)",
            }[kind]
        if kind in ("amplitude", "intensity") and np.any(values < 0):
            raise ValueError("Amplitude and intensity must be nonnegative.")
    with np.errstate(over="ignore", invalid="ignore"):
        power = (
            np.power(10.0, values / 10)
            if formula == "10**(dB/10)"
            else values.copy()
            if formula == "intensity"
            else np.square(values)
        )
    if (
        not np.isfinite(power).all()
        or min(power.shape) < 4
        or np.any(power < 0)
        or (power.max() <= 0)
    ):
        raise ValueError(
            "Raw SAR power must be finite, nonnegative, nonempty, and at least 4x4."
        )
    interpretation = {
        "terramesh_s1grd_db": "linear_power_from_stored_db",
        "kurosiwo_slc": "squared_uncalibrated_amplitude",
        "complex_sar": "relative_abs_squared",
    }.get(kind, "relative_power")
    return (
        power,
        dict(
            raw_kind=kind,
            formula=formula,
            polarization=pol,
            temporal_index=int(index),
            shape=list(power.shape),
            units="relative_power",
            power_interpretation=interpretation,
        ),
    )


def render_power_views(powers, image_size, lower_percentile=1, upper_percentile=99):
    """One dB scale for ALL supplied views; quantization and resizing are explicit."""
    if (
        not isinstance(image_size, int)
        or isinstance(image_size, bool)
        or image_size < 4
        or isinstance(lower_percentile, (bool, np.bool_))
        or isinstance(upper_percentile, (bool, np.bool_))
        or (not 0 <= lower_percentile < upper_percentile <= 100)
        or (not powers)
    ):
        raise ValueError("Invalid SAR view size or display percentiles.")
    arrays = [np.asarray(power, dtype=np.float64) for power in powers]
    if any(
        (
            p.ndim != 2 or not p.size or (not np.isfinite(p).all()) or np.any(p < 0)
            for p in arrays
        )
    ):
        raise ValueError("Power views must be finite, nonnegative 2D arrays.")
    peak = max((float(p.max()) for p in arrays))
    floor = max(peak * 1e-12, np.finfo(np.float64).tiny)
    dbs = [10 * np.log10(np.maximum(p, floor)) for p in arrays]
    lo, hi = np.percentile(
        np.concatenate([d.ravel() for d in dbs]), [lower_percentile, upper_percentile]
    )
    if hi - lo < 1e-10:
        hi = lo + 1.0
    images = []
    for db in dbs:
        gray = np.round(np.clip((db - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
        im = Image.fromarray(gray).resize(
            (image_size, image_size), Image.Resampling.BILINEAR
        )
        images.append(im.convert("RGB"))
    return (
        images,
        dict(
            db_min=float(lo),
            db_max=float(hi),
            power_floor=floor,
            lower_percentile=float(lower_percentile),
            upper_percentile=float(upper_percentile),
            source_shapes=[list(p.shape) for p in arrays],
            image_size=image_size,
            mapping="gray=round(255*clip((10log10(max(I,floor))-db_min)/(db_max-db_min),0,1))",
            resize="bilinear_gray_uint8",
            shared_scale=True,
        ),
    )


def reconstruct_power_view(image, display_metadata, shape=None):
    """Decode the actual saved pixels, then resize decoded power to its source grid."""
    gray = np.asarray(image.convert("L"), dtype=np.float64) / 255
    power = np.power(
        10.0,
        (
            display_metadata["db_min"]
            + gray * (display_metadata["db_max"] - display_metadata["db_min"])
        )
        / 10,
    )
    if shape is not None and tuple(shape) != power.shape:
        power = np.asarray(
            Image.fromarray(power.astype(np.float32)).resize(
                (int(shape[1]), int(shape[0])), Image.Resampling.BILINEAR
            ),
            dtype=np.float64,
        )
    return power


def decisive_argmax(scores, minimum_gap=0.05):
    """Reject ties, nonfinite values, and small relative winner margins."""
    if not np.isfinite(minimum_gap) or not 0 <= minimum_gap < 1:
        raise ValueError("minimum_gap must be in [0,1).")
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not values.size or (not np.isfinite(values).all()):
        return None
    order = np.argsort(values)
    first = float(values[order[-1]])
    second = float(values[order[-2]]) if len(values) > 1 else 0.0
    if first <= 0 or first - second <= max(abs(first), abs(second)) * max(
        minimum_gap, 1e-12
    ):
        return None
    return int(order[-1])
