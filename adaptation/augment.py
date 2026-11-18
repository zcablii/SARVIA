"""Joint native-window sampling with raw/display coordinates kept consistent."""

from copy import deepcopy
import hashlib
import numpy as np
from PIL import Image
from .io import digest
from .validity import is_assumed_valid, assumed_receipt


class RawWindow:
    def __init__(self, parent, box):
        self.parent = parent
        self.box = tuple(box)

    @property
    def shape(self):
        return (
            *self.parent.shape[:-2],
            self.box[3] - self.box[1],
            self.box[2] - self.box[0],
        )

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def dtype(self):
        return self.parent.dtype

    @property
    def nbytes(self):
        return int(np.prod(self.shape)) * self.dtype.itemsize

    def __array__(self, dtype=None, copy=None):
        x0, y0, x1, y1 = self.box
        array = np.asarray(self.parent)[..., y0:y1, x0:x1]
        if dtype is not None:
            array = array.astype(dtype, copy=False)
        if copy:
            array = array.copy()
        array.setflags(write=False)
        return array


def subset_receipt(parent, shape, dataset_id, modality="sar"):
    if is_assumed_valid(parent, dataset_id, modality):
        return assumed_receipt(
            shape,
            archive_sha256=parent["source_archive_sha256"],
            member_sha256=parent["source_member_sha256"],
            revision=parent["source_revision"],
            modality=modality,
        )
    if parent.get("valid_fraction") != 1.0 or not parent.get("mask_sha256"):
        raise ValueError("Windowing requires a fully admitted parent mask")
    receipt = deepcopy(parent)
    total = int(np.prod(shape))
    receipt.update(
        method="fully_valid_parent_mask_subset",
        shape=list(shape),
        valid_pixels=total,
        total_pixels=total,
        source_mask_sha256=parent["mask_sha256"],
        source_receipt_sha256=digest(parent),
        mask_sha256=hashlib.sha256(
            np.ones(shape, dtype=np.uint8).tobytes()
        ).hexdigest(),
    )
    return receipt


def native_image(dataset, chip):
    return chip["native_model_image"]


def augment(dataset, base, rng, window_size=None):
    options = dataset.recipe.get("data", {}).get("native_window_sampling", {})
    if not options.get("enabled", False) or base["dataset_id"] not in options.get(
        "datasets", ["sarlo"]
    ):
        return base
    parent = native_image(dataset, base)
    sizes = options.get("sizes", [256, 512, 1024])
    valid = [s for s in sizes if type(s) is int and 24 <= s <= min(parent.size)]
    if len(valid) != len(sizes):
        raise ValueError("Configured native window escapes source pixels")
    random_size = int(valid[int(rng.integers(len(valid)))])
    if window_size is not None and window_size not in valid:
        raise ValueError("Review window outside configured native sizes")
    size = random_size if window_size is None else window_size
    x = int(rng.integers(parent.width - size + 1))
    y = int(rng.integers(parent.height - size + 1))
    box = [x, y, x + size, y + size]
    chip = dict(base)
    chip["metadata"] = deepcopy(base["metadata"])
    md = chip["metadata"]
    display = tuple(base["model_image"].size)
    chip["raw_sar"] = chip["array"] = RawWindow(base["raw_sar"], box)
    chip["model_image"] = chip["image"] = parent.crop(box).resize(
        display, Image.Resampling.BILINEAR
    )
    md["valid_area"] = subset_receipt(
        md["valid_area"], (size, size), base["dataset_id"]
    )
    operation = dict(
        native_box_xyxy=box,
        native_parent_size=list(parent.size),
        native_window_size=size,
        display_size=list(display),
        interpolation="PIL_BILINEAR",
        same_window_for_raw_and_modalities=True,
    )
    md["spatial_view_transform"] = operation
    if base["dataset_id"] == "sarlo":
        optical = base["native_optical_image"]
        if optical.size != parent.size:
            raise ValueError("Native paired grids differ")
        chip["optical_image"] = optical.crop(box).resize(
            display, Image.Resampling.BILINEAR
        )
        md["optical_valid_area"] = subset_receipt(
            md["optical_valid_area"], (size, size), "sarlo", "optical"
        )
        binding = deepcopy(md["official_pair_assumption"])
        binding.update(spatial_view_transform=operation)
        md["official_pair_assumption"] = binding
        md["pair_geometry"]["evidence_sha256"] = md["registration"][
            "evidence_sha256"
        ] = digest(binding)
        for key in ("spacing_eff_az", "spacing_eff_rg"):
            if key in md:
                operation.setdefault("native_sampling_extent_m", {})[key] = (
                    float(md[key]) * size
                )
    elif isinstance(md.get("native_gsd_m"), dict):
        operation["native_sampling_extent_m"] = {
            k: float(v) * size for k, v in md["native_gsd_m"].items()
        }
        md["display_grid_gsd_m"] = {
            k: float(v) * size / display[1 if k == "row" else 0]
            for k, v in md["native_gsd_m"].items()
        }
    from .multimodal_tasks import pixel_hash

    chip["source_hashes"] = dict(
        base["source_hashes"],
        image=pixel_hash(chip["model_image"]),
        raw_view_transform_sha256=digest(operation),
    )
    if base["dataset_id"] == "sarlo":
        md["pair_geometry"]["evidence_sha256"] = md["registration"][
            "evidence_sha256"
        ] = digest(md["official_pair_assumption"])
        md["registration"].update(
            sar_pixel_sha256=pixel_hash(chip["model_image"]),
            optical_pixel_sha256=pixel_hash(chip["optical_image"]),
        )
    chip["rendering"] = dict(base["rendering"], size=list(display), native_window=box)
    md["rendering"] = chip["rendering"]
    return chip
