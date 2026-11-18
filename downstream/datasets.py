"""Dataset-specific input/label handling; native framework evaluation."""

import json
from functools import lru_cache
from pathlib import Path
import cv2, numpy as np
from PIL import Image
from mmseg.datasets import CustomDataset
from mmseg.datasets.builder import DATASETS as SEG, PIPELINES


@lru_cache(maxsize=8)
def mapped(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def array(path, window=None):
    if str(path).endswith(".npy"):
        a = mapped(str(path))
        x, y, w, h = window
        return np.array(a[y : y + h, x : x + w])
    with Image.open(path) as im:
        return np.array(im)


def target(row, task):
    a = array(row["ann"], row.get("window"))
    if task == "earthmap":
        assert set(np.unique(a)) <= set(range(9)) | {255}
        b = np.full(a.shape, 255, np.uint8)
        valid = (a >= 1) & (a <= 8)
        b[valid] = a[valid] - 1
        return b
    n = 6 if task == "airpol" else 7
    if a.ndim != 2 or not set(np.unique(a)) <= set(range(n)) | {255}:
        raise ValueError("Unexpected segmentation label encoding")
    return a


@PIPELINES.register_module()
class LoadSARImage:
    def __init__(self, task):
        self.task = task

    def __call__(self, r):
        row = r["img_info"]
        a = array(row["filename"], row.get("window"))
        if self.task == "airpol":
            p = Path(row["filename"])
            a = np.stack(
                [
                    a,
                    array(p.parent.parent / "hv" / p.name.replace("_hh_", "_hv_")),
                    array(p.parent.parent / "vv" / p.name.replace("_hh_", "_vv_")),
                ],
                -1,
            )
        elif a.ndim == 2:
            a = np.repeat(a[..., None], 3, -1)
        assert a.ndim == 3 and a.shape[2] == 3 and np.isfinite(a).all()
        r.update(
            filename=row["filename"],
            ori_filename=row["id"] + ".tif",
            img=a,
            img_shape=a.shape,
            ori_shape=a.shape,
            pad_shape=a.shape,
            scale_factor=1.0,
            img_norm_cfg=dict(mean=np.zeros(3), std=np.ones(3), to_rgb=False),
        )
        return r


@PIPELINES.register_module()
class LoadSARAnnotations:
    def __init__(self, task):
        self.task = task

    def __call__(self, r):
        r["gt_semantic_seg"] = target(r["img_info"], self.task)
        r["seg_fields"].append("gt_semantic_seg")
        return r


@SEG.register_module()
class SARSegDataset(CustomDataset):
    def __init__(self, manifest, task, **kwargs):
        self.manifest = manifest
        self.task = task
        super().__init__(img_dir="", ann_dir="", reduce_zero_label=False, **kwargs)

    def load_annotations(self, *args, **kwargs):
        return json.loads(Path(self.manifest).read_text())

    def get_gt_seg_map_by_idx(self, index):
        return target(self.img_infos[index], self.task)

    def get_gt_seg_maps(self, efficient_test=False):
        for row in self.img_infos:
            yield target(row, self.task)

    def format_results(self, results, imgfile_prefix, indices=None, **kwargs):
        if self.task != "earthmap":
            raise ValueError("Only EarthMap uses TIFF prediction export")
        directory = Path(imgfile_prefix)
        directory.mkdir(parents=True, exist_ok=True)
        files = []
        for pred, index in zip(results, indices):
            row = self.img_infos[index]
            path = directory / (row["id"] + ".tif")
            if not set(np.unique(pred)) <= set(range(8)):
                raise ValueError("Invalid predicted class ID")
            with Image.open(row["filename"]) as src:
                if pred.shape != (src.height, src.width):
                    raise ValueError(
                        "Prediction must preserve original raster dimensions"
                    )
                tags = {
                    k: src.tag_v2[k]
                    for k in [33550, 33922, 34264, 34735, 34736, 34737, 42112]
                    if k in src.tag_v2
                }
                Image.fromarray((pred + 1).astype(np.uint8)).save(
                    path, compression="tiff_lzw", tiffinfo=tags
                )
            files.append(str(path))
        return files

    def evaluate(self, results, **kwargs):
        values = super().evaluate(results, **kwargs)
        if results and isinstance(results[0], tuple):
            inter, union, pred, gt = [
                sum((v[i] for v in results)).double().numpy() for i in range(4)
            ]
            total = gt.sum()
            po = inter.sum() / max(total, 1)
            pe = (pred * gt).sum() / max(total**2, 1)
            values.update(OA=float(po), Kappa=float((po - pe) / max(1 - pe, 1e-12)))
        return values
