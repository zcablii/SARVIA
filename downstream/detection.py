"""Detection registries are deliberately isolated from segmentation models."""

import json
from pathlib import Path
import cv2, numpy as np
from mmdet.datasets.builder import DATASETS as DET
from mmrotate.datasets.dota import DOTADataset
from .data import CLASSES


@DET.register_module()
class M4SARDataset(DOTADataset):
    CLASSES = tuple(CLASSES["m4sar"])

    def load_annotations(self, path):
        rows = json.loads(Path(path).read_text())
        out = []
        for row in rows:
            boxes = []
            polys = []
            labels = []
            for poly, label in zip(row["polygons"], row["labels"]):
                pts = np.asarray(poly, np.float32).reshape(4, 2)
                (cx, cy), (w, h), angle = cv2.minAreaRect(pts)
                if min(w, h) <= 0:
                    raise ValueError("Degenerate M4 polygon: " + row["id"])
                angle = np.deg2rad(angle)
                if w < h:
                    w, h = h, w
                    angle += np.pi / 2
                angle = (angle + np.pi / 2) % np.pi - np.pi / 2
                boxes.append([cx, cy, w, h, angle])
                polys.append(poly)
                labels.append(label)
            row["ann"] = dict(
                bboxes=np.array(boxes, np.float32).reshape(-1, 5),
                labels=np.array(labels, np.int64),
                polygons=np.array(polys, np.float32).reshape(-1, 8),
                bboxes_ignore=np.zeros((0, 5), np.float32),
                labels_ignore=np.zeros(0, np.int64),
                polygons_ignore=np.zeros((0, 8), np.float32),
            )
            out.append(row)
        self.img_ids = [r["id"] for r in out]
        return out

    def evaluate(self, results, metric="mAP", **kwargs):
        # Native rotated polygon IoU/VOC AP, separately named from COCO HBB AP.
        from mmrotate.core import eval_rbbox_map

        kwargs.pop("classwise", None)
        kwargs.pop("proposal_nums", None)
        kwargs.pop("gpu_collect", None)
        vals = []
        for threshold in [0.5, 0.75]:
            value, _ = eval_rbbox_map(
                results,
                [self.get_ann_info(i) for i in range(len(self))],
                iou_thr=threshold,
                dataset=self.CLASSES,
                nproc=2,
                logger=kwargs.get("logger"),
            )
            vals.append(float(value))
        return dict(mAP=vals[0], rotated_AP50=vals[0], rotated_AP75=vals[1])
