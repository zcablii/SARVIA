# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
from mmdet.datasets.pipelines import Resize
from mmrotate.datasets.builder import ROTATED_PIPELINES


@ROTATED_PIPELINES.register_module()
class SARResize(Resize):
    """Resize images & rotated bbox Inherit Resize pipeline class to handle
    rotated bboxes.

    Args:
        img_scale (tuple or list[tuple]): Images scales for resizing.
        multiscale_mode (str): Either "range" or "value".
        ratio_range (tuple[float]): (min_ratio, max_ratio).
    """

    def __init__(
        self,
        img_scale=None,
        multiscale_mode="range",
        ratio_range=None,
        keep_ratio=True,
        rotate_bboxes=True,
    ):
        super(SARResize, self).__init__(
            img_scale=img_scale,
            multiscale_mode=multiscale_mode,
            ratio_range=ratio_range,
            keep_ratio=keep_ratio,
        )
        self.rotate_bboxes = rotate_bboxes

    def _resize_bboxes(self, results):
        """Resize bounding boxes with ``results['scale_factor']``."""
        for key in results.get("bbox_fields", []):
            bboxes = results[key]
            orig_shape = bboxes.shape
            if self.rotate_bboxes:
                bboxes = bboxes.reshape((-1, 5))
            else:
                bboxes = bboxes.reshape((-1, 4))
            w_scale, h_scale, _, _ = results["scale_factor"]
            bboxes[:, 0] *= w_scale
            bboxes[:, 1] *= h_scale
            bboxes[:, 2:4] *= np.sqrt(w_scale * h_scale)
            results[key] = bboxes.reshape(orig_shape)
