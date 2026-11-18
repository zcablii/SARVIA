"""Bridge the pinned OpenMMLab runner to the supported PyTorch runtime."""


def configure_runtime():
    import torch
    import mmcv.parallel._functions as parallel

    if int(torch.__version__.split(".")[0]) >= 2:
        from torch.nn.parallel._functions import _get_stream

        def stream(device):
            if isinstance(device, int):
                device = (
                    torch.device("cpu") if device < 0 else torch.device("cuda", device)
                )
            return _get_stream(device)

        parallel._get_stream = stream

    # Native training checkpoints contain optimizer and framework metadata.
    # Public evaluation weights use safetensors; this loader is for explicitly
    # selected local native checkpoints, including the trainer's own output.
    from pathlib import Path
    from mmcv.runner.checkpoint import CheckpointLoader

    def local_checkpoint(filename, map_location="cpu"):
        if not Path(filename).is_file():
            raise FileNotFoundError(filename)
        return torch.load(filename, map_location=map_location, weights_only=False)

    CheckpointLoader.register_scheme(prefixes="", loader=local_checkpoint, force=True)


def configure_rotated_runtime():
    """Keep rotated NMS class indices on the same device as the boxes."""
    import mmrotate.core
    import mmrotate.core.post_processing
    import mmrotate.core.post_processing.bbox_nms_rotated as nms_module
    import mmrotate.models.roi_heads.bbox_heads.rotated_bbox_head as head_module
    from .nms import multiclass_nms_rotated

    for module in (
        mmrotate.core,
        mmrotate.core.post_processing,
        nms_module,
        head_module,
    ):
        module.multiclass_nms_rotated = multiclass_nms_rotated
