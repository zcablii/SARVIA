"""OpenMMLab training and evaluation for the published SARVIA recipes."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from mmcv import Config
from mmcv.runner import init_dist, load_checkpoint, wrap_fp16_model

from . import datasets, optimizer
from .data import dump
from .evaluation import attach_final_validation_report
from .train import framework_config
from sarvia.models.adapter import SARVIAAdapter


def main():
    from .runtime import configure_runtime

    configure_runtime()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--mode", choices=("train", "evaluate", "smoke"), default="train"
    )
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    cfg = Config(framework_config(json.loads(Path(args.config).read_text())))
    out = Path(cfg.work_dir)
    segmentation = cfg.task in ("whu", "airpol", "earthmap")
    if segmentation:
        from mmseg.apis import (
            train_segmentor as train_model,
            set_random_seed,
            multi_gpu_test,
            single_gpu_test,
        )
        from mmseg.datasets import build_dataset, build_dataloader
        from mmseg.models import build_segmentor as build_model
        from mmseg.models.builder import BACKBONES
        from mmseg.utils import setup_multi_processes, build_dp, build_ddp
    else:
        from mmdet.apis import (
            train_detector as train_model,
            set_random_seed,
            multi_gpu_test,
            single_gpu_test,
        )
        from mmdet.datasets import build_dataset, build_dataloader
        from mmdet.models import build_detector as build_model
        from mmdet.models.builder import BACKBONES
        from mmdet.utils import setup_multi_processes, build_dp, build_ddp

        if cfg.task in ("rsar", "m4sar"):
            import mmrotate.models
            from . import detection, rsar, fpn, pipelines
            from .runtime import configure_rotated_runtime

            configure_rotated_runtime()
    BACKBONES.register_module(module=SARVIAAdapter, force=True)
    setup_multi_processes(cfg)
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        init_dist("pytorch", **cfg.dist_params)
    rank = dist.get_rank() if distributed else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    set_random_seed(cfg.seed, deterministic=False)
    model = build_model(cfg.model)
    model.init_weights()
    if cfg.data.workers_per_gpu == 0:
        cfg.data.train_dataloader = dict(
            cfg.data.get("train_dataloader", {}), persistent_workers=False
        )
    train_data = build_dataset(cfg.data.train)
    model.CLASSES = train_data.CLASSES
    metadata = dict(CLASSES=train_data.CLASSES, config=cfg.pretty_text)
    if segmentation:
        metadata["PALETTE"] = train_data.PALETTE
    if rank == 0:
        dump(out / "initialization.json", model.backbone.pretrained_receipt)
    if args.mode in ("train", "smoke"):
        if args.mode == "smoke":
            cfg.runner = dict(type="IterBasedRunner", max_iters=4)
            cfg.lr_config.by_epoch = False
            cfg.lr_config.warmup_iters = 1
            if cfg.lr_config.policy == "step":
                cfg.lr_config.step = [3]
            cfg.checkpoint_config = dict(interval=4, by_epoch=False)
            cfg.log_config.interval = 1
            # A bounded training smoke does not report a benchmark metric.
            cfg.evaluation.interval = 1000000
            cfg.evaluation.by_epoch = False
        else:
            attach_final_validation_report(cfg, cfg.task)
        cfg.checkpoint_config.meta = metadata
        train_model(
            model,
            [train_data],
            cfg,
            distributed=distributed,
            validate=args.mode != "smoke",
            timestamp="train",
            meta=metadata,
        )
        if args.mode == "smoke":
            load_checkpoint(
                model, str(out / "iter_4.pth"), map_location="cpu", strict=True
            )
            if rank == 0:
                dump(
                    out / "smoke.json",
                    dict(updates=4, strict_checkpoint_reload=True, benchmark=False),
                )
    else:
        if not args.checkpoint:
            raise ValueError("Evaluation requires --checkpoint")
        test = build_dataset(cfg.data.val)
        loader = build_dataloader(
            test,
            samples_per_gpu=1,
            workers_per_gpu=cfg.data.workers_per_gpu,
            num_gpus=1,
            dist=distributed,
            shuffle=False,
        )
        if cfg.get("fp16"):
            wrap_fp16_model(model)
        if str(args.checkpoint).endswith(".safetensors"):
            from safetensors.torch import load_file

            model.load_state_dict(load_file(args.checkpoint), strict=True)
        else:
            load_checkpoint(model, args.checkpoint, map_location="cpu", strict=True)
        if distributed:
            model = build_ddp(
                model, "cuda", device_ids=[local_rank], broadcast_buffers=False
            )
            results = multi_gpu_test(
                model,
                loader,
                tmpdir=str(out / ".evaluation"),
                **({"pre_eval": True} if segmentation else {}),
            )
        else:
            model = build_dp(model, "cuda", device_ids=[0])
            results = single_gpu_test(
                model, loader, **({"pre_eval": True} if segmentation else {})
            )
        if rank == 0:
            metrics = test.evaluate(
                results,
                metric="mIoU"
                if segmentation
                else "bbox"
                if cfg.task == "sardet"
                else "mAP",
            )
            dump(
                out / "evaluation.json",
                dict(
                    metrics=metrics,
                    samples=len(test),
                    split=cfg.monitor_split,
                    checkpoint_selection="provided",
                ),
            )
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
