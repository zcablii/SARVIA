"""Launch loss-adaptive SAR pretraining with a fixed global batch."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml


def batch_settings(model_size, memory_gib, world, global_batch=128, micro_batch=None):
    if micro_batch is None:
        micro_batch = (
            (4 if model_size < 1 else 2 if model_size <= 2 else 1)
            if memory_gib >= 40
            else 1
        )
    if micro_batch < 1 or global_batch % (micro_batch * world):
        raise ValueError(
            "Global batch must be divisible by per-device batch times GPU count"
        )
    return dict(
        per_device_train_batch_size=micro_batch,
        gradient_accumulation_steps=global_batch // (micro_batch * world),
        gradient_checkpointing=model_size >= 4 and memory_gib < 40,
    )


def gpu_memory(devices):
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    values = {
        i.strip(): float(n) / 1024
        for i, n in (line.split(",") for line in result.stdout.splitlines())
    }
    return min(values[d] for d in devices)


def validate_resume_checkpoint(output, checkpoint):
    output, checkpoint = Path(output).resolve(), Path(checkpoint).resolve()
    if checkpoint.parent != output:
        raise ValueError("Resume checkpoint must belong to this output directory")
    for name in (
        "optimizer.pt",
        "scheduler.pt",
        "trainer_state.json",
        "adaptive_sampling.json",
    ):
        if not (checkpoint / name).is_file():
            raise FileNotFoundError(checkpoint / name)
    step = json.loads((checkpoint / "trainer_state.json").read_text())["global_step"]
    if checkpoint.name != f"checkpoint-{step}":
        raise ValueError("Checkpoint directory and saved optimizer step disagree")
    for later in output.glob("checkpoint-*/trainer_state.json"):
        if json.loads(later.read_text())["global_step"] > step:
            raise ValueError(
                "A later checkpoint already exists; resume the latest checkpoint to avoid overwriting it"
            )
    return step


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--optical", type=Path, required=True)
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--model", help="Optional local copy of the base multimodal model")
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--micro-batch", type=int)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    devices = args.gpus.split(",")
    if (
        not devices
        or len(set(devices)) != len(devices)
        or any(not d.isdigit() for d in devices)
    ):
        raise ValueError("Provide unique numeric GPU IDs")
    cfg = yaml.safe_load(args.config.read_text())
    cfg["swift"].update(
        batch_settings(
            cfg["model_size"],
            gpu_memory(devices),
            len(devices),
            cfg["global_batch_size"],
            args.micro_batch,
        )
    )
    if args.model:
        cfg["swift"]["model"] = args.model
    data, optical = args.data.resolve(), args.optical.resolve()
    from .dataset import ReleaseDataset
    from .panels import ValidationPanel

    train = ReleaseDataset(
        data,
        "train",
        length=cfg["global_batch_size"] * cfg["swift"]["max_steps"],
        optical_directory=optical,
    )
    validation = ValidationPanel(
        ReleaseDataset(data, "val", optical_directory=optical),
        cfg["validation_samples_per_task"],
        max_attempts=128,
    )
    from .sampling import AdaptiveController, dataset_groups

    controller = AdaptiveController(dataset_groups(train), cfg["sampling"])
    output = (args.output or Path("outputs") / args.config.stem).resolve()
    cfg["data"], cfg["optical"], cfg["world_size"] = (
        str(data),
        str(optical),
        len(devices),
    )
    cfg["swift"]["output_dir"] = str(output)
    cfg["swift"]["dataset"] = [str(data / "manifest.json")]
    cfg["swift"]["val_dataset"] = [str(data / "manifest.json")]
    # Bind data, code and schedule; physical GPU IDs are an execution detail.
    code = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.glob("*.py")
    }
    for plugin in cfg["swift"].get("external_plugins", []) or []:
        code["plugin:" + str(plugin)] = hashlib.sha256(
            Path(plugin).read_bytes()
        ).hexdigest()
    identity = hashlib.sha256(
        json.dumps(
            dict(
                config=cfg,
                code=code,
                release=train.release_identity,
                tasks=train.task_identity,
            ),
            sort_keys=True,
        ).encode()
    ).hexdigest()
    report = dict(
        identity=identity,
        groups=len(controller.groups),
        validation_questions=len(validation),
        global_batch=cfg["global_batch_size"],
        updates=cfg["swift"]["max_steps"],
        micro_batch=cfg["swift"]["per_device_train_batch_size"],
        accumulation=cfg["swift"]["gradient_accumulation_steps"],
        world=len(devices),
    )
    if args.resume:
        saved = json.loads((output / "experiment.json").read_text())
        if saved["identity"] != identity:
            raise ValueError(
                "Resume must preserve data, tasks, model, optimizer and training schedule"
            )
        validate_resume_checkpoint(output, args.resume)
        cfg["swift"]["resume_from_checkpoint"] = str(args.resume.resolve())
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(
            "Output is not empty; use a new directory or explicitly resume"
        )
    if args.dry_run:
        print(json.dumps(report, indent=2))
        return
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        (output / "experiment.json").write_text(
            json.dumps(dict(identity=identity, config=cfg, code=code), indent=2)
        )
    launch = output / "launch.json"
    launch.write_text(json.dumps(cfg, indent=2))
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=args.gpus,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        IMAGE_MAX_TOKEN_NUM="196",
        SARVIA_RUN_CONTRACT=identity,
        SARVIA_RUN_ID=str(output),
        HF_DATASETS_DISABLE_PROGRESS_BARS="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=" + str(len(devices)),
        "-m",
        "adaptation.worker",
        "--config",
        str(launch),
    ]
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
