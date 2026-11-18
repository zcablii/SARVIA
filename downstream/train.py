"""Fine-tune a SARVIA encoder on one of the six benchmarks."""

import argparse, json, os, subprocess, sys
from pathlib import Path
from .data import CLASSES, prepare


def framework_config(value):
    """Restore framework tuple fields after loading the portable JSON recipe."""
    tuples = {
        "img_scale",
        "crop_size",
        "stride",
        "output_size",
        "betas",
        "pad_size_divisor",
    }
    if isinstance(value, list):
        return [framework_config(v) for v in value]
    if not isinstance(value, dict):
        return value
    result = {k: framework_config(v) for k, v in value.items()}
    for key, item in result.items():
        if key in tuples and isinstance(item, list):
            result[key] = (
                tuple(item)
                if all(not isinstance(v, list) for v in item)
                else [tuple(v) for v in item]
            )
        elif key == "workflow":
            result[key] = [tuple(v) for v in item]
    return result


def resolve_config(task, size, weights, source, data, output, world):
    path = Path(__file__).with_name("configs") / (task + "_" + size + ".json")
    value = json.loads(path.read_text())
    if value["global_batch"] % world:
        raise ValueError(
            "GPU count must divide the fixed global batch " + str(value["global_batch"])
        )
    substitutions = {
        "${weights}": str(Path(weights).resolve()),
        "${source}": str(Path(source).resolve()),
        "${data}": str(Path(data).resolve()),
    }

    def replace(item):
        if isinstance(item, dict):
            return {k: replace(v) for k, v in item.items()}
        if isinstance(item, list):
            return [replace(v) for v in item]
        if isinstance(item, str):
            for old, new in substitutions.items():
                item = item.replace(old, new)
        return item

    value = replace(value)
    value["gpu_ids"] = list(range(world))
    value["data"]["samples_per_gpu"] = value["global_batch"] // world
    value["work_dir"] = str(Path(output).resolve())
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=CLASSES)
    p.add_argument("--model", choices=("base", "large"), required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--mode", choices=("train", "evaluate", "smoke"), default="train")
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    devices = args.gpus.split(",")
    if (
        not devices
        or len(set(devices)) != len(devices)
        or any(not d.isdigit() for d in devices)
    ):
        raise ValueError("Provide unique numeric GPU IDs")
    output = args.output or Path("outputs") / (args.task + "_" + args.model)
    if (
        output.exists()
        and any(output.glob("*.pth"))
        and not args.resume
        and args.mode != "evaluate"
    ):
        raise FileExistsError("Select a new output directory or explicitly resume")
    weights = (
        args.weights / "visual_core.safetensors"
        if args.weights.is_dir()
        else args.weights
    )
    if not weights.is_file():
        raise FileNotFoundError(weights)
    prepared = Path("data") / "prepared" / args.task
    prepare(args.task, args.data_root, prepared)
    value = resolve_config(
        args.task, args.model, weights, args.data_root, prepared, output, len(devices)
    )
    if args.resume:
        value["resume_from"] = str(args.resume.resolve())
    output.mkdir(parents=True, exist_ok=True)
    config = output / "config.json"
    config.write_text(json.dumps(value, indent=2) + "\n")
    if args.prepare_only:
        print(config)
        return
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=args.gpus,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=" + str(len(devices)),
        "-m",
        "downstream.worker",
        "--config",
        str(config),
        "--mode",
        args.mode,
    ]
    if args.checkpoint:
        command += ["--checkpoint", str(args.checkpoint)]
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
