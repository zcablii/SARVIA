"""Merge a trained visual LoRA into a standalone SARVIA encoder."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def canonical_key(key):
    prefix = "model.visual."
    if not key.startswith(prefix):
        raise ValueError("Unexpected visual key: " + key)
    suffix = key[len(prefix) :]
    if suffix.startswith("blocks."):
        return "layers." + suffix[len("blocks.") :]
    if suffix.startswith(("patch_embed.", "pos_embed.")):
        return "embeddings." + suffix
    raise ValueError("Not a pre-merger visual tensor: " + key)


def export(model, adapter, output):
    model, adapter, output = map(Path, (model, adapter, output))
    if output.exists():
        raise FileExistsError("Refusing to overwrite " + str(output))
    architecture = json.loads((model / "config.json").read_text())["vision_config"]
    from sarvia.models.transformer import build_core

    embeddings, blocks, _ = build_core(
        None,
        hidden_size=architecture["hidden_size"],
        intermediate_size=architecture["intermediate_size"],
        num_heads=architecture["num_heads"],
        depth=architecture["depth"],
        use_flash_attn=False,
    )
    expected = {"embeddings." + k: v.shape for k, v in embeddings.state_dict().items()}
    expected.update({"layers." + k: v.shape for k, v in blocks.state_dict().items()})
    del embeddings, blocks
    index = model / "model.safetensors.index.json"
    if index.exists():
        names = sorted(
            {
                name
                for key, name in json.loads(index.read_text())["weight_map"].items()
                if key.startswith(
                    (
                        "model.visual.blocks.",
                        "model.visual.patch_embed.",
                        "model.visual.pos_embed.",
                    )
                )
            }
        )
    else:
        names = ["model.safetensors"]
    core = {}
    for name in names:
        path = (model / name).resolve()
        if not path.is_relative_to(model.resolve()):
            raise ValueError("Invalid model shard path")
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                if not key.startswith(
                    (
                        "model.visual.blocks.",
                        "model.visual.patch_embed.",
                        "model.visual.pos_embed.",
                    )
                ):
                    continue
                target = canonical_key(key)
                tensor = f.get_tensor(key)
                if (
                    target not in expected
                    or target in core
                    or tensor.shape != expected[target]
                ):
                    raise ValueError("Visual architecture mismatch: " + key)
                if not torch.isfinite(tensor).all():
                    raise ValueError("Nonfinite base weight")
                core[target] = tensor.float().contiguous()
    if set(core) != set(expected):
        raise ValueError("Incomplete visual core")
    config = json.loads((adapter / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA" or config.get("bias", "none") != "none":
        raise ValueError("Expected standard bias-free LoRA")
    for option in (
        "use_dora",
        "use_rslora",
        "fan_in_fan_out",
        "rank_pattern",
        "alpha_pattern",
        "modules_to_save",
    ):
        if config.get(option):
            raise ValueError("Unsupported LoRA option: " + option)
    rank, alpha = config["r"], config["lora_alpha"]
    if not isinstance(rank, int) or rank < 1 or alpha <= 0:
        raise ValueError("Invalid LoRA scale")
    pairs = {}
    state = load_file(str(adapter / "adapter_model.safetensors"), device="cpu")
    pattern = re.compile(
        r"base_model\.model\.(model\.visual\.blocks\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.linear_fc[12]))\.lora_([AB])\.weight"
    )
    for key, tensor in state.items():
        match = pattern.fullmatch(key)
        if match:
            name, factor = match.groups()
            pairs.setdefault(name, {})[factor] = tensor.float()
        elif not re.fullmatch(
            r"base_model\.model\.model\.(?:language_model\..+|visual\.merger\..+)\.lora_[AB]\.weight",
            key,
        ):
            raise ValueError("Unexpected adapter tensor: " + key)
    expected_targets = {
        f"model.visual.blocks.{i}.{layer}"
        for i in range(architecture["depth"])
        for layer in ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2")
    }
    if set(pairs) != expected_targets:
        raise ValueError("Missing visual LoRA factors")
    for name, parts in sorted(pairs.items()):
        if set(parts) != {"A", "B"}:
            raise ValueError("Incomplete LoRA pair")
        a, b = parts["A"], parts["B"]
        key = canonical_key(name + ".weight")
        if (
            a.shape[0] != rank
            or b.shape[1] != rank
            or (b.shape[0], a.shape[1]) != tuple(core[key].shape)
        ):
            raise ValueError("LoRA rank or shape mismatch")
        core[key] = (core[key] + (b @ a) * (alpha / rank)).contiguous()
        if not torch.isfinite(core[key]).all():
            raise ValueError("Nonfinite merged weight")
    output.mkdir(parents=True)
    path = output / "visual_core.safetensors"
    save_file(dict(sorted(core.items())), str(path))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    result = dict(
        name=output.name,
        file=path.name,
        sha256=sha,
        **{
            k: architecture[k]
            for k in (
                "hidden_size",
                "intermediate_size",
                "num_heads",
                "depth",
                "patch_size",
            )
        },
        temporal_patch_size=2,
        position_embeddings=2304,
        dtype="float32",
        parameters=sum(t.numel() for t in core.values()),
        tensors=len(core),
    )
    (output / "config.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(export(args.model, args.adapter, args.output), indent=2))


if __name__ == "__main__":
    main()
