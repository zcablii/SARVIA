from pathlib import Path
import json
import pytest
import yaml

from adaptation.train import batch_settings, validate_resume_checkpoint
from downstream.train import framework_config, resolve_config


@pytest.mark.parametrize("size", [0.8, 2, 4])
@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("memory", [24, 45, 96])
def test_pretraining_batch_is_preserved(size, world, memory):
    v = batch_settings(size, memory, world)
    assert (
        v["per_device_train_batch_size"] * v["gradient_accumulation_steps"] * world
        == 128
    )


@pytest.mark.parametrize(
    "task", ["rsar", "sardet", "m4sar", "airpol", "whu", "earthmap"]
)
@pytest.mark.parametrize("size", ["base", "large"])
def test_portable_downstream_recipes(task, size):
    cfg = framework_config(
        resolve_config(
            task, size, "weights.safetensors", "data", "prepared", "output", 2
        )
    )
    assert cfg["global_batch"] == cfg["data"]["samples_per_gpu"] * 2
    assert cfg["model"]["backbone"]["size"] == size
    assert isinstance(cfg["workflow"][0], tuple)
    assert cfg["final_checkpoint_selection"] == "last"
    assert cfg["evaluation"].get("save_best") is None


def test_pretraining_recipes_match_published_schedule():
    root = Path(__file__).resolve().parents[1]
    for name, rank, window in [
        ("qwen_08b", 8, 100),
        ("qwen_2b", 16, 100),
        ("qwen_4b", 16, 50),
    ]:
        cfg = yaml.safe_load((root / "adaptation/configs" / f"{name}.yaml").read_text())
        assert cfg["swift"]["lora_rank"] == rank
        assert cfg["swift"]["max_steps"] == 800
        assert cfg["swift"].get("warmup_steps", 0) == 0
        assert cfg["sampling"]["window_steps"] == window
        assert cfg["sampling"]["source_weights"] == dict(
            terramesh=1, sarlo=4, kurosiwo=1
        )


def test_resume_cannot_overwrite_a_later_checkpoint(tmp_path):
    for step in (4, 8):
        directory = tmp_path / f"checkpoint-{step}"
        directory.mkdir()
        for filename in ("optimizer.pt", "scheduler.pt", "adaptive_sampling.json"):
            (directory / filename).write_text("test")
        (directory / "trainer_state.json").write_text(
            json.dumps(dict(global_step=step))
        )
    with pytest.raises(ValueError, match="later checkpoint"):
        validate_resume_checkpoint(tmp_path, tmp_path / "checkpoint-4")
    assert validate_resume_checkpoint(tmp_path, tmp_path / "checkpoint-8") == 8
