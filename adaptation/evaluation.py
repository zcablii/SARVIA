"""Free-generation task scores alongside Swift's usual validation loss.

Only answer text and small receipts are gathered/written. Images remain in
memory, and each fixed validation draw is evaluated exactly once across DDP.
"""

from __future__ import annotations
from collections import Counter, defaultdict
from contextlib import contextmanager
import copy
import json
from pathlib import Path
import random
import re
import time
import numpy as np
import torch
from transformers import TrainerCallback

ORDER_TASKS = {"reference_patch_order", "reference_patch_order_9", "sarpre_patch_order"}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _parse(text):
    return json.loads(text, object_pairs_hook=_unique_object)


def _equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all((_equal(x, y) for x, y in zip(a, b)))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all((_equal(a[k], b[k]) for k in a))
    return a == b


def _grounding_box(value):
    if (
        not isinstance(value, list)
        or len(value) != 1
        or (not isinstance(value[0], dict))
    ):
        return None
    item = value[0]
    if set(item) != {"bbox_2d", "label"} or item["label"] != "query":
        return None
    box = item["bbox_2d"]
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any((type(v) is not int for v in box))
    ):
        return None
    x0, y0, x1, y1 = box
    return box if 0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000 else None


def _grounding_scores(target, predicted):
    expected_box, predicted_box = (_grounding_box(target), _grounding_box(predicted))
    if expected_box is None:
        raise ValueError(
            "Polygon grounding reference answer must contain one valid normalized query box."
        )
    if predicted_box is None:
        return {"accuracy": 0.0, "bbox_iou": 0.0, "exact_match": 0.0}
    a, b = (expected_box, predicted_box)
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    area_a, area_b = ((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    iou = intersection / (area_a + area_b - intersection)
    return {
        "accuracy": float(iou >= 0.5),
        "bbox_iou": iou,
        "exact_match": float(_equal(target, predicted)),
    }


def score_answer(task: str, expected: str, response: str) -> dict[str, float]:
    """Ignore outer whitespace and JSON formatting, never extract guessed answers."""
    response = re.sub("\\A<think>\\s*</think>\\s*", "", response.strip(), count=1)
    try:
        target = _parse(expected)
    except ValueError:
        if task == "polygon_crop_grounding":
            raise ValueError(
                "Polygon grounding reference answer must be valid JSON."
            ) from None
        return {"accuracy": float(response == expected.strip())}
    try:
        predicted = _parse(response)
    except ValueError:
        predicted = None
    if task == "polygon_crop_grounding" or (
        task == "sarpre_grounding" and isinstance(target, list)
    ):
        return _grounding_scores(target, predicted)
    result = {"accuracy": float(_equal(target, predicted))}
    if task in ORDER_TASKS:
        valid = (
            isinstance(predicted, list)
            and len(predicted) == len(target)
            and all((type(value) is int for value in predicted))
            and (sorted(predicted) == list(range(1, len(target) + 1)))
        )
        result["position_accuracy"] = (
            sum((a == b for a, b in zip(target, predicted))) / len(target)
            if valid
            else 0.0
        )
    return result


def generation_request(row: dict) -> tuple[dict, str]:
    messages = copy.deepcopy(row["messages"])
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("Validation draw must end with its reference answer")
    expected = messages.pop()["content"]
    return ({"messages": messages, "images": list(row["images"])}, expected)


def aggregate_scores(rows: list[dict], expected_count: int) -> dict:
    if sorted((row["index"] for row in rows)) != list(range(expected_count)):
        raise ValueError("Validation draws must be scored exactly once across ranks")
    groups = defaultdict(list)
    for row in rows:
        groups["eval_generation"].append(row)
        groups[f"eval_task/{row['task']}"].append(row)
        groups[f"eval_source_task/{row['dataset_id']}/{row['task']}"].append(row)
    metrics = {}
    for prefix, members in sorted(groups.items()):
        metrics[prefix + "/samples"] = len(members)
        for score in sorted({key for row in members for key in row["scores"]}):
            values = [row["scores"][score] for row in members if score in row["scores"]]
            metrics[prefix + "/" + score] = sum(values) / len(values)
    return metrics


def validation_coverage_diagnostics(dataset, rows):
    """Annotate existing validation predictions; never draw or infer again.

    Prepared anchor coverage and the actual fixed-draw labels are separate
    evidence. A majority-label fraction is a diagnostic, never a replacement
    for model accuracy and never a training-admission decision.
    """
    directory = getattr(dataset, "directory", None)
    manifest_path = Path(directory) / "manifest.json" if directory is not None else None
    manifest = (
        json.loads(manifest_path.read_text())
        if manifest_path is not None and manifest_path.is_file()
        else {}
    )
    coverage = manifest.get("task_coverage", {})
    prepared = coverage.get("groups", {})
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset_id"], row["task"]].append(row)
    groups = []
    for source in dataset.sources:
        for task in source["tasks"]:
            members = grouped[source["id"], task["name"]]
            key = json.dumps(["val", source["id"], task["name"]])
            evidence = prepared.get(key)
            labels = Counter(
                (row["reference"] for row in members if "reference" in row)
            )
            anchors = {
                row["source_anchor_id"]
                for row in members
                if row.get("source_anchor_id") is not None
            }
            warnings = []
            if not members:
                warnings.append("unavailable_validation_group")
            if len(labels) == 1:
                warnings.append("constant_fixed_draw_answers")
            if evidence is None:
                warnings.append("prepared_coverage_evidence_unavailable")
            else:
                if evidence["effective_answer_class_count"] == 1:
                    warnings.append("constant_reachable_validation_answers")
                if evidence["limited_anchor_warning"]:
                    warnings.append("limited_validation_anchors")
            groups.append(
                dict(
                    dataset_id=source["id"],
                    task=task["name"],
                    samples=len(members),
                    reference_samples=sum(labels.values()),
                    fixed_draw_answer_histogram=dict(sorted(labels.items())),
                    fixed_draw_answer_classes=len(labels),
                    fixed_draw_majority_answer_fraction=max(labels.values())
                    / sum(labels.values())
                    if labels
                    else None,
                    fixed_draw_distinct_source_anchors=len(anchors)
                    if anchors
                    else None,
                    prepared_coverage=copy.deepcopy(evidence),
                    warnings=warnings,
                )
            )
    return dict(
        version=1,
        scope="validation_diagnostic_only",
        affects_training_admission=False,
        replaces_model_metrics=False,
        prepared_coverage_available=bool(prepared),
        interpretation="Constant answers can yield perfect accuracy without image understanding. Limited source anchors weaken evidence of generalization. Reported model scores retain every evaluated validation draw unchanged.",
        groups=groups,
    )


@contextmanager
def preserved_rng(device):
    """Extra validation must not change the next training dropout/random draw."""
    python_state, numpy_state = (random.getstate(), np.random.get_state())
    devices = [device] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def gather_results(rows, error=None):
    payload = {"rows": rows, "error": error}
    if torch.distributed.is_initialized():
        gathered = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(gathered, payload)
    else:
        gathered = [payload]
    errors = [item["error"] for item in gathered if item["error"]]
    if errors:
        raise RuntimeError("Task generation evaluation failed: " + "; ".join(errors))
    return [row for item in gathered for row in item["rows"]]


class TaskEvaluationCallback(TrainerCallback):
    def __init__(self, trainer, dataset, options):
        if dataset.split != "val":
            raise ValueError("Task evaluation must use the fixed validation split")
        self.trainer, self.dataset, self.options = (trainer, dataset, options)

    def _generate_local(self):
        from swift.infer_engine import RequestConfig, TransformersEngine
        from swift.utils import unwrap_model_for_generation

        trainer, dataset = (self.trainer, self.dataset)
        rank, world = (
            trainer.accelerator.process_index,
            trainer.accelerator.num_processes,
        )
        indices = list(range(rank, len(dataset), world))
        batch_size = self.options["batch_size"]
        records = []
        with (
            unwrap_model_for_generation(trainer.model_wrapped, trainer.accelerator),
            trainer.template.generate_context(),
        ):
            engine = TransformersEngine(
                trainer.model, template=trainer.template, max_batch_size=batch_size
            )
            request_config = RequestConfig(
                max_tokens=self.options["max_new_tokens"], temperature=0.0, num_beams=1
            )
            for start in range(0, len(indices), batch_size):
                requests, references = ([], [])
                for index in indices[start : start + batch_size]:
                    row, receipt = dataset.sample(index)
                    request, answer = generation_request(row)
                    requests.append(request)
                    references.append((index, receipt, answer))
                responses = engine.infer(requests, request_config, use_tqdm=False)
                if len(responses) != len(references):
                    raise ValueError(
                        "Inference did not return one response per validation draw"
                    )
                for (index, receipt, answer), result in zip(references, responses):
                    if isinstance(result, Exception):
                        raise result
                    response = result.choices[0].message.content or ""
                    records.append(
                        dict(
                            index=index,
                            dataset_id=receipt["dataset_id"],
                            task=receipt["task"],
                            draw_key=receipt["draw_key"],
                            source_anchor_id=(receipt.get("sources") or [{}])[0].get(
                                "id"
                            ),
                            reference=answer,
                            response=response,
                            finish_reason=result.choices[0].finish_reason,
                            scores=score_answer(
                                receipt.get("task_type", receipt["task"]),
                                answer,
                                response,
                            ),
                        )
                    )
        return records

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        trainer = self.trainer
        started = time.monotonic()
        modes = [(module, module.training) for module in trainer.model.modules()]
        rows, error = ([], None)
        try:
            with preserved_rng(args.device), torch.inference_mode():
                rows = self._generate_local()
        except Exception as exc:
            error = (
                f"rank {trainer.accelerator.process_index}: {type(exc).__name__}: {exc}"
            )
        finally:
            for module, training in modes:
                module.training = training
        rows = sorted(gather_results(rows, error), key=lambda row: row["index"])
        scores = aggregate_scores(rows, len(self.dataset))
        scores["eval_generation/runtime"] = time.monotonic() - started
        metrics.update(scores)
        if trainer.accelerator.is_main_process:
            directory = Path(args.output_dir) / "task_eval"
            directory.mkdir(exist_ok=True)
            available = {
                (
                    self.dataset.sources[si]["id"],
                    self.dataset.sources[si]["tasks"][ti]["name"],
                )
                for si, ti in self.dataset.groups
            }
            unavailable = [
                dict(dataset_id=source["id"], task=task["name"], samples=0)
                for source in self.dataset.sources
                for task in source["tasks"]
                if (source["id"], task["name"]) not in available
            ]
            report = dict(
                step=state.global_step,
                decoding="greedy",
                max_new_tokens=self.options["max_new_tokens"],
                metrics=metrics,
                unavailable_validation_groups=unavailable,
                validation_coverage=validation_coverage_diagnostics(self.dataset, rows),
            )
            for name, content in (
                ("latest.json", json.dumps(report, indent=2) + "\n"),
                (
                    "latest_predictions.jsonl",
                    "".join((json.dumps(row) + "\n" for row in rows)),
                ),
            ):
                temporary = directory / (name + ".tmp")
                temporary.write_text(content)
                temporary.replace(directory / name)
        trainer.log(scores)
        return control
