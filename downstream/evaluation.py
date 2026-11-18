"""Reuse native final validation metrics without a second inference pass."""

from pathlib import Path
from collections import OrderedDict

from mmcv.runner import EvalHook, Hook, HOOKS

from .data import dump


@HOOKS.register_module()
class FinalValidationReportHook(Hook):
    def __init__(self, task, split, smoke_only=False, benchmark=None):
        self.task = task
        self.split = split
        self.smoke_only = smoke_only
        self.latest = None
        self.benchmark = benchmark

    def before_run(self, runner):
        hooks = [h for h in runner.hooks if isinstance(h, EvalHook)]
        if len(hooks) != 1:
            raise RuntimeError(
                "Final validation reuse requires exactly one native evaluation hook"
            )
        hook = hooks[0]
        if hook.save_best is not None:
            raise RuntimeError(
                "Final checkpoint must not be selected by monitored metrics"
            )
        self.by_epoch = hook.by_epoch
        original_should_evaluate = hook._should_evaluate

        def should_evaluate(current_runner):
            current = current_runner.epoch if self.by_epoch else current_runner.iter
            maximum = (
                current_runner.max_epochs if self.by_epoch else current_runner.max_iters
            )
            return current + 1 == maximum or original_should_evaluate(current_runner)

        hook._should_evaluate = should_evaluate
        dataset = hook.dataloader.dataset
        original_evaluate = hook.evaluate

        def evaluate(current_runner, results):
            # Capture only metric entries, preserving the framework's logging.
            # Do not attach a local function to the dataset: worker processes
            # must still be able to pickle it under the spawn start method.
            previous = current_runner.log_buffer.output
            current_runner.log_buffer.output = OrderedDict()
            try:
                key_score = original_evaluate(current_runner, results)
                metrics = {
                    name: value.item() if hasattr(value, "item") else value
                    for name, value in current_runner.log_buffer.output.items()
                }
            finally:
                previous.update(current_runner.log_buffer.output)
                current_runner.log_buffer.output = previous
            step = runner.epoch + 1 if self.by_epoch else runner.iter + 1
            self.latest = dict(
                metrics=metrics,
                samples=len(dataset),
                evaluated_step=step,
                unit="epoch" if self.by_epoch else "iter",
            )
            if runner.rank == 0:
                dump(Path(runner.work_dir) / "latest_validation.json", self.latest)
            return key_score

        hook.evaluate = evaluate

    def after_run(self, runner):
        if runner.rank != 0:
            return
        maximum = runner.max_epochs if self.by_epoch else runner.max_iters
        completed = runner.epoch if self.by_epoch else runner.iter
        if (
            completed != maximum
            or not self.latest
            or self.latest["evaluated_step"] != maximum
        ):
            raise RuntimeError(
                "Cannot report final checkpoint: final-step validation is missing"
            )
        unit = "epoch" if self.by_epoch else "iter"
        checkpoint = Path(runner.work_dir) / f"{unit}_{maximum}.pth"
        if not checkpoint.is_file():
            raise RuntimeError("Final checkpoint is missing: " + str(checkpoint))
        report = dict(
            **self.latest,
            task=self.task,
            checkpoint=str(checkpoint),
            checkpoint_selection="last",
            selection_split=None,
            split=self.split,
            smoke_only=self.smoke_only,
            evaluation_protocol="test_monitor",
            test_used_for_monitoring=self.split == "test",
            source="training_validation",
            separate_final_test=False,
        )
        dump(Path(runner.work_dir) / "result.json", report)
        runner.logger.info(
            "Final checkpoint: %s; metrics reused from final validation", checkpoint
        )


def attach_final_validation_report(cfg, task, smoke_only=False):
    if cfg.get("eval_protocol") == "test_monitor":
        cfg.custom_hooks = list(cfg.get("custom_hooks", [])) + [
            dict(
                type="FinalValidationReportHook",
                task=task,
                split=cfg.monitor_split,
                smoke_only=smoke_only,
                benchmark=cfg.get("benchmark"),
                priority="LOWEST",
            )
        ]
