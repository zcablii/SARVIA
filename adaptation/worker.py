"""Use the native Swift training loop with online tasks and observed answer loss."""

import argparse
import json
from pathlib import Path

from swift.arguments import SftArguments
from swift.pipelines.train.sft import SwiftSft

from .dataset import ReleaseDataset
from .panels import ValidationPanel
from .sampling import (
    AdaptiveIndexedDataset,
    StrictEncodedDataset,
    install_adaptive_training,
)
from .evaluation import TaskEvaluationCallback
from .vision_attention import install_batched_vision_sdpa


class SARTraining(SwiftSft):
    def __init__(self, configuration):
        self.configuration = configuration
        install_batched_vision_sdpa()
        super().__init__(SftArguments(**configuration["swift"]))

    def _prepare_dataset(self):
        cfg, args = self.configuration, self.args
        length = (
            args.max_steps
            * args.per_device_train_batch_size
            * args.gradient_accumulation_steps
            * args.training_args.world_size
        )
        self.raw_train_dataset = ReleaseDataset(
            cfg["data"], "train", length=length, optical_directory=cfg["optical"]
        )
        self.task_eval_dataset = ValidationPanel(
            ReleaseDataset(cfg["data"], "val", optical_directory=cfg["optical"]),
            cfg["validation_samples_per_task"],
            max_attempts=128,
        )
        training = AdaptiveIndexedDataset(
            self.raw_train_dataset, max_attempts=128, options=cfg["sampling"]
        )
        datasets = [
            StrictEncodedDataset(training, self.template.encode, track_groups=True),
            StrictEncodedDataset(self.task_eval_dataset, self.template.encode),
        ]
        self._show_dataset(*datasets)
        return datasets

    def train(self, trainer):
        trainer.add_callback(
            TaskEvaluationCallback(
                trainer,
                self.task_eval_dataset,
                dict(enabled=True, batch_size=4, max_new_tokens=96),
            )
        )
        install_adaptive_training(
            trainer,
            self.raw_train_dataset,
            self.configuration["sampling"],
            resume_checkpoint=self._get_resume_checkpoint(trainer),
        )
        return super().train(trainer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    try:
        SARTraining(json.loads(args.config.read_text())).main()
    finally:
        import torch.distributed as distributed

        if distributed.is_initialized():
            distributed.destroy_process_group()


if __name__ == "__main__":
    main()
