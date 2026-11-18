"""Small deterministic validation panels, balanced across eligible sources."""

from collections import defaultdict


class ValidationPanel:
    split = "val"

    def __init__(self, dataset, samples_per_task=20, *, max_attempts=None):
        if (
            dataset.split != "val"
            or type(samples_per_task) is not int
            or samples_per_task < 1
        ):
            raise ValueError("Validation panels require val data and a positive count")
        if samples_per_task > dataset.options["val_samples_per_task"]:
            raise ValueError("Requested panel exceeds distinct native draw keys")
        self.dataset = dataset
        self.samples_per_task = samples_per_task
        self.max_attempts = max_attempts
        by_task = defaultdict(list)
        for si, ti in dataset.groups:
            source = dataset.sources[si]
            name = source["tasks"][ti]["name"]
            pack = getattr(dataset, "pack", None)
            if pack is not None:
                import json

                if (
                    not pack["groups"]
                    .get(json.dumps(["train", source["id"], name]), {})
                    .get("count")
                ):
                    continue
            by_task[name].append((si, ti))
        self.draws = []
        for task, groups in sorted(by_task.items()):
            # Source counts differ by at most one; start positions rotate between tasks.
            offset = len(self.draws) // samples_per_task % len(groups)
            counters = defaultdict(int)
            for i in range(samples_per_task):
                group = groups[(i + offset) % len(groups)]
                self.draws.append((group, counters[group]))
                counters[group] += 1
        if not self.draws:
            raise ValueError("Validation has no eligible tasks")

    def __getattr__(self, name):
        dataset = self.__dict__.get("dataset")
        if dataset is None:
            raise AttributeError(name)
        return getattr(dataset, name)

    def __len__(self):
        return len(self.draws)

    def sample(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError(index)
        group, local = self.draws[index]
        kwargs = (
            {} if self.max_attempts is None else dict(max_attempts=self.max_attempts)
        )
        row, receipt = self.dataset.sample(local, group=group, **kwargs)
        return row, dict(
            receipt, index=index, panel_samples_per_task=self.samples_per_task
        )

    def __getitem__(self, index):
        return self.sample(index)[0]
