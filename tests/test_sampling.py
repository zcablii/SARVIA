import tempfile
from pathlib import Path

import numpy as np

from adaptation.sampling import (
    AdaptiveController,
    SamplingGroup,
    WindowSchedule,
    AdaptiveBatchSampler,
)
from adaptation.state import SamplingStateStore, make_binding


def controller():
    groups = [
        SamplingGroup(source, task, "1", family, (si, ti))
        for si, source in enumerate(("terramesh", "sarlo", "kurosiwo"))
        for ti, (task, family) in enumerate(
            (("easy", "spatial"), ("learning", "radiometric"))
        )
    ]
    return AdaptiveController(
        groups,
        dict(
            enabled=True,
            mode="loss",
            window_steps=2,
            warmup_windows=1,
            min_updates=1,
            min_loss_samples=1,
            fast_alpha=0.6,
            slow_alpha=0.1,
            exploration=0.01,
            smoothing=0.6,
            max_change_ratio=5.0,
            max_base_ratio=12.0,
            source_weights=dict(terramesh=1, sarlo=4, kurosiwo=1),
        ),
    )


def observe(schedule, window, loss=1.0):
    _, groups = schedule.draw_plan(window)
    counts = np.bincount(groups, minlength=len(schedule.controller.groups))
    totals = np.column_stack((counts * loss, counts * loss * loss, counts)).astype(
        float
    )
    schedule.loss_pending += totals
    return {
        g.key: dict(
            loss_sum=float(t[0]), loss_square_sum=float(t[1]), loss_samples=int(t[2])
        )
        for g, t in zip(schedule.controller.groups, totals)
    }


def test_probabilities_move_across_families_with_fixed_source_budget():
    c = controller()
    for i in range(1, 9):
        observations = {}
        for g in c.groups:
            loss = 1.0 if i == 1 else (0.001 if g.task == "easy" else 0.7)
            observations[g.key] = dict(
                loss_sum=loss * 100, loss_square_sum=loss * loss * 100, loss_samples=100
            )
        c.update(observations, completed_windows=i)
    for source, expected in [
        ("terramesh", 1 / 6),
        ("sarlo", 4 / 6),
        ("kurosiwo", 1 / 6),
    ]:
        indexes = [i for i, g in enumerate(c.groups) if g.dataset_id == source]
        assert np.isclose(c.probabilities[indexes].sum(), expected)
        assert c.probabilities[indexes[0]] < c.probabilities[indexes[1]]
    assert np.all(c.probabilities >= 0.01 * c.p0 - 1e-12)


def test_checkpoint_restores_committed_windows_and_future_draws():
    def schedule():
        return WindowSchedule(
            controller(),
            total_steps=8,
            batch_size=2,
            accumulation_steps=2,
            world_size=2,
            dataset_identity="test",
        )

    a = schedule()
    with tempfile.TemporaryDirectory() as directory:
        binding = make_binding(
            a,
            run_id="test",
            run_contract="test",
            release_identity="test",
            task_identity="test",
        )
        store = SamplingStateStore(Path(directory) / "sampling", binding)
        store.initialize(a.state_dict(step=0))
        observations = observe(a, 0)
        a.commit(2, observations)
        store.record_update(a.state_dict(step=2), observations=observations)
        checkpoint = Path(directory) / "checkpoint.json"
        store.save_checkpoint(checkpoint, a.state_dict(step=2))
        b = schedule()
        doc = store.load_checkpoint(checkpoint, expected_step=2)
        b.load_state_dict(doc["state"])
        assert np.array_equal(a.draw_plan(2)[1], b.draw_plan(2)[1])
        for rank in range(2):
            x = iter(AdaptiveBatchSampler(a, rank=rank, skip_batches=4))
            y = iter(AdaptiveBatchSampler(b, rank=rank, skip_batches=4))
            assert next(x) == next(y)


def test_prefetch_cannot_read_an_uncommitted_window():
    import pytest

    a = WindowSchedule(
        controller(), total_steps=8, batch_size=2, accumulation_steps=2, world_size=2
    )
    with pytest.raises(ValueError, match="prefetch"):
        a.validate_prefetch(8, 8)
