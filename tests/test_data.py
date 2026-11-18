import os
from pathlib import Path

import pytest


@pytest.mark.skipif(
    not os.environ.get("SARVIA_DATA"),
    reason="Set SARVIA_DATA and SARVIA_OPTICAL for real-data checks",
)
def test_every_active_task_has_a_real_draw():
    from adaptation.dataset import ReleaseDataset

    d = ReleaseDataset(
        os.environ["SARVIA_DATA"],
        "train",
        length=10000,
        optical_directory=os.environ["SARVIA_OPTICAL"],
    )
    assert {s["id"] for s in d.sources} == {"sarlo", "terramesh", "kurosiwo"}
    for group in d.groups:
        row, receipt = d.sample(0, group=group, max_attempts=128)
        assert row["images"] and row["messages"][-1]["content"] == receipt["answer"]
        assert all(image.mode == "RGB" for image in row["images"])
