"""Generate real task examples as a locally viewable HTML document."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import html
import json
import os
from pathlib import Path

from .dataset import ReleaseDataset
from .common import TaskUnavailableError

_dataset = None


def initialize(data, optical):
    global _dataset
    _dataset = ReleaseDataset(data, "train", length=1048576, optical_directory=optical)


def example(job):
    si, ti, window, output, companion = job
    dataset = _dataset
    source = dataset.sources[si]
    variant = source["tasks"][ti]["name"]
    key = hashlib.sha256(f"{source['id']}:{variant}:{window}".encode()).hexdigest()[:20]
    last_error = None
    for index in range(8):
        try:
            row, receipt = dataset.sample(
                index, group=(si, ti), max_attempts=128, view_window=window
            )
            break
        except TaskUnavailableError as error:
            last_error = error
    else:
        raise RuntimeError(
            f"No example for {source['id']}/{variant}/{window}: {last_error}"
        )
    root = (
        Path(companion) / "review/images"
        if source["id"] == "sarlo"
        else Path(output) / "images"
    )
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, image in enumerate(row["images"]):
        path = root / f"{key}-{i + 1}.png"
        image.convert("RGB").save(path, compress_level=3)
        paths.append(Path(os.path.relpath(path, output)).as_posix())
    return dict(
        source=source["id"],
        task=variant,
        window=window,
        prompt=row["messages"][0]["content"].replace("<image>\n", ""),
        answer=row["messages"][1]["content"],
        images=paths,
        receipt=receipt,
    )


def build(data, optical, output, workers=4):
    data, optical, output = map(lambda p: Path(p).resolve(), (data, optical, output))
    output.mkdir(parents=True, exist_ok=True)
    dataset = ReleaseDataset(data, "train", length=1048576, optical_directory=optical)
    jobs = []
    for si, ti in dataset.groups:
        windows = (256, 512, 1024) if dataset.sources[si]["id"] == "sarlo" else (None,)
        jobs.extend((si, ti, w, str(output), str(optical)) for w in windows)
    with ProcessPoolExecutor(
        max_workers=workers, initializer=initialize, initargs=(data, optical)
    ) as pool:
        rows = []
        for item in pool.map(example, jobs, chunksize=1):
            rows.append(item)
            print(f"Task examples: {len(rows)}/{len(jobs)}", flush=True)
    (output / "examples.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
    )
    cards = []
    for row in rows:
        pictures = "".join(
            f'<figure><img loading="lazy" src="{html.escape(path, quote=True)}" '
            "onerror=\"this.replaceWith(Object.assign(document.createElement('p'),"
            "{textContent:'Image asset missing. Place the optical companion beside the data bundle.'}))\">"
            f"<figcaption>Image {i + 1}</figcaption></figure>"
            for i, path in enumerate(row["images"])
        )
        cards.append(
            f'<article data-source="{row["source"]}"><h2>{html.escape(row["task"])}</h2>'
            f"<p>{row['source']} · native window: {row['window'] or 'source display'}</p>"
            f'<div class="images">{pictures}</div><p>{html.escape(row["prompt"])}</p>'
            f"<details><summary>Deterministic answer</summary><pre>{html.escape(row['answer'])}</pre></details></article>"
        )
    page = (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SARVIA task examples</title><style>
body{font:16px/1.55 system-ui,sans-serif;max-width:1250px;margin:32px auto;padding:0 20px;background:#f6f7fa;color:#172230}
article{background:white;padding:20px;margin:20px 0;border:1px solid #dce1e8;border-radius:8px}h2{font-size:18px;overflow-wrap:anywhere}
.images{display:flex;gap:12px;flex-wrap:wrap}figure{margin:0;max-width:288px}img{max-width:100%;height:auto}figcaption{font-size:12px}
pre{white-space:pre-wrap;overflow-wrap:anywhere}input{width:100%;padding:10px;box-sizing:border-box}
</style><h1>SARVIA self-supervised task examples</h1>
<p>Real source images, deterministic targets and recorded operations. Each active source/task combination is shown;
SARLO examples cover native windows of 256, 512 and 1024 pixels. Raw SAR remains in the data bundle.</p>
<p>Optical examples require the optical companion assets. No server is needed to open this page locally.
<a href="examples.json">Machine-readable answers and source receipts</a>.</p>
<input id="filter" placeholder="Filter by source or task name" aria-label="Filter examples">
"""
        + "".join(cards)
        + """<script>document.getElementById('filter').oninput=function(){const q=this.value.toLowerCase();document.querySelectorAll('article').forEach(x=>x.hidden=!x.textContent.toLowerCase().includes(q));};</script></html>"""
    )
    (output / "review.html").write_text(page)
    return dict(
        examples=len(rows),
        active_groups=len(dataset.groups),
        variants=len({r["task"] for r in rows}),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--optical", required=True, type=Path)
    p.add_argument("--output", type=Path, default=Path("data_review"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    print(
        json.dumps(build(args.data, args.optical, args.output, args.workers), indent=2)
    )


if __name__ == "__main__":
    main()
