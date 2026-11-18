"""Official 4,333 pseudo-label Train / 210 Val / 490 Test release audit."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

COUNTS = dict(train=4333, val=210, test=490)
RELEASE = "official"


def inventory(source, expected_counts=None):
    """Decode all SAR/label rasters once and pin their bytes and label statistics."""
    source = Path(source)
    counts = COUNTS if expected_counts is None else expected_counts
    splits, audit, seen = {}, {}, set()
    pixel_hashes = {}
    duplicates = []
    for split, count in counts.items():
        images = {p.stem: p for p in (source / split / "sar_images").glob("*.tif")}
        labels = {p.stem: p for p in (source / split / "labels").glob("*.tif")}
        if len(images) != count or set(images) != set(labels):
            raise ValueError(
                f"EarthMap {split}: expected {count} complete SAR/label pairs; "
                f"got images={len(images)}, labels={len(labels)}, "
                f"unpaired={sorted(set(images) ^ set(labels))[:5]}"
            )
        if seen.intersection(images):
            raise ValueError("EarthMap IDs overlap across official splits")
        seen.update(images)

        def one(key):
            image, label = images[key], labels[key]
            with Image.open(image) as im:
                sar = np.array(im)
            with Image.open(label) as im:
                gt = np.array(im)
            if sar.dtype != np.uint8 or sar.ndim != 2 or gt.shape != sar.shape:
                raise ValueError(
                    "EarthMap SAR/label shape or SAR type mismatch: " + key
                )
            if gt.dtype != np.uint8 or not set(np.unique(gt)) <= set(range(9)) | {255}:
                raise ValueError("EarthMap label IDs must be 0..8 or ignore255: " + key)
            row = dict(id=key, filename=str(image), ann=str(label))
            info = dict(
                id=key,
                shape=list(sar.shape),
                sar_bytes=image.stat().st_size,
                label_bytes=label.stat().st_size,
                sar_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                label_sha256=hashlib.sha256(label.read_bytes()).hexdigest(),
                decoded_sar_sha256=hashlib.sha256(sar.tobytes()).hexdigest(),
                label_histogram=np.bincount(gt.ravel(), minlength=256).tolist(),
            )
            return row, info

        with ThreadPoolExecutor(8) as pool:
            result = list(pool.map(one, sorted(images)))
        splits[split] = [r for r, _ in result]
        members = [r for _, r in result]
        for info in members:
            sha = info["decoded_sar_sha256"]
            if sha in pixel_hashes and pixel_hashes[sha]["split"] != split:
                duplicates.append(
                    dict(
                        first=pixel_hashes[sha], second=dict(split=split, id=info["id"])
                    )
                )
            pixel_hashes.setdefault(sha, dict(split=split, id=info["id"]))
        hist = np.sum([m["label_histogram"] for m in members], axis=0)
        audit[split] = dict(
            count=len(members),
            label_kind="pseudo" if split == "train" else "official",
            label_histogram={str(i): int(n) for i, n in enumerate(hist) if n},
            sar_bytes=sum(m["sar_bytes"] for m in members),
            label_bytes=sum(m["label_bytes"] for m in members),
            files=members,
        )
        print(
            f"EarthMap {split}: decoded and verified {count} SAR/label pairs",
            flush=True,
        )
    return splits, dict(
        release=RELEASE,
        splits=audit,
        official_split_ids_disjoint=True,
        cross_split_decoded_sar_duplicates=duplicates,
        geographic_isolation="not established by this file audit",
        label_mapping="1..8 -> 0..7; 0/255 -> ignore255",
    )
