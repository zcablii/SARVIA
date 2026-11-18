"""Obtain the exact paired optical assets from an authorized official source copy."""

import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tarfile

from PIL import Image

from .io import atomic_json, sha256


def obtain(dataset, output, official=None, download=False):
    dataset, output = Path(dataset), Path(output)
    database = sqlite3.connect(f"file:{dataset}/catalog.sqlite?mode=ro", uri=True)
    database.row_factory = sqlite3.Row
    output.mkdir(parents=True, exist_ok=True)
    index_path = output / "catalog.sqlite"
    if index_path.exists():
        raise FileExistsError("Select a new optical directory")
    groups = defaultdict(list)
    for row in database.execute(
        "SELECT rowid AS rid,* FROM samples WHERE dataset_id='sarlo' ORDER BY shard,rowid"
    ):
        row = dict(row)
        row["metadata"] = json.loads(row["metadata"])
        groups[row["shard"]].append(row)
    index = sqlite3.connect(index_path)
    index.execute(
        "CREATE TABLE views(id TEXT PRIMARY KEY,source_member_sha256 TEXT,payload TEXT)"
    )
    receipts = []
    for number, (shard, rows) in enumerate(sorted(groups.items())):
        target = output / shard
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".partial")
        with tarfile.open(temporary, "w", format=tarfile.USTAR_FORMAT) as archive:
            for row in rows:
                provenance = row["metadata"]["provenance"]
                relative = provenance["unit_id"].removeprefix("sarlo/")
                if download:
                    from huggingface_hub import hf_hub_download

                    source = Path(
                        hf_hub_download(
                            "ONERA/SARLO-80",
                            relative,
                            repo_type="dataset",
                            revision=provenance["source_revision"],
                        )
                    )
                else:
                    source = Path(official) / relative
                location = provenance["member_locations"]["optic.png"]
                with source.open("rb") as f:
                    f.seek(location["offset"])
                    native = f.read(location["size"])
                source_sha = hashlib.sha256(native).hexdigest()
                if source_sha != provenance["members_sha256"]["optic.png"]:
                    raise ValueError(
                        "Optical pixels do not belong to the pinned official pair: "
                        + row["id"]
                    )
                with Image.open(io.BytesIO(native)) as original:
                    image = original.convert("RGB")
                expected = tuple(
                    reversed(row["metadata"]["optical_valid_area"]["shape"])
                )
                if image.size != expected:
                    raise ValueError("Optical grid dimensions differ from SAR")
                payload = {}
                for name, view in [
                    ("optical.png", image),
                    (
                        "model_optical.png",
                        image.resize((448, 448), Image.Resampling.BILINEAR),
                    ),
                ]:
                    buffer = io.BytesIO()
                    view.save(buffer, format="PNG", compress_level=3)
                    content = buffer.getvalue()
                    info = tarfile.TarInfo(f"{row['rid']:09d}.{name}")
                    info.size = len(content)
                    info.mode = 0o644
                    offset = archive.offset + 512
                    archive.addfile(info, io.BytesIO(content))
                    payload[name] = dict(
                        shard=shard,
                        offset=offset,
                        size=len(content),
                        sha256=hashlib.sha256(content).hexdigest(),
                    )
                index.execute(
                    "INSERT INTO views VALUES(?,?,?)",
                    (row["id"], source_sha, json.dumps(payload)),
                )
        temporary.replace(target)
        index.commit()
        receipts.append(
            dict(path=shard, sha256=sha256(target), bytes=target.stat().st_size)
        )
        print(f"Optical shards: {number + 1}/{len(groups)}", flush=True)
    index.close()
    database.close()
    atomic_json(
        output / "manifest.json",
        dict(
            name="SARVIA-Optical",
            catalog_sha256=sha256(index_path),
            source_members_verified=True,
            shards=receipts,
            public_redistribution_authorized=False,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--official-root", type=Path)
    source.add_argument(
        "--download",
        action="store_true",
        help="Fetch pinned official archives into the Hugging Face cache",
    )
    args = p.parse_args()
    obtain(args.data, args.output, args.official_root, args.download)


if __name__ == "__main__":
    main()
