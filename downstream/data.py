"""Build reusable manifests from the official benchmark directories."""

import argparse, concurrent.futures, hashlib, json, random
from pathlib import Path
import numpy as np
from PIL import Image

ROOTS = {}
OUTPUTS = {}
REVISION = "official benchmark split and class definitions"
CLASSES = {
    "sardet": ["ship", "aircraft", "car", "tank", "bridge", "harbor"],
    "m4sar": ["bridge", "harbor", "oil_tank", "playground", "airport", "wind_turbine"],
    "earthmap": [
        "Bareland",
        "Rangeland",
        "Developed Space",
        "Road",
        "Tree",
        "Water",
        "Agriculture Land",
        "Building",
    ],
    "airpol": ["housing", "industrial", "natural", "land_use", "water", "other"],
    "whu": ["farmland", "city", "village", "water", "forest", "road", "others"],
    "rsar": ["ship", "aircraft", "car", "tank", "bridge", "harbor"],
}


def output(task):
    return OUTPUTS[task]


def prepare(task, source, destination):
    if task not in CLASSES:
        raise ValueError("Unsupported benchmark: " + task)
    ROOTS[task] = Path(source).resolve()
    OUTPUTS[task] = Path(destination).resolve()
    if task == "rsar":
        for split in ("train", "test"):
            for child in ("images", "annfiles"):
                if not (ROOTS[task] / split / child).is_dir():
                    raise FileNotFoundError(ROOTS[task] / split / child)
        return {"task": task, "root": str(ROOTS[task]), "classes": CLASSES[task]}
    return _prepare(task)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dump(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    tmp.replace(p)


def _prepare(task):
    out = output(task)
    seal = out / "manifest.json"
    if seal.exists():
        manifest = json.loads(seal.read_text())
        for name, sha in manifest["files"].items():
            if digest(out / name) != sha:
                raise ValueError("Prepared manifest changed: " + name)
        return manifest
    out.mkdir(parents=True, exist_ok=True)
    source = ROOTS[task]
    records = {}
    extra = {}
    if task == "sardet":
        for split, path in [
            ("train", source / "Annotations/train.json"),
            ("val", source / "Annotations/val.json"),
            ("test", source / "test.json"),
        ]:
            d = json.loads(path.read_text())
            assert [
                c["name"] for c in sorted(d["categories"], key=lambda x: x["id"])
            ] == CLASSES[task]
            files = {
                p.name for p in (source / "JPEGImages" / split).iterdir() if p.is_file()
            }
            if any(Path(i["file_name"]).name not in files for i in d["images"]):
                raise ValueError("Missing SARDet images")
            for i in d["images"]:
                i["file_name"] = str(
                    source / "JPEGImages" / split / Path(i["file_name"]).name
                )
            dump(out / (split + ".json"), d)
            records[split] = len(d["images"])
            extra[split + "_boxes"] = len(d["annotations"])
    elif task == "m4sar":
        for split in ["train", "val", "test"]:
            images = sorted((source / "images" / split).glob("*.jpg"))

            def one(p):
                with Image.open(p) as im:
                    width, height = im.size
                f = source / "labels" / split / (p.stem + ".txt")
                raw = f.read_text()
                polys = []
                labels = []
                for line in raw.splitlines():
                    if not line.strip():
                        continue
                    v = line.split()
                    assert len(v) == 9, (f, line)
                    label = int(v[0])
                    xy = np.array(v[1:], dtype=float)
                    assert 0 <= label < 6 and np.isfinite(xy).all(), f
                    polys.append((xy * np.array([width, height] * 4)).tolist())
                    labels.append(label)
                return dict(
                    id=p.stem,
                    filename=str(p),
                    width=width,
                    height=height,
                    polygons=polys,
                    labels=labels,
                )

            with concurrent.futures.ThreadPoolExecutor(16) as pool:
                rows = list(pool.map(one, images))
            dump(out / (split + ".json"), rows)
            records[split] = len(rows)
            extra[split + "_boxes"] = sum(len(r["labels"]) for r in rows)
        extra["box_policy"] = (
            "Original quadrilaterals retained, including corners outside image bounds"
        )
        extra["class_names_status"] = (
            "numeric official IDs retained; semantic name mapping not supplied locally"
        )
    elif task == "earthmap":
        from .earthmap import inventory, RELEASE

        splits, audit = inventory(source)
        for split, rows in splits.items():
            dump(out / (split + ".json"), rows)
            records[split] = len(rows)
        dump(out / "source_audit.json", audit)
        extra.update(
            data_release=RELEASE,
            official_release="https://zenodo.org/records/14950559",
            evaluation_protocol="all 4333 pseudo-label Train; 490 official Test as Val for test_monitor; 210 official Val retained separately",
            train_label_kind="pseudo",
            val_label_kind="official",
            test_label_kind="official",
            labels=audit["label_mapping"],
            cross_split_decoded_sar_duplicates=audit[
                "cross_split_decoded_sar_duplicates"
            ],
        )
    elif task == "airpol":
        for split in ["train", "val"]:
            rows = []
            directory = source / split / "hh"
            for p in sorted(directory.glob("*_hh_amp.tiff")):
                ann = source / split / "gt" / p.name.replace("_hh_amp", "")
                for pol in ["hv", "vv"]:
                    assert (
                        source / split / pol / p.name.replace("_hh_", f"_{pol}_")
                    ).is_file()
                assert ann.is_file(), ann
                rows.append(
                    dict(
                        id=p.stem,
                        filename=str(p),
                        ann=str(ann) if ann.exists() else None,
                    )
                )
            dump(out / (split + ".json"), rows)
            records[split] = len(rows)
        extra["evaluation_protocol"] = (
            "published train/val; no independent test supplied"
        )
    else:
        scenes = sorted((source / "sar").glob("*.tif"))
        random.Random(42).shuffle(scenes)
        extra["scene_split"] = {
            s: [p.name for p in part]
            for s, part in [
                ("train", scenes[:60]),
                ("val", scenes[60:80]),
                ("test", scenes[80:]),
            ]
        }
        for split, names in extra["scene_split"].items():
            rows = []
            for name in names:
                image = np.array(Image.open(source / "sar" / name))
                label = np.array(Image.open(source / "lbl" / name))
                assert image.shape == label.shape
                assert set(np.unique(label)) <= set(range(0, 71, 10))
                mapped = np.full(label.shape, 255, np.uint8)
                for k in range(1, 8):
                    mapped[label == 10 * k] = k - 1
                a = out / "arrays" / (Path(name).stem + "_sar.npy")
                b = a.with_name(Path(name).stem + "_label.npy")
                a.parent.mkdir(exist_ok=True)
                np.save(a, image)
                np.save(b, mapped)
                h, w = image.shape
                for y in range(0, h - 255, 256):
                    for x in range(0, w - 255, 256):
                        rows.append(
                            dict(
                                id=f"{Path(name).stem}_{y}_{x}",
                                filename=str(a),
                                ann=str(b),
                                window=[x, y, 256, 256],
                            )
                        )
            dump(out / (split + ".json"), rows)
            records[split] = len(rows)
        extra.update(
            evaluation_protocol="scene shuffle seed42 60/20/20, floor-grid 256 tiles",
            labels="official lbl: 10..70 -> 0..6, 0 -> ignore255; predict directory is NOT ground truth",
            edge_policy="discard incomplete boundary tiles as reference script",
        )
    files = {p.name: digest(p) for p in out.glob("*.json") if p.name != "manifest.json"}
    result = dict(
        task=task,
        root=str(source),
        classes=CLASSES[task],
        counts=records,
        files=files,
        reference_revision=REVISION,
        **extra,
    )
    dump(seal, result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=CLASSES)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.task, args.source, args.output)
