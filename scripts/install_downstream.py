"""Build the pinned OpenMMLab operators against the active PyTorch/CUDA."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with urlopen("https://pypi.org/pypi/mmcv-full/1.7.0/json") as response:
        metadata = json.load(response)
    entry = next(row for row in metadata["urls"] if row["packagetype"] == "sdist")
    with urlopen(entry["url"]) as response:
        payload = response.read()
    expected = "464f6bdc46742ece7a6942cac8714d437faa28d27576b93bd3787d6e8c61801c"
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("MMCV source archive checksum mismatch")
    with tempfile.TemporaryDirectory(prefix="sarvia-build-") as temp:
        root = Path(temp)
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
            for member in archive.getmembers():
                path = (root / member.name).resolve()
                if not path.is_relative_to(root) or member.issym() or member.islnk():
                    raise ValueError("Unsafe source archive member")
            archive.extractall(root)
        source = root / "mmcv-full-1.7.0"
        setup = source / "setup.py"
        setup.write_text(setup.read_text().replace("-std=c++14", "-std=c++17"))
        env = dict(
            os.environ, MMCV_WITH_OPS="1", FORCE_CUDA="1", MAX_JOBS=str(args.jobs)
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-build-isolation",
                str(source),
            ],
            env=env,
            check=True,
        )
    requirements = Path(__file__).resolve().parents[1] / "downstream/requirements.txt"
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(requirements)], check=True
    )
    operators = Path(__file__).resolve().parents[1] / "sarvia/ops"
    subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        cwd=operators,
        env=dict(os.environ, MAX_JOBS=str(args.jobs), FORCE_CUDA="1"),
        check=True,
    )
    print(
        "Downstream dependencies installed. Use a separate environment for pretraining."
    )


if __name__ == "__main__":
    main()
