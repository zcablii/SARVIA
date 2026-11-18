import hashlib, json, os, sqlite3
from pathlib import Path
import numpy as np

_verified_catalogs = set()


def verify_catalog(directory, expected):
    path = Path(directory) / "catalog.sqlite"
    stat = path.stat()
    identity = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, expected)
    if identity not in _verified_catalogs:
        if sha256(path) != expected:
            raise ValueError("Dataset catalog checksum mismatch")
        _verified_catalogs.add(identity)


def dumps(value):
    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, Path):
            return str(item)
        raise TypeError(type(item).__name__)

    return json.dumps(
        value, default=convert, ensure_ascii=False, sort_keys=True, allow_nan=False
    )


def digest(value):
    return hashlib.sha256(dumps(value).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        stream.write(dumps(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_member(root, shard, descriptor, verify=False):
    root = Path(root).resolve()
    path = (root / shard).resolve()
    if not path.is_relative_to(root) or path.is_symlink():
        raise ValueError("Payload must be inside the self-contained release")
    with path.open("rb") as stream:
        stream.seek(descriptor["offset"])
        payload = stream.read(descriptor["size"])
    if len(payload) != descriptor["size"]:
        raise IOError("Truncated release payload")
    if verify and hashlib.sha256(payload).hexdigest() != descriptor["sha256"]:
        raise IOError("Release payload checksum mismatch")
    return payload


def connect(directory, readonly=True):
    if not readonly:
        raise ValueError("Training datasets are immutable")
    connection = sqlite3.connect(
        f"file:{Path(directory)}/catalog.sqlite?mode=ro", uri=True
    )
    connection.row_factory = sqlite3.Row
    return connection
