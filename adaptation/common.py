import hashlib
import numpy as np


class TaskUnavailableError(ValueError):
    pass


def _rng(seed: int, identity: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{identity}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))
