"""Indexed, immutable dataset loading with deterministic online task construction."""

from collections import OrderedDict
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
import hashlib, io, json, os, zipfile
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngImageFile
from .common import _rng, TaskUnavailableError
from .tasks import TASK_REGISTRY, validate_task_context
from . import multimodal_tasks, pair_tasks, interleaved_tasks
from .domain_tools import require_full_valid
from .io import connect, digest, read_member, sha256, verify_catalog
from .validity import PAIR_POLICY


class _MemberWindow:
    def __init__(self, path, descriptor):
        self.stream = Path(path).open("rb")
        self.start = descriptor["offset"]
        self.size = descriptor["size"]
        self.position = 0

    def seek(self, offset, whence=0):
        self.position = (
            offset
            if whence == 0
            else self.position + offset
            if whence == 1
            else self.size + offset
        )
        if not 0 <= self.position <= self.size:
            raise IOError("NPZ seek escapes retained member")
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        size = (
            self.size - self.position
            if size < 0
            else min(size, self.size - self.position)
        )
        self.stream.seek(self.start + self.position)
        data = self.stream.read(size)
        self.position += len(data)
        return data

    def seekable(self):
        return True

    def close(self):
        self.stream.close()


class CheckedPNG(PngImageFile):
    def load(self, *args, **kwargs):
        if not getattr(self, "_member_verified", False):
            read_member(
                self._release_directory,
                self._release_shard,
                self._release_descriptor,
                True,
            )
            self._member_verified = True
        return super().load(*args, **kwargs)


def deferred_png(directory, shard, descriptor):
    window = _MemberWindow(directory / shard, descriptor)
    try:
        image = Image.open(window)
    except Exception:
        window.close()
        raise
    if not isinstance(image, PngImageFile) or image.mode != "RGB":
        window.close()
        raise IOError("Published optical asset must be a canonical RGB PNG")
    image.__class__ = CheckedPNG
    image._release_directory = directory
    image._release_shard = shard
    image._release_descriptor = descriptor
    image._member_verified = False
    return image


class LazyRaw:
    """Read only the original NPY header until a task actually computes on SAR.

    Shape/dtype are real stored-header values. Materialization verifies the full
    NPZ member hash and retains native precision. No placeholder pixels exist.
    """

    def __init__(self, directory, shard, descriptor, extra_axis=False):
        self.directory, self.shard, self.descriptor = directory, shard, descriptor
        self.extra_axis = extra_axis
        self._value = None
        window = _MemberWindow(directory / shard, descriptor)
        try:
            with zipfile.ZipFile(window) as archive:
                if archive.namelist() != ["raw.npy"]:
                    raise IOError("Unexpected raw NPZ members")
                with archive.open("raw.npy") as member:
                    version = np.lib.format.read_magic(member)
                    if version == (1, 0):
                        shape, order, dtype = np.lib.format.read_array_header_1_0(
                            member
                        )
                    elif version == (2, 0):
                        shape, order, dtype = np.lib.format.read_array_header_2_0(
                            member
                        )
                    else:
                        raise IOError("Unsupported raw NPY header version")
        finally:
            window.close()
        if dtype.hasobject or len(shape) < 2:
            raise IOError("Invalid raw array header")
        self.native_shape = shape
        self.shape = (1, *shape) if extra_axis and len(shape) == 3 else shape
        self.dtype = dtype
        self.ndim = len(self.shape)
        self.nbytes = int(np.prod(self.shape)) * dtype.itemsize

    def __array__(self, dtype=None, copy=None):
        if self._value is None:
            with np.load(
                io.BytesIO(
                    read_member(self.directory, self.shard, self.descriptor, True)
                ),
                allow_pickle=False,
            ) as archive:
                value = archive["raw"]
            if value.shape != self.native_shape or value.dtype != self.dtype:
                raise IOError("Raw header changed during loading")
            if self.extra_axis and value.ndim == 3:
                value = value[None]
            value.setflags(write=False)
            self._value = value
        result = np.asarray(self._value, dtype=dtype)
        return result.copy() if copy else result


class CandidatePool(Sequence):
    def __init__(self, dataset, rowids, anchor=None, draw_key=None):
        self.dataset, self.rowids = dataset, rowids
        self.anchor, self.draw_key = anchor, draw_key
        self.views = {}

    def __len__(self):
        return len(self.rowids)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        rowid = int(self.rowids[index])
        if self.anchor is not None and rowid == self.anchor["release_rowid"]:
            return self.anchor
        if rowid not in self.views:
            chip = self.dataset.load_chip(rowid)
            window = (
                (self.anchor or {})
                .get("metadata", {})
                .get("spatial_view_transform", {})
                .get("native_window_size")
            )
            if window is not None:
                from .augment import augment

                rng = _rng(self.dataset.seed, f"{self.draw_key}:candidate:{rowid}")
                chip = augment(self.dataset, chip, rng, window_size=window)
            self.views[rowid] = chip
        return self.views[rowid]


class ReleaseDataset:
    def __init__(
        self, directory, split, length=None, recipe=None, optical_directory=None
    ):
        if split not in ("train", "val"):
            raise ValueError("Expected train or val split")
        self.directory = Path(directory).resolve()
        self.split = split
        self.optical_directory = (
            Path(optical_directory).resolve() if optical_directory else None
        )
        if (
            self.optical_directory is None
            or not (self.optical_directory / "manifest.json").is_file()
        ):
            raise FileNotFoundError(
                "Provide the optical companion directory with its manifest.json"
            )
        if (
            json.loads((self.optical_directory / "manifest.json").read_text()).get(
                "name"
            )
            != "SARVIA-Optical"
        ):
            raise ValueError("Expected the SARVIA optical companion")
        self.release = json.loads((self.directory / "manifest.json").read_text())
        if self.release["name"] != "SARVIA-Pretrain":
            raise ValueError("Expected SARVIA-Pretrain")
        verify_catalog(self.directory, self.release["catalog_sha256"])
        self.recipe = json.loads(
            Path(recipe or Path(__file__).with_name("tasks.json")).read_text()
        )
        self.config = self.recipe
        self.release_identity = self.release["catalog_sha256"]
        self.definition_identity = sha256(
            Path(recipe or Path(__file__).with_name("tasks.json"))
        )
        if self.definition_identity != self.release["recipe_sha256"]:
            raise ValueError("Task recipe differs from the prepared dataset indexes")
        self.pack_dir = self.directory
        path = self.directory / "tasks.json"
        if sha256(path) != self.release["task_index_sha256"]:
            raise ValueError("Task index manifest checksum mismatch")
        self.pack = json.loads(path.read_text())
        self.taskpack_manifest_sha256 = sha256(path)
        self.task_identity = digest(
            [self.definition_identity, self.taskpack_manifest_sha256]
        )
        self.taskpack_identity = self.task_identity
        self.seed = int(self.recipe.get("seed", 3407))
        self.options = {
            "val_samples_per_task": int(self.recipe.get("probes_per_group", 64))
        }
        self.cache_limit = int(self.recipe.get("cache_mb", 256)) * 1024**2
        self.db = None
        self.clear_cache()
        self.sources = []
        self.groups = []
        self.eligible = {}
        self.ids = []
        self.adaptive_groups = []
        for si, dataset_id in enumerate(sorted(self.release["sources"])):
            ids = np.asarray(
                [
                    r[0]
                    for r in self._db().execute(
                        "SELECT rowid FROM samples WHERE dataset_id=? AND split=? ORDER BY rowid",
                        (dataset_id, split),
                    )
                ],
                np.int64,
            )
            self.ids.append(ids)
            specs = deepcopy(
                self.recipe.get("sources", {})
                .get(dataset_id, {})
                .get("tasks", self.recipe["tasks"])
            )
            self.sources.append(dict(id=dataset_id, tasks=specs))
            for ti, spec in enumerate(specs):
                name = spec.get("builder", spec["name"])
                if name not in TASK_REGISTRY:
                    raise ValueError("Unknown task builder: " + name)
                key = self._group_key(si, ti)
                item = self.pack["groups"].get(key)
                if not item or not item["count"]:
                    continue
                path = self.directory / item["index"]
                if sha256(path) != item["sha256"]:
                    raise ValueError("Eligibility checksum mismatch")
                available = np.load(path, mmap_mode="r", allow_pickle=False)
                self.groups.append((si, ti))
                self.eligible[key] = available
                self.adaptive_groups.append(
                    dict(
                        dataset_id=dataset_id,
                        task=spec["name"],
                        family=spec.get("family", name),
                        difficulty=str(spec.get("difficulty", "default")),
                        group=(si, ti),
                        weight=float(spec.get("weight", 1)),
                        baseline=float(spec.get("baseline", 0)),
                        score_metric=spec.get("score_metric", "accuracy"),
                    )
                )
        self.length = (
            length
            if split == "train"
            else len(self.groups) * self.options["val_samples_per_task"]
        )
        if not isinstance(self.length, int) or self.length < 1:
            raise ValueError("Provide a positive training draw budget")

    def _read_image(self, row, name):
        descriptor = row["payload"][name]
        if descriptor.get("external") == "optical":
            if self.optical_directory is None:
                raise ValueError(
                    "Provide the optical companion directory or reconstruct the paired optical views first"
                )
            index = self.optical_directory / "catalog.sqlite"
            if index.is_file():
                import sqlite3

                manifest = json.loads(
                    (self.optical_directory / "manifest.json").read_text()
                )
                verify_catalog(self.optical_directory, manifest["catalog_sha256"])
                with sqlite3.connect(f"file:{index}?mode=ro", uri=True) as connection:
                    view = connection.execute(
                        "SELECT source_member_sha256,payload FROM views WHERE id=?",
                        (row["id"],),
                    ).fetchone()
                metadata = (
                    json.loads(row["metadata"])
                    if isinstance(row["metadata"], str)
                    else row["metadata"]
                )
                if (
                    view is None
                    or view[0] != metadata["provenance"]["members_sha256"]["optic.png"]
                ):
                    raise ValueError(
                        "Optical source does not match the official paired sample"
                    )
                descriptor = json.loads(view[1])[name]
            directory, shard = self.optical_directory, descriptor["shard"]
        else:
            directory, shard = self.directory, row["shard"]
        with Image.open(
            io.BytesIO(read_member(directory, shard, descriptor, True))
        ) as im:
            return im.convert("RGB")

    def load_chip(self, rowid):
        db = self._db()
        if rowid in self._cache:
            self._cache.move_to_end(rowid)
            return self._cache[rowid][0]
        row = db.execute(
            "SELECT * FROM samples WHERE rowid=? AND status='accepted' AND split=?",
            (rowid, self.split),
        ).fetchone()
        if row is None:
            raise ValueError("Candidate escapes its source split")
        row = dict(row)
        row["payload"] = json.loads(row["payload"])
        md = json.loads(row["metadata"])
        kind = md.get("raw_kind", "unknown")
        raw = LazyRaw(
            self.directory,
            row["shard"],
            row["payload"]["raw.npz"],
            extra_axis=kind == "terramesh_s1grd_db",
        )
        image = self._read_image(row, "sar.png")
        rendering = dict(md.get("rendering", {}))
        rendering.setdefault("polarization", "VV")
        if kind == "kurosiwo_slc":
            rendering.setdefault("temporal", "flood")
        kind = {"sarlo_complex": "complex_sar"}.get(kind, kind)
        if row["geometry"]:
            md["geometry"] = json.loads(row["geometry"])
        chip = dict(
            dataset_id=row["dataset_id"],
            row=dict(chip_id=row["id"], collect_id=row["scene_id"]),
            metadata=md,
            raw_sar=raw,
            array=raw,
            model_image=image,
            image=image,
            optical_image=None,
            raw_kind=kind,
            rendering=rendering,
            capabilities={"model_image", "raw_sar", kind, *md.get("capabilities", [])},
            raw_sar_path=None,
            source_image_path=None,
            raw_members=[],
            source_hashes={"raw": row["raw_hash"], "image": row["image_hash"]},
            sha256=row["raw_hash"],
            split=self.split,
            release_rowid=rowid,
        )
        if row["dataset_id"] == "sarlo":
            from .multimodal_tasks import pixel_hash

            item = md["official_display"]
            optical = self._read_image(row, "model_optical.png")
            binding = dict(
                policy=PAIR_POLICY,
                source_revision=item["source_revision"],
                sample_id=row["id"],
                sar_png_sha256=item["source_png_sha256"],
                source_archive_sha256=item["source_archive_sha256"],
                model_members=row["payload"],
                native_size=item["native_size"],
                model_size=list(image.size),
            )
            evidence = digest(binding)
            md.update(
                official_pair_assumption=binding,
                pair_registration_status="assumed",
                pair_geometry=dict(
                    status="assumed",
                    model="aligned_common_grid",
                    pair_kind="sar_optical",
                    image_size=list(image.size),
                    evidence_sha256=evidence,
                    policy=PAIR_POLICY,
                ),
                registration=dict(
                    status="assumed",
                    method="official_paired_grid_assumption",
                    policy=PAIR_POLICY,
                    max_error_pixels=None,
                    image_size=list(image.size),
                    evidence_sha256=evidence,
                    sar_pixel_sha256=pixel_hash(image),
                    optical_pixel_sha256=pixel_hash(optical),
                ),
                rendering=dict(
                    method="official_sar_png_resize",
                    source_png_sha256=item["source_png_sha256"],
                    original_size=item["native_size"],
                    size=list(image.size),
                    interpolation="PIL_BILINEAR",
                    physical_units=False,
                ),
            )
            chip.update(
                optical_image=optical,
                rendering=md["rendering"],
                native_model_image=self._read_image(row, "native_sar.png"),
                native_optical_image=self._read_image(row, "optical.png"),
            )
            chip["source_hashes"].update(
                image=pixel_hash(image), official_sar_png=item["source_png_sha256"]
            )
        require_full_valid(chip)
        size = raw.nbytes + sum(
            v.width * v.height * 3
            for k, v in chip.items()
            if k
            in (
                "model_image",
                "optical_image",
                "native_model_image",
                "native_optical_image",
            )
            and v is not None
        )
        while self._cache and self._cache_bytes + size > self.cache_limit:
            _, (_, old) = self._cache.popitem(last=False)
            self._cache_bytes -= old
        if size <= self.cache_limit:
            self._cache[rowid] = (chip, size)
            self._cache_bytes += size
        return chip

    def _db(self):
        if self._pid != os.getpid():
            self.clear_cache()
        if self.db is None:
            self.db = connect(self.directory, readonly=True)
            self.db.execute("PRAGMA temp_store=MEMORY")
            self.db.execute("PRAGMA cache_size=-65536")
        return self.db

    def clear_cache(self):
        if getattr(self, "db", None) is not None:
            self.db.close()
        self.db = None
        self._pid = os.getpid()
        self._cache, self._cache_bytes = OrderedDict(), 0

    def __getstate__(self):
        state = dict(self.__dict__)
        state.update(db=None, _cache=OrderedDict(), _cache_bytes=0, _pid=None)
        return state

    def _group_key(self, si, ti):
        return json.dumps(
            [self.split, self.sources[si]["id"], self.sources[si]["tasks"][ti]["name"]]
        )

    def __len__(self):
        return self.length

    def _pool(self, si, rowid, spec, rng, anchor=None, draw_key=None):
        chip = self.load_chip(rowid)
        name = spec.get("builder", spec["name"])
        if name in ("sar_pair_change", "sar_temporal_stability"):
            ids = [
                r[0]
                for r in self._db().execute(
                    "SELECT rowid FROM samples INDEXED BY samples_scene WHERE scene_id=? AND split=? AND status='accepted' AND dataset_id=? ORDER BY rowid",
                    (chip["row"]["collect_id"], self.split, chip["dataset_id"]),
                )
            ]
        else:
            population = self.eligible.get(
                self._group_key(si, self.sources[si]["tasks"].index(spec)), self.ids[si]
            )
            chosen = rng.choice(
                len(population),
                min(len(population), int(self.recipe.get("candidate_pool_size", 16))),
                replace=False,
            )
            ids = [
                rowid,
                *[int(population[i]) for i in chosen if int(population[i]) != rowid],
            ]
        return CandidatePool(self, ids, anchor=anchor, draw_key=draw_key)

    def sample(
        self,
        index,
        *,
        group=None,
        record_index=None,
        max_attempts=None,
        return_context=False,
        view_window=None,
    ):
        from .common import TaskUnavailableError

        if not isinstance(index, int) or not 0 <= index < self.length:
            raise IndexError(index)
        chooser = _rng(self.seed, f"sarpre:{self.split}:{index}:group")
        if group is None:
            if self.split != "train":
                group = self.groups[index // self.options["val_samples_per_task"]]
            else:
                # Preserve source coverage independently of how many variants it exposes.
                sources = sorted({g[0] for g in self.groups})
                si = sources[int(chooser.integers(len(sources)))]
                groups = [g for g in self.groups if g[0] == si]
                group = groups[int(chooser.integers(len(groups)))]
        si, ti = group
        spec = self.sources[si]["tasks"][ti]
        builder = spec.get("builder", spec["name"])
        available = self.eligible[self._group_key(si, ti)]
        draw_index = (
            index
            if self.split == "train"
            else index % self.options["val_samples_per_task"]
        )
        for attempt in range(max_attempts or int(self.recipe.get("max_attempts", 32))):
            key = f"sarpre:{self.split}:{draw_index}:{self.sources[si]['id']}:{spec['name']}:{attempt}"
            rng = _rng(self.seed, key)
            rowid = (
                int(available[int(rng.integers(len(available)))])
                if record_index is None
                else int(record_index)
            )
            chip = self.load_chip(rowid)
            from .augment import augment

            chip = augment(self, chip, rng, window_size=view_window)
            if builder.startswith("sar_") and chip["raw_kind"] not in (
                "kurosiwo_slc",
                "terramesh_s1grd_db",
                "complex_sar",
                "amplitude",
                "intensity",
                "db",
                "sar_display_uint8",
            ):
                raise TaskUnavailableError("Task requires a supported SAR value domain")
            multiview_kinds = {
                "sar_polarization_ratio": ("terramesh_s1grd_db",),
                "sar_cross_polarization_match": ("terramesh_s1grd_db", "kurosiwo_slc"),
                "sar_polarization_texture": ("terramesh_s1grd_db", "kurosiwo_slc"),
                "sar_pair_change": ("terramesh_s1grd_db",),
                "sar_temporal_stability": ("terramesh_s1grd_db",),
                "sar_reference_change": ("kurosiwo_slc",),
                "sar_low_return_persistence": ("kurosiwo_slc",),
                "sar_texture_change": ("kurosiwo_slc",),
                "sar_polarization_change": ("kurosiwo_slc",),
            }
            if (
                builder in multiview_kinds
                and chip["raw_kind"] not in multiview_kinds[builder]
            ):
                raise TaskUnavailableError(
                    "Task requires unavailable polarization or temporal observations"
                )
            if builder == "sar_region_extent" and not all(
                chip["metadata"].get(k) for k in ("row_spacing_m", "col_spacing_m")
            ):
                raise TaskUnavailableError("Task requires verified image-plane spacing")
            context = dict(
                chip,
                source=chip,
                pool=self._pool(si, rowid, spec, rng, anchor=chip, draw_key=key),
                rng=rng,
                options=dict(spec.get("options", {}), name=builder),
                config=self.recipe,
            )
            try:
                validate_task_context(builder, context)
            except ValueError as exc:
                raise TaskUnavailableError(
                    "Task capability unavailable: " + str(exc)
                ) from exc
            if len(context["pool"]) < TASK_REGISTRY[builder].min_pool_size:
                raise TaskUnavailableError(
                    "Insufficient candidates in this source/split"
                )
            task = TASK_REGISTRY[builder].builder(context)
            if task is None:
                continue
            used = [
                chip,
                *task.get("candidates", []),
                *[s for s in task.get("image_sources", []) if s is not None],
            ]
            receipts = []
            for candidate in used:
                require_full_valid(candidate)
                if (
                    candidate["split"] != self.split
                    or candidate["dataset_id"] != chip["dataset_id"]
                ):
                    raise ValueError("Candidate crossed a source/split boundary")
                receipts.append(
                    dict(
                        id=candidate["row"]["chip_id"],
                        hashes=candidate["source_hashes"],
                        view_transform=candidate["metadata"].get(
                            "spatial_view_transform"
                        ),
                    )
                )
            row = dict(
                messages=[
                    dict(
                        role="user",
                        content="<image>\n" * len(task["images"]) + task["prompt"],
                    ),
                    dict(role="assistant", content=task["answer"]),
                ],
                images=task["images"],
            )
            receipt = dict(
                index=index,
                split=self.split,
                dataset_id=chip["dataset_id"],
                task=spec["name"],
                task_type=builder,
                difficulty=str(spec.get("difficulty", "default")),
                draw_key=key,
                sources=receipts,
                answer=task["answer"],
                operations=dict(
                    task["operations"],
                    source_view_transform=chip["metadata"].get(
                        "spatial_view_transform"
                    ),
                ),
            )
            return (row, receipt, context) if return_context else (row, receipt)
        raise TaskUnavailableError(
            f"No unambiguous {self.split}/{chip['dataset_id']}/{spec['name']} draw; no task fallback"
        )

    def __getitem__(self, index):
        return self.sample(index)[0]
