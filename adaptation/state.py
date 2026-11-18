"""Durable, identity-bound sampling journals; independent of data generation.

The checkpoint chosen by the trainer is authoritative. ``latest.json`` is an
audit head, not a substitute for a model/optimizer checkpoint. Resuming an older
checkpoint appends an explicit resume event without deleting later old history.

"""

from __future__ import annotations
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

SCHEMA = "sarvia_sampling_state"
VERSION = 1


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def content_hash(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _plain(value):
    return json.loads(canonical(value))


def _read(path):

    def reject_constant(value):
        raise ValueError("Nonfinite JSON value in sampling state: " + value)

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate sampling-state JSON key: " + key)
            result[key] = value
        return result

    return json.loads(
        Path(path).read_text(),
        parse_constant=reject_constant,
        object_pairs_hook=unique_object,
    )


def _fsync_directory(directory):
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path, value, *, immutable=False):
    """Durably publish a complete file and fsync its directory entry."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical(value) + b"\n"
    descriptor, temporary = tempfile.mkstemp(
        prefix="." + path.name + "-", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if immutable:
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_bytes() != payload:
                    raise ValueError(
                        "Refusing to rewrite immutable sampling state: " + str(path)
                    )
        else:
            os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def sampling_implementation_hashes():
    directory = Path(__file__).resolve().parent
    return {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ("sampling.py", "loss.py", "state.py")
    }


def make_binding(
    schedule, *, run_id, run_contract, release_identity, task_identity, details=None
):
    result = dict(
        run_id=run_id,
        run_contract=run_contract,
        release_identity=release_identity,
        task_identity=task_identity,
        schedule_contract=schedule.contract,
        implementation_sha256=sampling_implementation_hashes(),
        schedule=dict(
            total_steps=schedule.total_steps,
            batch_size=schedule.batch_size,
            accumulation_steps=schedule.accumulation_steps,
            world_size=schedule.world_size,
            window_steps=schedule.window_steps,
        ),
        details=details or {},
    )
    return validate_binding(result)


def validate_binding(binding):
    binding = _plain(binding)
    for key in (
        "run_id",
        "run_contract",
        "release_identity",
        "task_identity",
        "schedule_contract",
    ):
        if not isinstance(binding.get(key), str) or not binding[key].strip():
            raise ValueError("Sampling state requires a bound " + key)
    if binding.get("implementation_sha256") != sampling_implementation_hashes():
        raise ValueError(
            "Sampling implementation changed or was not bound; checkpoint belongs to another implementation"
        )
    dimensions = binding.get("schedule", {})
    for key in (
        "total_steps",
        "batch_size",
        "accumulation_steps",
        "world_size",
        "window_steps",
    ):
        if type(dimensions.get(key)) is not int or dimensions[key] < 1:
            raise ValueError(
                "Sampling state requires positive schedule dimension " + key
            )
    return binding


def validate_state(state, binding):
    """Check statistical and schedule invariants before mutating a live controller."""
    from adaptation.sampling import AdaptiveController, SamplingGroup
    import numpy as np

    state, binding = (_plain(state), validate_binding(binding))
    if (
        state.get("protocol") != "adaptive_windows_v1"
        or state.get("contract") != binding["schedule_contract"]
    ):
        raise ValueError(
            "Sampling state protocol or schedule contract does not match this run"
        )
    step, committed = (state.get("step"), state.get("committed_step"))
    window = binding["schedule"]["window_steps"]
    if (
        type(step) is not int
        or type(committed) is not int
        or (not 0 <= committed <= step)
        or (step > binding["schedule"]["total_steps"])
        or committed % window
        or (step >= committed + window)
    ):
        raise ValueError(
            "Sampling state has an invalid optimizer step or committed window"
        )
    saved = state.get("controller", {})
    try:
        groups = [SamplingGroup(**group) for group in saved["groups"]]
        controller = AdaptiveController(groups, saved["options"])
    except (KeyError, TypeError) as exc:
        raise ValueError("Malformed saved controller configuration") from exc
    if (
        saved.get("contract") != controller.contract
        or controller.options["window_steps"] != window
    ):
        raise ValueError("Saved controller contract/options are inconsistent")
    updates = saved.get("updates")
    if type(updates) is not int or updates != committed // window:
        raise ValueError("Controller update count disagrees with committed windows")
    if saved.get("base_probabilities") != controller.p0.tolist():
        raise ValueError("Saved base probabilities differ from the configured quotas")
    from .loss import validate_loss_statistics, validate_pending
    from types import SimpleNamespace

    validate_loss_statistics(
        saved.get("loss_statistics"), controller.keys, updates, controller.options
    )
    validate_pending(
        state, SimpleNamespace(controller=controller, **binding["schedule"])
    )

    def probabilities(value):
        p = np.asarray(value, dtype=np.float64)
        if (
            p.shape != controller.p0.shape
            or not np.all(np.isfinite(p))
            or np.any(p <= 0)
        ):
            raise ValueError("Malformed sampling probability vector")
        for indexes in controller.buckets.values():
            if not math.isclose(
                float(p[indexes].sum()),
                float(controller.p0[indexes].sum()),
                abs_tol=1e-10,
            ):
                raise ValueError("Sampling probability vector violates source quotas")
        if np.any(
            p < controller.options["exploration"] * controller.p0 - 1e-12
        ) or np.any(p > controller.options["max_base_ratio"] * controller.p0 + 1e-12):
            raise ValueError("Sampling probabilities violate configured bounds")
        return p

    current = probabilities(saved.get("probabilities"))
    windows = state.get("windows", {})
    if set(windows) != {str(k) for k in range(updates + 2)}:
        raise ValueError("Sampling state has missing or unexpected sealed windows")
    for key, recipe in windows.items():
        index = int(key)
        expected_version = max(0, index - 1)
        if (
            type(recipe.get("version")) is not int
            or recipe["version"] != expected_version
        ):
            raise ValueError("Sealed sampling window has the wrong controller version")
        p = probabilities(recipe.get("probabilities"))
        if index < 2 and (not np.array_equal(p, controller.p0)):
            raise ValueError(
                "Initial windows must preserve the unobserved base distribution"
            )
        if index == updates + 1 and (not np.array_equal(p, current)):
            raise ValueError(
                "Last sealed window differs from current controller probabilities"
            )
    return state


def _document(
    binding,
    state,
    *,
    kind,
    sequence,
    previous,
    simulated,
    observations=None,
    checkpoint=None,
):
    state = validate_state(state, binding)
    value = dict(
        schema=SCHEMA,
        version=VERSION,
        binding=binding,
        binding_sha256=content_hash(binding),
        simulated=simulated,
        event=dict(
            kind=kind,
            sequence=sequence,
            previous_sha256=previous,
            checkpoint_sha256=checkpoint,
        ),
        state=state,
        state_sha256=content_hash(state),
        observations=observations,
    )
    value["document_sha256"] = content_hash(value)
    return _plain(value)


def validate_document(document, binding, *, simulated=False, expected_step=None):
    document = _plain(document)
    binding = validate_binding(binding)
    if document.get("schema") != SCHEMA or document.get("version") != VERSION:
        raise ValueError(
            "Sampling state requires the versioned envelope; use a checkpoint written by this implementation"
        )
    claimed = document.get("document_sha256")
    if claimed != content_hash(
        {k: v for k, v in document.items() if k != "document_sha256"}
    ):
        raise ValueError("Sampling-state document content hash mismatch")
    if (
        document.get("binding", {}).get("implementation_sha256")
        != sampling_implementation_hashes()
    ):
        raise ValueError(
            "Sampling implementation differs from checkpoint; checkpoint belongs to another implementation"
        )
    if document.get("binding") != binding or document.get(
        "binding_sha256"
    ) != content_hash(binding):
        raise ValueError(
            "Sampling state belongs to a different run/release/task contract"
        )
    if document.get("simulated") is not simulated:
        raise ValueError(
            "Simulated sampling state cannot be restored as real training state"
        )
    if document.get("state_sha256") != content_hash(document.get("state")):
        raise ValueError("Sampling-state payload content hash mismatch")
    event = document.get("event", {})
    if type(event.get("sequence")) is not int or event["sequence"] < 0:
        raise ValueError("Invalid sampling event sequence")
    if event.get("kind") not in (
        "initialized",
        "controller_update",
        "checkpoint",
        "resume",
    ):
        raise ValueError("Unknown sampling event kind")
    for key in ("previous_sha256", "checkpoint_sha256"):
        value = event.get(key)
        if value is not None and (
            not isinstance(value, str)
            or len(value) != 64
            or any((c not in "0123456789abcdef" for c in value))
        ):
            raise ValueError("Invalid sampling event hash: " + key)
    if (event["sequence"] == 0) != (event.get("previous_sha256") is None):
        raise ValueError("Sampling event sequence disagrees with its predecessor")
    if event["kind"] in "resume" and event.get("checkpoint_sha256") is None:
        raise ValueError("Sampling resume must reference its selected checkpoint")
    state = validate_state(document["state"], binding)
    if event["kind"] == "initialized" and (
        event["sequence"] or state["step"] or state["controller"]["updates"]
    ):
        raise ValueError("Initialization must be an unobserved step-0 state")
    if event["kind"] == "controller_update":
        _validate_observations(state, document.get("observations"))
        dimensions = binding["schedule"]
        expected = (
            dimensions["window_steps"]
            * dimensions["batch_size"]
            * dimensions["accumulation_steps"]
            * dimensions["world_size"]
        )
        if (
            sum((o["loss_samples"] for o in document["observations"].values()))
            != expected
        ):
            raise ValueError("Loss observations do not cover the complete draw window")
        if state["step"] != state["committed_step"]:
            raise ValueError("Controller update is not at a committed window boundary")
    elif document.get("observations") is not None:
        raise ValueError("Only a controller update may contain measured observations")
    if expected_step is not None and (
        type(expected_step) is not int or state["step"] != expected_step
    ):
        raise ValueError("Sampling checkpoint and expected optimizer step disagree")
    return document


def _validate_observations(state, observations):
    from .loss import validate_totals

    if not isinstance(observations, dict) or set(observations) != set(
        state["controller"]["loss_statistics"]
    ):
        raise ValueError("Loss observations must cover every source/task group")
    for observation in observations.values():
        if set(observation) != {"loss_sum", "loss_square_sum", "loss_samples"}:
            raise ValueError("Unexpected loss observation fields")
        validate_totals(
            [
                [
                    observation["loss_sum"],
                    observation["loss_square_sum"],
                    observation["loss_samples"],
                ]
            ]
        )


def _validate_transition(old, state, kind, observations):
    """A checkpoint may advance draws; only a measured update may change EMA."""
    if kind in "resume":
        return
    if state["step"] < old["step"]:
        raise ValueError("Sampling step moved backwards without explicit resume")
    if kind == "controller_update":
        from adaptation.sampling import AdaptiveController, SamplingGroup

        if (
            state["controller"]["updates"] != old["controller"]["updates"] + 1
            or state["step"] != state["committed_step"]
        ):
            raise ValueError(
                "Controller updates must be recorded exactly once and in order"
            )
        _validate_observations(state, observations)
        from adaptation.loss import validate_totals
        import numpy as np

        keys = list(old["controller"]["loss_statistics"])
        totals = validate_totals(
            [
                [
                    observations[k]["loss_sum"],
                    observations[k]["loss_square_sum"],
                    observations[k]["loss_samples"],
                ]
                for k in keys
            ]
        )
        from adaptation.sampling import SamplingGroup

        ordered = [SamplingGroup(**g).key for g in old["controller"]["groups"]]
        prior = dict(zip(ordered, old["loss_pending"]))
        if np.any(totals + 1e-09 < np.asarray([prior[k] for k in keys])):
            raise ValueError("Loss update discarded checkpointed observations")
        previous = old["controller"]
        controller = AdaptiveController(
            [SamplingGroup(**g) for g in previous["groups"]], previous["options"]
        )
        controller.load_state_dict(previous)
        controller.update(
            observations, completed_windows=state["controller"]["updates"]
        )
        if _plain(controller.state_dict()) != state["controller"]:
            raise ValueError(
                "Controller state does not follow its recorded observations"
            )
        if any(
            (state["windows"].get(k) != value for k, value in old["windows"].items())
        ):
            raise ValueError("Cannot rewrite a sealed sampling window")
    else:
        if {k: v for k, v in state.items() if k not in ("step", "loss_pending")} != {
            k: v for k, v in old.items() if k not in ("step", "loss_pending")
        }:
            raise ValueError(
                "Checkpoint cannot introduce an unrecorded controller update or window change"
            )
        if "loss_pending" in state:
            import numpy as np

            if np.any(
                np.asarray(state["loss_pending"]) + 1e-09
                < np.asarray(old["loss_pending"])
            ):
                raise ValueError("Checkpoint discarded pending loss observations")


class SamplingStateStore:
    def __init__(self, directory, binding, *, simulated=False):
        if type(simulated) is not bool:
            raise ValueError("simulated must be boolean")
        self.directory = Path(directory)
        self.binding, self.simulated = (validate_binding(binding), simulated)
        self._verified_head = None

    @contextmanager
    def _lock(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / ".state.lock").open("a+b") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def _head(self, *, recover=False, verify_history=False):
        path = self.directory / "latest.json"
        head = (
            validate_document(_read(path), self.binding, simulated=self.simulated)
            if path.exists()
            else None
        )
        if head is not None:
            event = self.directory / "events" / f"{head['event']['sequence']:012d}.json"
            if not event.is_file() or _read(event) != head:
                raise ValueError(
                    "Latest sampling state is not backed by its immutable event"
                )
        event_paths = sorted((self.directory / "events").glob("*.json"))
        if [p.name for p in event_paths] != [
            f"{i:012d}.json" for i in range(len(event_paths))
        ]:
            raise ValueError("Sampling history has missing events or a historical fork")
        verified = None if verify_history else self._verified_head
        if verified is not None and (
            head is None or head["event"]["sequence"] < verified["event"]["sequence"]
        ):
            raise ValueError("Sampling history regressed or forked")
        first = 0 if verified is None else verified["event"]["sequence"] + 1
        if (
            verified is not None
            and head["event"]["sequence"] == verified["event"]["sequence"]
        ):
            if head != verified:
                raise ValueError("Sampling history forked at an existing event")
        published_sequence = -1 if head is None else head["event"]["sequence"]
        for sequence in range(first, len(event_paths)):
            candidate = validate_document(
                _read(event_paths[sequence]), self.binding, simulated=self.simulated
            )
            expected = None if verified is None else verified["document_sha256"]
            if (
                candidate["event"]["sequence"] != sequence
                or candidate["event"]["previous_sha256"] != expected
            ):
                raise ValueError("Broken sampling event chain")
            if verified is not None:
                _validate_transition(
                    verified["state"],
                    candidate["state"],
                    candidate["event"]["kind"],
                    candidate.get("observations"),
                )
            elif candidate["event"]["kind"] not in ("initialized", "resume"):
                raise ValueError(
                    "Sampling history must begin with initialization or explicit resume"
                )
            if sequence == published_sequence and candidate != head:
                raise ValueError(
                    "Latest sampling state does not belong to the event chain"
                )
            if sequence > published_sequence and (not recover):
                raise ValueError(
                    "Sampling history has an unpublished event; recovery is required"
                )
            verified = candidate
        if verified is not None and verified != head:
            atomic_json(path, verified)
        head = verified if verified is not None else head
        self._verified_head = head
        return head

    def _append(
        self, state, kind, *, observations=None, checkpoint=None, initial=False
    ):
        state = validate_state(state, self.binding)
        head = self._head(recover=True)
        if initial:
            if state["step"] != 0 or state["controller"]["updates"] != 0:
                raise ValueError("Initialization must be an unobserved step-0 state")
            if head is not None:
                if head["state"] == state and head["event"]["kind"] == "initialized":
                    return head
                raise ValueError(
                    "Existing sampling history requires explicit checkpoint resume"
                )
        elif head is None and kind not in "resume":
            raise ValueError(
                "Initialize sampling state before recording training progress"
            )
        if head is not None and kind not in "resume":
            _validate_transition(head["state"], state, kind, observations)
        sequence = 0 if head is None else head["event"]["sequence"] + 1
        document = _document(
            self.binding,
            state,
            kind=kind,
            sequence=sequence,
            previous=None if head is None else head["document_sha256"],
            simulated=self.simulated,
            observations=observations,
            checkpoint=checkpoint,
        )
        validate_document(document, self.binding, simulated=self.simulated)
        atomic_json(
            self.directory / "events" / f"{sequence:012d}.json",
            document,
            immutable=True,
        )
        atomic_json(self.directory / "latest.json", document)
        self._verified_head = document
        return document

    def initialize(self, state):
        with self._lock():
            return self._append(state, "initialized", initial=True)

    def audit(self):
        """Verify every event and repair only an interrupted latest publication."""
        with self._lock():
            return self._head(recover=True, verify_history=True)

    def record_update(self, state, *, observations):
        state = validate_state(state, self.binding)
        _validate_observations(state, observations)
        with self._lock():
            return self._append(
                state, "controller_update", observations=_plain(observations)
            )

    def save_checkpoint(self, path, state):
        path = Path(path)
        state = validate_state(state, self.binding)
        with self._lock():
            if path.exists():
                document = self.load_checkpoint(path, expected_step=state["step"])
                if document["state"] != state:
                    raise ValueError("Checkpoint already has different sampling state")
                return document
            document = self._append(state, "checkpoint")
            atomic_json(path, document, immutable=True)
            return document

    def load_checkpoint(self, path, *, expected_step):
        document = validate_document(
            _read(path),
            self.binding,
            simulated=self.simulated,
            expected_step=expected_step,
        )
        if document["event"]["kind"] != "checkpoint":
            raise ValueError(
                "Resume requires a sampling checkpoint, not latest/controller audit state"
            )
        return document

    def resume(self, checkpoint_document, *, expected_step):
        document = validate_document(
            checkpoint_document,
            self.binding,
            simulated=self.simulated,
            expected_step=expected_step,
        )
        if document["event"]["kind"] != "checkpoint":
            raise ValueError("Resume requires an explicitly selected checkpoint")
        with self._lock():
            head = self._head(recover=True, verify_history=True)
            if head is not None:
                event_path = (
                    self.directory
                    / "events"
                    / f"{document['event']['sequence']:012d}.json"
                )
                if not event_path.is_file() or _read(event_path) != document:
                    raise ValueError(
                        "Selected checkpoint belongs to a different sampling-history branch"
                    )
            return self._append(
                document["state"], "resume", checkpoint=document["document_sha256"]
            )
