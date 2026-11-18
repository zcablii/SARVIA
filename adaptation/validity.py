"""Explicit SARLO source-trust admission; assumptions are never measured masks."""

from __future__ import annotations

import hashlib
import json
import math
import re


POLICY = "official_release_assumed_valid"
METHOD = "sarlo_official_release_assumption"
AUTHORIZATION = "official_release_validity_policy"


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def assumed_receipt(shape, *, archive_sha256, member_sha256, revision, modality="sar"):
    shape = [int(v) for v in shape]
    if len(shape) != 2 or min(shape) < 1 or modality not in ("sar", "optical"):
        raise ValueError("Expected a positive two-dimensional SARLO image")
    for value in (archive_sha256, member_sha256):
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError(
                "Source-trust admission still requires pinned source/member hashes"
            )
    total = math.prod(shape)
    receipt = dict(
        method=METHOD,
        policy=POLICY,
        authorization=AUTHORIZATION,
        source_kind="sarlo",
        modality=modality,
        shape=shape,
        total_pixels=total,
        valid_pixels=total,
        valid_fraction=1.0,
        assumed=True,
        measured_valid_fraction=None,
        acquisition_footprint_verified=False,
        mask_sha256=None,
        source_archive_sha256=archive_sha256,
        source_member_sha256=member_sha256,
        source_revision=revision,
        human_review_status="pending",
        scope="assumed_official_release_pixels",
    )
    receipt["assumption_sha256"] = _digest(receipt)
    return receipt


def is_assumed_valid(receipt, dataset_id, modality="sar"):
    if not isinstance(receipt, dict) or dataset_id != "sarlo":
        return False
    if (
        receipt.get("method") != METHOD
        or receipt.get("policy") != POLICY
        or receipt.get("authorization") != AUTHORIZATION
        or receipt.get("source_kind") != "sarlo"
        or receipt.get("modality") != modality
        or receipt.get("assumed") is not True
        or receipt.get("measured_valid_fraction") is not None
        or receipt.get("acquisition_footprint_verified") is not False
        or receipt.get("mask_sha256") is not None
    ):
        return False
    return receipt.get("assumption_sha256") == _digest(
        {k: v for k, v in receipt.items() if k != "assumption_sha256"}
    )


PAIR_POLICY = "official_release_assumed_common_grid"
