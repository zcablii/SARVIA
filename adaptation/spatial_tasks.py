"""Pixel-derived spatial tasks following Spatial-SSRL, arXiv:2510.27606.

Patch ordering retains this repository's original-reference protocol. Flip and
inpainting follow section 3.1.1 and Appendices A.3/A.4, with explicit 1-based
answers. Coordinates are always zero-based, half-open PIL (left, top, right,
bottom) boxes. No raw SAR values, labels, or external models are consulted.
"""

from __future__ import annotations
import json
import math
import numpy as np
from PIL import Image

INPAINTING_DISTRACTOR_TYPES = (
    "interior",
    "exterior_025",
    "exterior_050",
    "rotate_cw_90",
    "rotate_ccw_90",
)
SPATIAL_PROMPTS = {
    "reference_patch_order_9": "Image 1 is the original; image 2 has its 3×3 patches shuffled. Number positions 1–9 left-to-right, top-to-bottom. Return only a JSON list of image-2 positions that reconstruct image 1 in that order.",
    "flipped_patch_recognition": 'One patch in this 2×2 grid is flipped. Number patches 1–4 left-to-right, top-to-bottom. Identify the patch and flip: vertical swaps top/bottom; horizontal swaps left/right. Return only JSON [patch_index, "vertical" or "horizontal"].',
    "cropped_patch_inpainting": "Fill the black square in image 1 using candidates 1–4 (images 2–5), without rotating or resizing them. Which patch fits? Answer only 1, 2, 3, or 4.",
}


def reference_patch_order_9(
    image: Image.Image, rng: np.random.Generator
) -> dict | None:
    """Use nine equal patches; center-crop excess border pixels without resize."""
    if min(image.size) < 3:
        raise ValueError("Nine-patch image dimensions must be at least 3.")
    width, height = (image.width // 3 * 3, image.height // 3 * 3)
    left, top = ((image.width - width) // 2, (image.height - height) // 2)
    box = [left, top, left + width, top + height]
    reference = image.convert("RGB").crop(box)
    pixels = np.asarray(reference)
    tw, th = (width // 3, height // 3)
    pieces = [
        pixels[row * th : (row + 1) * th, col * tw : (col + 1) * tw]
        for row in range(3)
        for col in range(3)
    ]
    if len({part.tobytes() for part in pieces}) != 9:
        return None
    order = rng.permutation(9)
    if np.array_equal(order, np.arange(9)):
        order = np.roll(order, 1)
    shuffled = np.concatenate(
        [
            np.concatenate([pieces[order[row * 3 + col]] for col in range(3)], axis=1)
            for row in range(3)
        ],
        axis=0,
    )
    answer = (np.argsort(order) + 1).tolist()
    return {
        "images": [reference, Image.fromarray(shuffled)],
        "prompt": SPATIAL_PROMPTS["reference_patch_order_9"],
        "answer": json.dumps(answer),
        "operations": {
            "grid": [3, 3],
            "source_image_size": list(image.size),
            "center_crop_box_xyxy": box,
            "tile_size": [tw, th],
            "center_crop_policy": "largest_divisible_by_3_center_crop_no_resize",
            "indexing": "one_based_row_major",
            "shuffled_original_patches": (order + 1).tolist(),
            "answer_original_order_shuffled_positions": answer,
        },
    }


def flipped_patch_recognition(
    image: Image.Image, rng: np.random.Generator
) -> dict | None:
    """Flip one uniformly selected 2x2 patch; reject invisible/ambiguous flips."""
    if min(image.size) < 2 or image.width % 2 or image.height % 2:
        raise ValueError("Flipped-patch image dimensions must be positive and even.")
    pixels = np.asarray(image.convert("RGB"))
    index = int(rng.integers(0, 4))
    axis = int(rng.integers(0, 2))
    direction = "vertical" if axis == 0 else "horizontal"
    tw, th = (image.width // 2, image.height // 2)
    x, y = (index % 2 * tw, index // 2 * th)
    patch = pixels[y : y + th, x : x + tw]
    vertical, horizontal = (patch[::-1], patch[:, ::-1])
    flipped = vertical if axis == 0 else horizontal
    if np.array_equal(patch, flipped) or np.array_equal(vertical, horizontal):
        return None
    modified = pixels.copy()
    modified[y : y + th, x : x + tw] = flipped
    answer = [index + 1, direction]
    return {
        "images": [Image.fromarray(modified)],
        "prompt": SPATIAL_PROMPTS["flipped_patch_recognition"],
        "answer": json.dumps(answer),
        "operations": {
            "grid": [2, 2],
            "source_image_size": list(image.size),
            "indexing": "one_based_row_major",
            "patch_index": index + 1,
            "patch_box_xyxy": [x, y, x + tw, y + th],
            "direction": direction,
            "flip_axis": axis,
            "target": answer,
            "patch_sampling": "uniform_over_four",
            "direction_probability_before_rejection": {
                "vertical": 0.5,
                "horizontal": 0.5,
            },
        },
    }


def _inpainting_candidate(image: Image.Image, box: list[int], kind: str):
    """Return a same-size candidate and enough geometry to reconstruct its pixels."""
    x0, y0, x1, y1 = box
    side = x1 - x0
    region = list(box)
    theta, turns, resample = (None, 0, "none")
    if kind == "interior":
        inner_side = side // 2
        offset = (side - inner_side) // 2
        region = [
            x0 + offset,
            y0 + offset,
            x0 + offset + inner_side,
            y0 + offset + inner_side,
        ]
        resample = "bilinear"
    elif kind in ("exterior_025", "exterior_050"):
        theta = 0.25 if kind == "exterior_025" else 0.5
        region = [
            max(0, math.floor(x0 - theta * side)),
            max(0, math.floor(y0 - theta * side)),
            min(image.width, math.ceil(x1 + theta * side)),
            min(image.height, math.ceil(y1 + theta * side)),
        ]
        resample = "bilinear"
    elif kind in ("rotate_cw_90", "rotate_ccw_90"):
        turns = -1 if kind == "rotate_cw_90" else 1
    candidate = image.crop(region)
    original_size = list(candidate.size)
    if resample == "bilinear":
        candidate = candidate.resize((side, side), Image.Resampling.BILINEAR)
    elif turns:
        candidate = Image.fromarray(np.rot90(np.asarray(candidate), turns).copy())
    return (
        candidate,
        {
            "kind": kind,
            "source_box_xyxy": region,
            "resize_from_size": original_size,
            "resize_to_size": [side, side],
            "resample": resample,
            "theta": theta,
            "quarter_turns_ccw": turns,
        },
    )


def cropped_patch_inpainting(
    image: Image.Image, rng: np.random.Generator, max_attempts: int = 32
) -> dict | None:
    """Mask half the shorter side and sample 3 of Appendix A.4's 5 distractors.

    Each attempt draws an independent uniform crop origin and three methods without
    replacement. Reject any invisible mask, unchanged distractor, or duplicate
    candidate, then retry at most max_attempts times. Probabilities are pre-rejection.
    """
    if (
        isinstance(max_attempts, (bool, np.bool_))
        or not isinstance(max_attempts, (int, np.integer))
        or (not 1 <= max_attempts <= 128)
    ):
        raise ValueError("max_attempts must be an integer in [1,128].")
    if min(image.size) < 4:
        raise ValueError("Inpainting image dimensions must be at least 4.")
    image = image.convert("RGB")
    side = min(image.size) // 2
    for attempt in range(int(max_attempts)):
        x = int(rng.integers(0, image.width - side + 1))
        y = int(rng.integers(0, image.height - side + 1))
        box = [x, y, x + side, y + side]
        methods = [
            INPAINTING_DISTRACTOR_TYPES[int(i)]
            for i in rng.choice(len(INPAINTING_DISTRACTOR_TYPES), size=3, replace=False)
        ]
        candidates_and_info = [
            _inpainting_candidate(image, box, kind) for kind in ["original", *methods]
        ]
        candidates = [item[0] for item in candidates_and_info]
        if (
            not np.any(np.asarray(candidates[0]))
            or len({im.tobytes() for im in candidates}) != 4
        ):
            continue
        order = rng.permutation(4)
        answer = int(np.flatnonzero(order == 0)[0]) + 1
        masked = np.asarray(image).copy()
        masked[y : y + side, x : x + side] = 0
        return {
            "images": [Image.fromarray(masked), *[candidates[int(i)] for i in order]],
            "prompt": SPATIAL_PROMPTS["cropped_patch_inpainting"],
            "answer": str(answer),
            "operations": {
                "source_image_size": list(image.size),
                "crop_box": box,
                "patch_size": [side, side],
                "mask_color": [0, 0, 0],
                "patch_size_policy": "floor_half_shorter_side",
                "interior_rounding": "floor_half_side_centered_with_floor_offset",
                "exterior_rounding": "floor_lower_ceil_upper_then_clip_to_image",
                "candidate_order_original_then_distractors": order.tolist(),
                "source_candidate_position": answer,
                "distractor_types": methods,
                "candidate_transforms": [candidates_and_info[int(i)][1] for i in order],
                "distractor_sampling": "three_of_five_uniform_without_replacement",
                "method_probability_per_draw_before_rejection": 0.2,
                "attempts_used": attempt + 1,
                "max_attempts": int(max_attempts),
            },
        }
    return None
