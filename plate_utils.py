"""
plate_utils.py — Shared plate-text formatting, geometry, and image-quality
helpers used by Stage 5, Stage 6, and Stage 7.

WHY THIS FILE EXISTS
─────────────────────
license_complies_format / format_license previously existed as THREE
independent copies (stage6_worker_pool.py, stage7_temporal_fusion.py,
main_pipeline.py) — already showing drift (stage7's format_license used a
dynamic `len(text)` loop while stage6/main used a hardcoded `range(7)`).
Sharpness (Laplacian variance) was duplicated between stage5 and stage6.
IoA-based plate/vehicle association is new (previously stage6 used strict
containment, contradicting Slide 5's "IoA ≥ 50%" panel-response promise).
Centralizing avoids the two copies silently disagreeing again.
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

import cv2
import numpy as np

BBox = Tuple[int, int, int, int]

# ── OCR confusion tables ──────────────────────────────────────────────────────
CHAR_TO_INT = {'O': '0', 'D': '0', 'Q': '0', 'I': '1', 'L': '1', 'Z': '2', 'J': '3', 'A': '4', 'S': '5', 'G': '6', 'B': '8'}
INT_TO_CHAR = {'0': 'O', '1': 'I', '2': 'Z', '3': 'J', '4': 'A', '5': 'S', '6': 'G', '7': 'T', '8': 'B'}

# ── Indian vehicle registration plate formats & State Codes ────────────────────
INDIAN_STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CH", "CG", "DD", "DN", "DL",
    "GA", "GJ", "HR", "HP", "JK", "JH", "KA", "KL", "LA", "LD",
    "MP", "MH", "MN", "ML", "MZ", "NL", "OD", "PY", "PB", "RJ",
    "SK", "TN", "TS", "TR", "UP", "UK", "WB"
}

STATE_ALIASES = {
    "UA": "UK", "OR": "OD", "CT": "CG", "DH": "DD",
    "TZ": "TS", "VA": "KA", "LZ": "KL", "FK": "KA", "OA": "AP",
    "BA": "KA", "KK": "KA", "WS": "TS", "ES": "TS", "JS": "TS",
    "RA": "KA", "KO": "KA", "KI": "KA", "TA": "TS", "RO": "KA",
    "RS": "TS", "JJ": "GJ", "JA": "KA", "LU": "KL", "ZA": "KA",
    "AA": "AP", "OS": "OD", "OO": "OD", "IP": "AP", "AJ": "AP",
    "AT": "AP", "PO": "PB", "WO": "WB", "WI": "WB", "MS": "MH",
}


def levenshtein_dist(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein_dist(s2, s1)
    if len(s2) == 0:
        return len(s1)
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def fuzzy_match_state_code(code: str) -> str:
    """Matches and snaps a 2-character state prefix to the closest valid Indian state/UT code."""
    if not code or len(code) != 2:
        return code
    code = code.upper()
    if code in INDIAN_STATE_CODES:
        return code
    if code in STATE_ALIASES:
        return STATE_ALIASES[code]

    # Find closest valid state code with edit distance == 1
    best_match = code
    min_dist = 99
    for valid_code in sorted(INDIAN_STATE_CODES):
        d = levenshtein_dist(code, valid_code)
        if d < min_dist:
            min_dist = d
            best_match = valid_code

    if min_dist <= 1:
        return best_match
    return code


def soft_format_indian_plate(text: str) -> str:
    """
    Applies heuristic positional character correction without ever discarding
    or rejecting the plate string.
    - Position 0..1 (State Code): forces digits/confusions to letters & snaps to valid State Code.
    - Position -4..end (Registration number): forces letters/confusions to digits.
    - Position 2..3 (RTO code): forces letters/confusions to digits.
    - Remaining middle characters (Series): forces digits/confusions to letters.
    """
    if not text or len(text) < 7:
        return text

    chars = list(text)
    n = len(chars)

    # 1. State code (First 2 characters -> Letters & Fuzzy match)
    chars[0] = INT_TO_CHAR.get(chars[0], chars[0])
    chars[1] = INT_TO_CHAR.get(chars[1], chars[1])
    snapped_state = fuzzy_match_state_code("".join(chars[:2]))
    chars[0] = snapped_state[0]
    chars[1] = snapped_state[1]

    # 2. Last 4 characters (Registration number -> Digits)
    for i in range(max(2, n - 4), n):
        chars[i] = CHAR_TO_INT.get(chars[i], chars[i])

    # 3. If standard 9 or 10 character plate:
    if n in (9, 10):
        # Position 2: RTO code first digit -> Digit
        chars[2] = CHAR_TO_INT.get(chars[2], chars[2])
        if n == 10:
            # Position 3: RTO code second digit -> Digit
            chars[3] = CHAR_TO_INT.get(chars[3], chars[3])
            # Positions 4..5: Series -> Letters
            for i in range(4, n - 4):
                chars[i] = INT_TO_CHAR.get(chars[i], chars[i])
        elif n == 9:
            # 9-char format: either 2-digit RTO + 1-letter series, or 1-digit RTO + 2-letter series
            if chars[3] in '0123456789' or chars[3] in CHAR_TO_INT:
                chars[3] = CHAR_TO_INT.get(chars[3], chars[3])
                for i in range(4, n - 4):
                    chars[i] = INT_TO_CHAR.get(chars[i], chars[i])
            else:
                for i in range(3, n - 4):
                    chars[i] = INT_TO_CHAR.get(chars[i], chars[i])

    return "".join(chars)


def clean_ocr_text(raw_text: str) -> str:
    return raw_text.upper().replace(" ", "").replace("-", "")


def laplacian_sharpness(crop: np.ndarray) -> float:
    """Higher = sharper. Used to drop blurry/occluded frames before OCR."""
    if crop is None or crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def plate_edge_density(plate_crop: np.ndarray) -> float:
    """
    Computes the proportion of Canny edge pixels in the plate crop.
    Empty bumpers/smooth plastic have near-zero edge density (< 0.02),
    whereas real license plates with characters have edge density > 0.035.
    """
    if plate_crop is None or plate_crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY) if plate_crop.ndim == 3 else plate_crop
    edges = cv2.Canny(gray, 50, 150)
    return float(np.count_nonzero(edges) / max(1, edges.size))


def extract_plate_crop(
    frame_entry,
    padding: Optional[int] = None,
    padding_ratio: float = 0.08,
    min_padding: int = 4,
    max_padding: int = 14,
) -> Optional[np.ndarray]:
    """Extract proportionally padded plate crop from a buffered FrameEntry ROI."""
    roi = frame_entry.full_frame
    plate_bbox = frame_entry.plate_bbox
    if roi is None or roi.size == 0 or plate_bbox is None:
        return None

    ox, oy = frame_entry.roi_offset
    px1, py1, px2, py2 = plate_bbox
    rh, rw = roi.shape[:2]

    lx1 = max(0, px1 - ox)
    ly1 = max(0, py1 - oy)
    lx2 = min(rw, px2 - ox)
    ly2 = min(rh, py2 - oy)

    if lx2 <= lx1 or ly2 <= ly1:
        return None

    if padding is None:
        plate_h = max(1, py2 - py1)
        pad = max(min_padding, min(max_padding, int(round(plate_h * padding_ratio))))
    else:
        pad = padding

    lx1 = max(0, lx1 - pad)
    ly1 = max(0, ly1 - pad)
    lx2 = min(rw, lx2 + pad)
    ly2 = min(rh, ly2 + pad)

    return roi[ly1:ly2, lx1:lx2].copy()


# ── Geometry ───────────────────────────────────────────────────────────────────

def expand_bbox(box: BBox, ratio: float, frame_shape) -> BBox:
    """
    Expand `box` outward by `ratio` * box_height on every side, clamped to
    frame bounds. Used to give the vehicle box some slack for the
    plate-association IoA test, since vehicle-detector boxes are frequently
    a bit too tight to fully contain the plate region (see config.py's
    VEHICLE_BBOX_ASSOC_EXPAND comment). Never used for cropping/storage —
    only for the membership test.
    """
    x1, y1, x2, y2 = box
    h = max(1, y2 - y1)
    pad = int(round(h * ratio))
    fh, fw = frame_shape[:2]
    return (
        max(0, x1 - pad),
        max(0, y1 - pad),
        min(fw, x2 + pad),
        min(fh, y2 + pad),
    )


def intersection_over_area(inner_box: BBox, outer_box: BBox) -> float:
    """
    Intersection-over-Area of `inner_box` (e.g. the plate bbox) against
    `outer_box` (e.g. the vehicle bbox): what fraction of inner_box's own
    area overlaps outer_box. Range [0, 1].

    This is the association rule promised on Slide 5 ("associating plates to
    vehicles mathematically via Intersection-over-Area (IoA >= 50%)"). It's
    deliberately not IoU: a small plate box sitting entirely within a much
    larger vehicle box should score 1.0, not be penalized for the size
    mismatch the way IoU would. It's also deliberately not strict
    containment (px1 > vx1 and ... and px2 < vx2), which was the previous
    stage6 behaviour and fails outright whenever the plate detector's box
    pokes even one pixel outside a (frequently slightly-too-tight) vehicle
    box.
    """
    ix1 = max(inner_box[0], outer_box[0])
    iy1 = max(inner_box[1], outer_box[1])
    ix2 = min(inner_box[2], outer_box[2])
    iy2 = min(inner_box[3], outer_box[3])

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    intersection = iw * ih

    inner_area = max(1, (inner_box[2] - inner_box[0]) * (inner_box[3] - inner_box[1]))
    return intersection / inner_area
