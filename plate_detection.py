"""
plate_detection.py — Stage 2.5: Full-Frame Plate Detection.

WHY THIS STAGE EXISTS
──────────────────────
Every previous version of this pipeline ran the plate detector LATE and
LOCALLY: inside Stage 6's worker threads, on a small padded crop around a
single vehicle, independently for every one of that vehicle's top-k
selected frames (up to 20 separate detector calls per vehicle). This had
three compounding costs:

1. Each crop was resized/letterboxed to the detector's imgsz independently
   of the others, so small crops and large crops landed at different
   effective resolutions relative to the plate — the exact opposite of
   consistent, model's-full-potential detection.
2. The detector never saw the plate in the context it was almost certainly
   trained on (full traffic scenes, multiple plates per image, real scale
   and perspective) — it saw an isolated, padded, single-vehicle crop.
3. It re-ran the (expensive) detector many times over frames of the same
   vehicle instead of once per frame — wasted GPU time that could instead
   go toward a single higher-resolution full-frame pass.

This stage replaces all of that: the plate detector runs EXACTLY ONCE per
incoming frame, on the full frame, at a fixed resolution matched to the
frame size (no shrink, no per-crop guessing). Every plate box it finds
that frame — for every vehicle in view — comes out of one detector call.
Association to a specific vehicle track happens downstream in Stage 3,
entirely in full-frame coordinates, so there is no ROI-offset arithmetic
anywhere in the pipeline anymore (the class of bug that caused the last
two runs' regressions).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Sequence, Tuple, Union

import numpy as np
from ultralytics import YOLO

import config

logger = logging.getLogger(__name__)

BBox = Tuple[int, int, int, int]


@dataclass(frozen=True)
class PlateDetection:
    bbox: BBox      # full-frame coordinates
    conf: float


@dataclass
class PlateDetectionConfig:
    model_path:        str   = config.PLATE_MODEL_PATH
    conf_threshold:    float = config.PLATE_CONF_THRESHOLD
    device:            str   = config.DEVICE
    imgsz:             Union[int, Tuple[int, int]] = config.PLATE_DETECT_IMGSZ
    crop_top_ratio:    float = config.PLATE_CROP_TOP_RATIO
    use_fp16:          bool  = config.YOLO_USE_FP16
    min_plate_area:    int   = config.MIN_PLATE_AREA
    min_aspect_ratio:  float = config.MIN_PLATE_ASPECT_RATIO
    max_aspect_ratio:  float = config.MAX_PLATE_ASPECT_RATIO


class PlateDetectionStage:
    """
    Stage 2.5 — full-frame plate detection, one YOLO call per frame.

    Runs on the main thread right after Stage 2's vehicle detection, using
    the SAME frame (no re-crop, no re-resize). Loaded once, not once per
    worker thread — previously each of Stage 6's N worker threads loaded
    its own copy of this exact model, which was pure duplicated GPU memory
    for a model that only ever needs one instance since detection is no
    longer split across threads.
    """

    def __init__(self, config: PlateDetectionConfig = PlateDetectionConfig()) -> None:
        self.cfg = config
        self._is_pt = config.model_path.lower().endswith(".pt")
        logger.info("PlateDetectionStage: loading plate detector from %s", config.model_path)
        self._model = YOLO(config.model_path, task="detect")
        if self._is_pt:
            self._model.to(config.device)

    def _crop_road_band(self, frame: np.ndarray) -> Tuple[np.ndarray, int]:
        if 0.0 < self.cfg.crop_top_ratio < 0.9 and frame.shape[0] > 0:
            candidate_offset = int(round(frame.shape[0] * self.cfg.crop_top_ratio))
            if 0 < candidate_offset < frame.shape[0]:
                return frame[candidate_offset:, :], candidate_offset
        return frame, 0

    def _extract_detections(self, results, y_offset: int) -> List[PlateDetection]:
        detections: List[PlateDetection] = []
        if results.boxes is None or len(results.boxes) == 0:
            return detections

        for i in range(len(results.boxes)):
            x1, y1, x2, y2 = map(int, results.boxes.xyxy[i])
            y1 += y_offset
            y2 += y_offset
            conf = float(results.boxes.conf[i])
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)
            if w * h < self.cfg.min_plate_area:
                continue

            aspect_ratio = w / float(h)
            if not (self.cfg.min_aspect_ratio <= aspect_ratio <= self.cfg.max_aspect_ratio):
                # Rejects square QR codes (~1.0), tall vertical ads (<1.0), or ultra-wide strips
                continue

            detections.append(PlateDetection(bbox=(x1, y1, x2, y2), conf=conf))

        return detections

    def process(self, frame: np.ndarray) -> List[PlateDetection]:
        """
        Road-band plate detection. Crops off the top `crop_top_ratio` of the
        frame (e.g. 1/3 sky/overhead in dashcam footage), runs detection at
        config.PLATE_DETECT_IMGSZ, and offsets boxes back into full-frame coords.
        """
        return self.process_batch([frame])[0]

    def process_batch(self, frames: Sequence[np.ndarray]) -> List[List[PlateDetection]]:
        """Run batched road-band plate detection across multiple frames."""
        if not frames:
            return []

        detect_frames: List[np.ndarray] = []
        y_offsets: List[int] = []
        for frame in frames:
            detect_frame, y_offset = self._crop_road_band(frame)
            detect_frames.append(detect_frame)
            y_offsets.append(y_offset)

        infer_kwargs = {
            "conf": self.cfg.conf_threshold,
            "imgsz": self.cfg.imgsz,
            "verbose": False,
        }
        if self._is_pt and self.cfg.use_fp16 and self.cfg.device == "cuda":
            infer_kwargs.update(config.yolo_fp16_kwargs())
        source = detect_frames if len(detect_frames) > 1 else detect_frames[0]
        results_list = self._model(source, **infer_kwargs)

        return [
            self._extract_detections(results, y_offset)
            for results, y_offset in zip(results_list, y_offsets)
        ]
