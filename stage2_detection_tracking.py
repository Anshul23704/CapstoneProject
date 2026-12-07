from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set, Tuple
import numpy as np
import cv2
from ultralytics import YOLO
import supervision as sv

import config

logger = logging.getLogger(__name__)

BBox = Tuple[int, int, int, int]


@dataclass
class DetectionConfig:
    model_path: str = config.VEHICLE_MODEL_PATH
    conf_threshold: float = config.DETECTION_CONF_THRESHOLD
    iou_threshold: float = config.DETECTION_IOU_THRESHOLD
    imgsz: int = config.VEHICLE_DETECT_IMGSZ
    use_fp16: bool = config.YOLO_USE_FP16
    device: str = config.DEVICE
    max_frame_size: int = config.MAX_FRAME_SIZE
    # FIX: this used to be hardcoded to {2, 5, 7} inside _detect() while
    # main_pipeline.py independently hardcoded {2, 3, 7} (including
    # motorcycles) — the two silently disagreed on what counts as a
    # "vehicle". Both now read from config.VEHICLE_CLASS_IDS.
    vehicle_class_ids: Set[int] = field(default_factory=lambda: set(config.VEHICLE_CLASS_IDS))


class DetectionTrackingStage:
    """
    Stage 2 — Detection & Tracking (main GPU thread).

    Per the architecture diagram (Slide 9), this is the ONLY stage that runs
    on the main thread's GPU path during real-time ingestion. Plate detection
    and OCR happen later, asynchronously, in Stage 6's worker threads — this
    stage must stay cheap per-frame.
    """

    def __init__(self, config: DetectionConfig) -> None:
        self.cfg = config
        self._is_pt = config.model_path.lower().endswith(".pt")
        self._model = YOLO(config.model_path, task="detect")
        if self._is_pt:
            self._model.to(config.device)

    def process(self, frame: np.ndarray) -> Dict[int, BBox]:
        return self.process_batch([frame])[0]

    def process_batch(self, frames: Sequence[np.ndarray]) -> List[Dict[int, BBox]]:
        """Run batched vehicle detection followed by causal per-frame BoT-SORT tracking."""
        if not frames:
            return []

        detect_frames: List[np.ndarray] = []
        meta: List[Tuple[float, int, int]] = []
        use_resize = self.cfg.max_frame_size <= self.cfg.imgsz
        for frame in frames:
            orig_h, orig_w = frame.shape[:2]
            if use_resize:
                detect_frame, scale = self._maybe_resize(frame)
            else:
                # Skip intermediate resize to 1920 when YOLO directly resizes to imgsz=640.
                detect_frame, scale = frame, 1.0
            detect_frames.append(detect_frame)
            meta.append((scale, orig_w, orig_h))

        tracked_batch = self._detect_batch(detect_frames)
        if tracked_batch is None:
            return [{} for _ in frames]

        output: List[Dict[int, BBox]] = []
        for tracked_detections, (scale, orig_w, orig_h) in zip(tracked_batch, meta):
            if tracked_detections is None:
                output.append({})
                continue
            logger.debug("Tracker IDs: %s", tracked_detections.tracker_id)
            output.append(self._to_dict(tracked_detections, scale=scale, orig_w=orig_w, orig_h=orig_h))
        return output

    def _maybe_resize(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        h, w = frame.shape[:2]
        if w > self.cfg.max_frame_size:
            scale = self.cfg.max_frame_size / float(w)
            frame = cv2.resize(
                frame,
                (self.cfg.max_frame_size, int(h * scale)),
            )
            return frame, scale
        return frame, 1.0

    def _detect_batch(self, frames: Sequence[np.ndarray]):
        try:
            track_kwargs = {
                "conf": self.cfg.conf_threshold,
                "iou": self.cfg.iou_threshold,
                "imgsz": self.cfg.imgsz,
                "classes": sorted(self.cfg.vehicle_class_ids),
                "tracker": "botsort.yaml",
                "persist": True,
                "verbose": False,
            }
            if self._is_pt and self.cfg.use_fp16 and self.cfg.device == "cuda":
                track_kwargs.update(config.yolo_fp16_kwargs())
            source = list(frames) if len(frames) > 1 else frames[0]
            results_list = self._model.track(source, **track_kwargs)

            vehicle_ids = list(self.cfg.vehicle_class_ids)
            out = []
            for results in results_list:
                detections = sv.Detections.from_ultralytics(results)
                mask = np.isin(detections.class_id, vehicle_ids)
                out.append(detections[mask])
            return out

        except RuntimeError as exc:
            logger.error("Detection failed: %s", exc)
            return None

    @staticmethod
    def _to_dict(
        detections: sv.Detections,
        scale: float = 1.0,
        orig_w: int = 99999,
        orig_h: int = 99999,
    ) -> Dict[int, BBox]:
        result: Dict[int, BBox] = {}

        if detections.tracker_id is None:
            return result

        inv_scale = 1.0 / scale if scale > 0 else 1.0

        for bbox, tid in zip(detections.xyxy, detections.tracker_id):
            if tid is None:
                continue

            x1, y1, x2, y2 = bbox
            rx1 = max(0, min(orig_w, int(round(x1 * inv_scale))))
            ry1 = max(0, min(orig_h, int(round(y1 * inv_scale))))
            rx2 = max(0, min(orig_w, int(round(x2 * inv_scale))))
            ry2 = max(0, min(orig_h, int(round(y2 * inv_scale))))

            if rx2 > rx1 and ry2 > ry1:
                result[int(tid)] = (rx1, ry1, rx2, ry2)

        return result
