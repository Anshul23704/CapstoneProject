"""
stage6_worker_pool.py — Worker Pool (TrOCR).

Integrated custom fine-tuned TrOCR license plate recognition engine.
Deprecates legacy CPU-heavy EasyOCR bilateral & adaptive contrast filters.
Directly ingests raw BGR crops in track-level batches for fast inference.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from dataclasses import dataclass
from enum import Enum, auto
from queue import Empty, Queue
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

import config as pipeline_config
from ocr_engine.trocr_engine import TrOCRInferenceEngine
from plate_utils import (
    clean_ocr_text,
    extract_plate_crop,
    laplacian_sharpness,
    soft_format_indian_plate,
    plate_edge_density,
)

logger = logging.getLogger(__name__)

BBox = Tuple[int, int, int, int]


class _DiagnosticCounters:
    """Tallies, across all worker threads, how many frames survive each step and phase timings."""
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.frames_seen         = 0
            self.skipped_blurry      = 0
            self.no_plate_bbox       = 0
            self.crop_empty          = 0
            self.ocr_empty           = 0
            self.ocr_format_rejected = 0
            self.ocr_forwarded       = 0
            self.jobs_processed      = 0
            self.ocr_batches         = 0
            self.ocr_crops           = 0
            self.prep_s              = 0.0
            self.ocr_s               = 0.0
            self.post_crop_s         = 0.0

    def bump(self, field: str) -> None:
        with self._lock:
            setattr(self, field, getattr(self, field) + 1)

    def add_job_timings(
        self,
        prep_s: float,
        ocr_s: float,
        post_crop_s: float,
        num_crops: int,
        count_ocr_batch: bool = True,
    ) -> None:
        with self._lock:
            self.jobs_processed += 1
            self.prep_s += prep_s
            self.ocr_s += ocr_s
            self.post_crop_s += post_crop_s
            if num_crops > 0:
                if count_ocr_batch:
                    self.ocr_batches += 1
                self.ocr_crops += num_crops

    def snapshot_timings(self) -> dict:
        with self._lock:
            return {
                "jobs_processed": self.jobs_processed,
                "ocr_batches": self.ocr_batches,
                "ocr_crops": self.ocr_crops,
                "worker_prep_s": round(self.prep_s, 4),
                "worker_ocr_s": round(self.ocr_s, 4),
                "worker_post_crop_s": round(self.post_crop_s, 4),
            }

    def report(self) -> str:
        return (
            "\n" + "=" * 60 +
            "\n  TrOCR PIPELINE DIAGNOSTIC REPORT\n" +
            "=" * 60 +
            f"\n  Frames attempted (selected) : {self.frames_seen}"
            f"\n  Skipped (too blurry)        : {self.skipped_blurry}"
            f"\n  No plate_bbox from Stage 3  : {self.no_plate_bbox}"
            f"\n  Empty/invalid crop          : {self.crop_empty}"
            f"\n  OCR returned 0 detections   : {self.ocr_empty}"
            f"\n  OCR too short/low conf      : {self.ocr_format_rejected}"
            f"\n  OCR forwarded to fusion     : {self.ocr_forwarded}"
            "\n" + "=" * 60
        )


DIAG = _DiagnosticCounters()


class RecognitionStatus(Enum):
    SUCCESS  = auto()
    FAILED   = auto()
    NO_PLATE = auto()


@dataclass
class RecognitionResult:
    job_id:                   str
    track_id:                 int
    plate_text:               str
    confidence:               float
    status:                   RecognitionStatus
    plate_bbox:               Optional[BBox] = None
    # Per-frame OCR readings forwarded to Stage 7 temporal fusion:
    # tuple of (formatted_text, conf, vehicle_bbox, plate_bbox_full, frame_idx, char_confs)
    frame_readings:           tuple = ()
    # Raw bounding boxes for Stage 10 video rendering
    raw_detections:           tuple = ()
    winner_branch:            str = "trocr"
    avg_sharpness:            float = 0.0


@dataclass
class WorkerConfig:
    plate_padding:       Optional[int] = pipeline_config.PLATE_PADDING
    plate_padding_ratio: float = pipeline_config.PLATE_PADDING_RATIO
    plate_padding_min:   int   = pipeline_config.PLATE_PADDING_MIN
    plate_padding_max:   int   = pipeline_config.PLATE_PADDING_MAX
    blur_threshold:      float = pipeline_config.BLUR_THRESHOLD
    save_crops:          bool  = pipeline_config.SAVE_CROPS
    save_all_crops:      bool  = pipeline_config.SAVE_ALL_CROPS
    png_compression:     int   = pipeline_config.PNG_COMPRESSION
    crops_dir:           Optional[str] = None
    high_conf_crops_dir: Optional[str] = None
    high_conf_threshold: float = pipeline_config.HIGH_CONF_CROP_THRESHOLD
    trocr_model_path:    str   = pipeline_config.TROCR_MODEL_PATH
    min_conf:            float = pipeline_config.TROCR_MIN_CONF_THRESHOLD
    use_fp16:            bool  = pipeline_config.TROCR_USE_FP16
    max_batch_size:      int   = pipeline_config.TROCR_MAX_BATCH_SIZE


class Worker(threading.Thread):

    def __init__(self, job_q: Queue, result_q: Queue, config: WorkerConfig = None, config_obj: WorkerConfig = None):
        super().__init__(daemon=True)
        self.job_q    = job_q
        self.result_q = result_q
        self.cfg      = config or config_obj or WorkerConfig()

        logger.info("Worker init: loading TrOCR engine (model=%s, device=%s)",
                    self.cfg.trocr_model_path, pipeline_config.DEVICE)
        self.engine = TrOCRInferenceEngine(
            model_path=self.cfg.trocr_model_path,
            device=pipeline_config.DEVICE,
            use_fp16=self.cfg.use_fp16,
        )

    def run(self) -> None:
        while True:
            first_job = self.job_q.get()
            if first_job is None:
                self.job_q.task_done()
                break

            batch_items = []
            stop_after_batch = False
            total_crops = 0
            try:
                first_prepared = self._prepare_job(first_job)
                batch_items.append((first_job, first_prepared))
                total_crops += len(first_prepared[0])

                while total_crops < self.cfg.max_batch_size:
                    try:
                        next_job = self.job_q.get_nowait()
                    except Empty:
                        break
                    if next_job is None:
                        self.job_q.task_done()
                        stop_after_batch = True
                        break
                    try:
                        prepared = self._prepare_job(next_job)
                        batch_items.append((next_job, prepared))
                        total_crops += len(prepared[0])
                    except Exception as exc:
                        logger.error("Preparation failed job=%s track=%s: %s",
                                     next_job.job_id, next_job.track_id, exc, exc_info=True)
                        self.result_q.put(RecognitionResult(
                            job_id=next_job.job_id, track_id=next_job.track_id,
                            plate_text="", confidence=0.0, status=RecognitionStatus.FAILED,
                        ))
                        self.job_q.task_done()
            except Exception as exc:
                logger.error("Preparation failed job=%s track=%s: %s",
                             first_job.job_id, first_job.track_id, exc, exc_info=True)
                self.result_q.put(RecognitionResult(
                    job_id=first_job.job_id, track_id=first_job.track_id,
                    plate_text="", confidence=0.0, status=RecognitionStatus.FAILED,
                ))
                self.job_q.task_done()

            if batch_items:
                try:
                    for result in self._process_prepared_batch(batch_items):
                        self.result_q.put(result)
                except Exception as exc:
                    logger.error("Batch processing failed (%d jobs): %s", len(batch_items), exc, exc_info=True)
                    for job, _ in batch_items:
                        self.result_q.put(RecognitionResult(
                            job_id=job.job_id, track_id=job.track_id,
                            plate_text="", confidence=0.0, status=RecognitionStatus.FAILED,
                        ))
                finally:
                    for _ in batch_items:
                        self.job_q.task_done()

            if stop_after_batch:
                break

    # ── Per-job & cross-track batch processing ────────────────────────────────

    def _prepare_job(self, job) -> Tuple[list, float]:
        """Filter blurry/empty frames and extract plate crops for a single vehicle track."""
        valid_candidates = []  # tuples of (frame_entry, plate_crop, sharpness)
        t_prep0 = time.perf_counter()
        for frame_entry in job.selected_frames:
            sharpness = (
                frame_entry.sharpness
                if frame_entry.sharpness is not None
                else laplacian_sharpness(frame_entry.crop)
            )
            if sharpness < self.cfg.blur_threshold:
                DIAG.bump("skipped_blurry")
                continue

            DIAG.bump("frames_seen")

            if frame_entry.plate_bbox is None:
                DIAG.bump("no_plate_bbox")
                continue

            plate_crop = extract_plate_crop(
                frame_entry,
                padding=self.cfg.plate_padding,
                padding_ratio=self.cfg.plate_padding_ratio,
                min_padding=self.cfg.plate_padding_min,
                max_padding=self.cfg.plate_padding_max,
            )
            if plate_crop is None or plate_crop.size == 0:
                DIAG.bump("crop_empty")
                continue

            if plate_edge_density(plate_crop) < 0.02:
                DIAG.bump("crop_empty")
                continue

            valid_candidates.append((frame_entry, plate_crop, sharpness))
        prep_s = time.perf_counter() - t_prep0
        return valid_candidates, prep_s

    def _finalize_job(
        self,
        job,
        valid_candidates: list,
        batch_predictions: Sequence[Tuple[str, float, list]],
        prep_s: float,
        ocr_s: float,
        count_ocr_batch: bool,
    ) -> RecognitionResult:
        raw_detections: List[Tuple[BBox, Optional[BBox], int, str, float]] = []
        frame_readings: List[Tuple[str, float, BBox, Optional[BBox], int, tuple]] = []
        sharpness_values = []
        post_crop_s = 0.0

        if valid_candidates:
            t_post0 = time.perf_counter()
            best_crop_payload = None

            for (frame_entry, plate_crop, sharpness), (pred_text, avg_conf, char_confs) in zip(valid_candidates, batch_predictions):
                raw_clean = clean_ocr_text(pred_text)
                aligned_confs = list(char_confs) if char_confs else []
                if raw_clean.startswith("IND") and len(raw_clean) > 10:
                    clean = raw_clean[3:]
                    if len(aligned_confs) == len(raw_clean):
                        aligned_confs = aligned_confs[3:]
                else:
                    clean = raw_clean

                formatted = soft_format_indian_plate(clean)
                char_conf_tuple = tuple(aligned_confs) if len(aligned_confs) == len(formatted) else ()

                # Plausibility gate: standard plate length >= 6 and confidence threshold
                if len(formatted) >= 6 and avg_conf >= self.cfg.min_conf:
                    DIAG.bump("ocr_forwarded")
                    sharpness_values.append(sharpness)
                    frame_readings.append(
                        (formatted, avg_conf, frame_entry.bbox, frame_entry.plate_bbox, frame_entry.frame_idx, char_conf_tuple)
                    )
                    f_text, f_conf = formatted, avg_conf
                else:
                    if formatted:
                        DIAG.bump("ocr_format_rejected")
                    else:
                        DIAG.bump("ocr_empty")
                    f_text, f_conf = "", 0.0

                raw_detections.append((
                    frame_entry.bbox, frame_entry.plate_bbox, frame_entry.frame_idx,
                    f_text, f_conf,
                ))

                if self.cfg.save_crops and (self.cfg.crops_dir or self.cfg.high_conf_crops_dir):
                    if self.cfg.save_all_crops:
                        self._save_frame_crops(job.track_id, frame_entry, plate_crop, f_text, f_conf)
                    elif f_text and (best_crop_payload is None or f_conf > best_crop_payload[4]):
                        best_crop_payload = (job.track_id, frame_entry, plate_crop, f_text, f_conf)

            if not self.cfg.save_all_crops and best_crop_payload is not None:
                self._save_frame_crops(*best_crop_payload)
            post_crop_s = time.perf_counter() - t_post0

        DIAG.add_job_timings(
            prep_s, ocr_s, post_crop_s, len(valid_candidates), count_ocr_batch=count_ocr_batch
        )

        if frame_readings:
            status = RecognitionStatus.SUCCESS
            best_entry = max(frame_readings, key=lambda x: x[1])
            best_text, best_conf, best_bbox = best_entry[0], best_entry[1], best_entry[3]
        else:
            status = RecognitionStatus.NO_PLATE
            best_text, best_conf, best_bbox = "", 0.0, None

        avg_sharpness = float(sum(sharpness_values) / len(sharpness_values)) if sharpness_values else 0.0

        return RecognitionResult(
            job_id         = job.job_id,
            track_id       = job.track_id,
            plate_text     = best_text,
            confidence     = best_conf,
            status         = status,
            plate_bbox     = best_bbox,
            frame_readings = tuple(frame_readings),
            raw_detections = tuple(raw_detections),
            winner_branch  = "trocr",
            avg_sharpness  = avg_sharpness,
        )

    def _process_prepared_batch(self, batch_items: Sequence[Tuple[object, Tuple[list, float]]]) -> List[RecognitionResult]:
        all_crops = [c for (_, (cands, _)) in batch_items for (_, c, _) in cands]
        total_ocr_s = 0.0
        all_preds: list = []
        if all_crops:
            t_ocr0 = time.perf_counter()
            all_preds = self.engine.predict_batch(all_crops)
            total_ocr_s = time.perf_counter() - t_ocr0

        results: List[RecognitionResult] = []
        offset = 0
        batch_counted = False
        n_crops = len(all_crops)
        for job, (valid_candidates, prep_s) in batch_items:
            k = len(valid_candidates)
            preds_slice = all_preds[offset : offset + k] if k > 0 else ()
            offset += k
            job_ocr_s = (total_ocr_s * (k / n_crops)) if (k > 0 and n_crops > 0) else 0.0
            count_batch = k > 0 and not batch_counted
            if count_batch:
                batch_counted = True
            results.append(self._finalize_job(job, valid_candidates, preds_slice, prep_s, job_ocr_s, count_batch))
        return results

    def _process(self, job) -> RecognitionResult:
        prepared = self._prepare_job(job)
        return self._process_prepared_batch([(job, prepared)])[0]

    def _save_frame_crops(
        self,
        track_id: int,
        frame_entry,
        plate_crop: np.ndarray,
        f_text: str,
        f_conf: float,
    ) -> None:
        """Write plate and annotated context PNGs once with fast compression, hardlinking duplicates."""
        try:
            dirs_to_save = []
            if self.cfg.crops_dir:
                dirs_to_save.append(self.cfg.crops_dir)
            if f_text and f_conf >= self.cfg.high_conf_threshold and self.cfg.high_conf_crops_dir:
                if self.cfg.high_conf_crops_dir not in dirs_to_save:
                    dirs_to_save.append(self.cfg.high_conf_crops_dir)
            if not dirs_to_save:
                return

            prefix = f"track_{track_id:03d}_frame_{frame_entry.frame_idx:04d}"
            roi = frame_entry.full_frame
            context_img = None
            if roi is not None and roi.size > 0:
                context_img = roi.copy()
                ox, oy = frame_entry.roi_offset
                px1, py1, px2, py2 = frame_entry.plate_bbox
                lx1 = max(0, px1 - ox)
                ly1 = max(0, py1 - oy)
                lx2 = min(context_img.shape[1], px2 - ox)
                ly2 = min(context_img.shape[0], py2 - oy)
                cv2.rectangle(context_img, (lx1, ly1), (lx2, ly2), (0, 255, 0), 2)

                lbl = f"TrOCR: {f_text} ({f_conf:.2f})" if f_text else "No Plate Detected"
                cv2.putText(context_img, lbl, (lx1, max(18, ly1 - 18)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

            png_params = [cv2.IMWRITE_PNG_COMPRESSION, max(0, min(9, int(self.cfg.png_compression)))]
            primary_dir = dirs_to_save[0]
            os.makedirs(primary_dir, exist_ok=True)
            primary_plate = os.path.join(primary_dir, f"{prefix}_plate.png")
            cv2.imwrite(primary_plate, plate_crop, png_params)

            primary_context = None
            if context_img is not None:
                primary_context = os.path.join(primary_dir, f"{prefix}_context.png")
                cv2.imwrite(primary_context, context_img, png_params)

            for extra_dir in dirs_to_save[1:]:
                os.makedirs(extra_dir, exist_ok=True)
                self._link_or_copy(primary_plate, os.path.join(extra_dir, f"{prefix}_plate.png"))
                if primary_context is not None:
                    self._link_or_copy(primary_context, os.path.join(extra_dir, f"{prefix}_context.png"))
        except Exception as exc:
            logger.debug("Failed saving crop image: %s", exc)

    @staticmethod
    def _link_or_copy(src: str, dst: str) -> None:
        if os.path.exists(dst):
            return
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


class WorkerPoolStage:

    def __init__(self, job_q: Queue, result_q: Queue,
                 num_workers: int = pipeline_config.NUM_WORKERS, config: WorkerConfig = None, config_obj: WorkerConfig = None):
        DIAG.reset()
        self.job_q    = job_q
        self.result_q = result_q
        cfg           = config or config_obj or WorkerConfig()
        self.workers  = [Worker(job_q, result_q, config=cfg) for _ in range(num_workers)]

    def start(self) -> None:
        for w in self.workers:
            w.start()

    @staticmethod
    def timing_summary() -> dict:
        return DIAG.snapshot_timings()

    def shutdown(self) -> None:
        for _ in self.workers:
            self.job_q.put(None)
        for w in self.workers:
            w.join()
        logger.info("All TrOCR workers shut down cleanly.")
        logger.info(DIAG.report())
