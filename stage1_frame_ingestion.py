from __future__ import annotations
import time
import logging
import threading
from dataclasses import dataclass
from queue import Empty, Full, Queue
from typing import Generator, Optional, Tuple
import cv2
import numpy as np

logger = logging.getLogger(__name__)

_END_OF_STREAM = object()
_READ_ERROR = object()


@dataclass
class FrameIngestionConfig:
    source: str | int
    target_fps: Optional[float] = None
    target_resolution: Optional[Tuple[int, int]] = None
    max_retries: int = 3
    backend: int = cv2.CAP_ANY
    prefetch_size: int = 4


class FrameIngestionStage:

    def __init__(self, config: FrameIngestionConfig) -> None:
        self.cfg = config
        self._cap: Optional[cv2.VideoCapture] = None
        self.total_frames: int = 0
        self.dropped_frames: int = 0
        self._fps_samples: list[float] = []
        self._stop_prefetch = threading.Event()
        self._prefetch_thread: Optional[threading.Thread] = None

    def open(self) -> None:
        self._cap = cv2.VideoCapture(self.cfg.source, self.cfg.backend)

        if not self._cap.isOpened():
            raise FileNotFoundError(
                f"Cannot open video source: {self.cfg.source}"
            )

        if self.cfg.target_fps:
            self._cap.set(cv2.CAP_PROP_FPS, self.cfg.target_fps)

        if self.cfg.target_resolution:
            w, h = self.cfg.target_resolution
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

    def close(self) -> None:
        self._stop_prefetch.set()
        if self._prefetch_thread and self._prefetch_thread.is_alive():
            self._prefetch_thread.join(timeout=2.0)
        self._prefetch_thread = None
        if self._cap and self._cap.isOpened():
            self._cap.release()

    def _iter_raw_frames(self, stop_event: Optional[threading.Event] = None) -> Generator[Tuple[np.ndarray, int], None, None]:
        consecutive_failures = 0
        frame_idx = 0

        while self._cap.isOpened() and not (stop_event and stop_event.is_set()):
            ret, frame = self._cap.read()

            if not ret:
                consecutive_failures += 1
                if consecutive_failures >= self.cfg.max_retries:
                    break
                time.sleep(0.005 * consecutive_failures)
                continue

            consecutive_failures = 0

            if frame is None or frame.size == 0:
                self.dropped_frames += 1
                continue

            if self.cfg.target_resolution:
                w, h = self.cfg.target_resolution
                if frame.shape[1] != w or frame.shape[0] != h:
                    frame = cv2.resize(frame, (w, h))

            yield frame, frame_idx
            frame_idx += 1

    def _record_yield(self, t_prev: float) -> Tuple[float, float]:
        ts = time.monotonic()
        elapsed = ts - t_prev
        if elapsed > 0:
            self._fps_samples.append(1.0 / elapsed)
            if len(self._fps_samples) > 30:
                self._fps_samples.pop(0)
        self.total_frames += 1
        return ts, ts

    def frames(self) -> Generator[Tuple[np.ndarray, int, float], None, None]:

        if self._cap is None:
            self.open()

        t_prev = time.monotonic()

        if self.cfg.prefetch_size <= 0:
            for frame, frame_idx in self._iter_raw_frames():
                ts, t_prev = self._record_yield(t_prev)
                yield frame, frame_idx, ts
            return

        q: Queue = Queue(maxsize=self.cfg.prefetch_size)
        stop_event = threading.Event()
        self._stop_prefetch = stop_event

        def _producer() -> None:
            try:
                for item in self._iter_raw_frames(stop_event):
                    while not stop_event.is_set():
                        try:
                            q.put(item, timeout=0.05)
                            break
                        except Full:
                            continue
                    if stop_event.is_set():
                        break
            except Exception as exc:
                while not stop_event.is_set():
                    try:
                        q.put((_READ_ERROR, exc), timeout=0.05)
                        break
                    except Full:
                        continue
            finally:
                try:
                    q.put((_END_OF_STREAM, None), timeout=0.05)
                except Full:
                    pass

        thread = threading.Thread(target=_producer, daemon=True, name="frame-prefetch")
        self._prefetch_thread = thread
        thread.start()

        try:
            while True:
                try:
                    item = q.get(timeout=0.1)
                except Empty:
                    if not thread.is_alive():
                        break
                    continue

                first, second = item
                if first is _END_OF_STREAM:
                    break
                if first is _READ_ERROR:
                    raise second

                ts, t_prev = self._record_yield(t_prev)
                yield first, second, ts
        finally:
            stop_event.set()
            if thread.is_alive():
                thread.join(timeout=2.0)
            if self._prefetch_thread is thread:
                self._prefetch_thread = None

    @property
    def actual_fps(self) -> float:
        if not self._fps_samples:
            return 0.0
        return sum(self._fps_samples) / len(self._fps_samples)

    @property
    def source_frame_count(self) -> int:
        """
        Frame count reported by the container/codec (may be an estimate for
        some formats). Public accessor — previously callers (main_pipeline.py)
        reached into the private `_cap` attribute directly, which breaks
        encapsulation and crashes if called before open().
        """
        if self._cap is None:
            return 0
        return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *args):
        self.close()
