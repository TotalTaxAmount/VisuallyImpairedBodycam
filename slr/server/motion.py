from __future__ import annotations

import numpy as np


class MotionEstimator:
    def __init__(self, width: int = 160, min_response: float = 0.05):
        self.width = width
        self.min_response = min_response
        self._prev: np.ndarray | None = None
        self._window: np.ndarray | None = None
        self._source_shape: tuple[int, int] | None = None

    def reset(self) -> None:
        self._prev = None
        self._window = None
        self._source_shape = None

    def update(self, image: np.ndarray | None) -> float:
        if image is None or getattr(image, "size", 0) == 0:
            return 0.0
        try:
            import cv2
        except ImportError:
            return 0.0

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        height, width = gray.shape[:2]
        if width <= 1 or height <= 1:
            return 0.0
        if self._source_shape is not None and self._source_shape != (height, width):
            self._prev = None
        self._source_shape = (height, width)

        scale = self.width / float(width)
        small = cv2.resize(gray, (self.width, max(2, int(round(height * scale)))),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
        prev, self._prev = self._prev, small
        if prev is None or prev.shape != small.shape:
            return 0.0
        if float(small.std()) < 1.0 or float(prev.std()) < 1.0:
            return 0.0

        if self._window is None or self._window.shape != small.shape:
            self._window = cv2.createHanningWindow((small.shape[1], small.shape[0]),
                                                   cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(prev, small, self._window)
        if not np.isfinite(dx) or not np.isfinite(dy) or response < self.min_response:
            return 0.0
        return float(np.hypot(dx / small.shape[1], dy / small.shape[0]))
