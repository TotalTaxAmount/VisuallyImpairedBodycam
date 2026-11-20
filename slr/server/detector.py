from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from slr.common.config import ModelConfig, ServerConfig
from slr.common.types import Detection

os.environ.setdefault("YOLO_OFFLINE", "1")


class Detector(Protocol):
    names: list[str]

    def detect(self, image: np.ndarray) -> list[Detection]: ...


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


class ScriptedDetector:
    def __init__(self, path: str | Path | None = None, frames: list[list[Detection]] | None = None,
                 names: list[str] | None = None):
        if path is not None:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            frames = [[Detection.from_dict(d) for d in fr] for fr in data["frames"]]
            names = data.get("names", names)
        self.frames = frames or [[]]
        self.names = list(names or sorted({d.cls for fr in self.frames for d in fr}))
        self.calls = 0

    def detect(self, image: np.ndarray) -> list[Detection]:
        fr = self.frames[min(self.calls, len(self.frames) - 1)]
        self.calls += 1
        return list(fr)


def load_detector(cfg: ServerConfig) -> Detector:
    m: ModelConfig = cfg.model
    if m.backend == "fast_grocery":
        from slr.server.fast_detector import FastGroceryDetector

        return FastGroceryDetector(cfg, m)
    if m.backend == "scripted":
        if not m.scripted_file:
            raise ValueError("scripted backend needs model.scripted_file")
        return ScriptedDetector(cfg.path(m.scripted_file))
    raise ValueError(f"unknown detector backend {m.backend}")


def decode_jpeg(jpeg: bytes) -> np.ndarray | None:
    import cv2

    arr = np.frombuffer(jpeg, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def timed_detect(detector: Detector, image: np.ndarray) -> tuple[list[Detection], float]:
    t0 = time.perf_counter()
    dets = detector.detect(image)
    return dets, (time.perf_counter() - t0) * 1000
