
from pathlib import Path

import numpy as np
import pytest

from slr.common.types import Detection
from slr.server.detector import ScriptedDetector

# The folder that contains the whole project (one level above tests/). Tests use it to find
# the real config files, for example ROOT / "config" / "phrases.yaml".
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def frames_dir(tmp_path):
    """A folder of small blank frames (the scripted detector ignores pixels)."""
    # cv2 is OpenCV, the image library. It is imported here (not at the top) so that test
    # files which never use this fixture do not need OpenCV installed.
    import cv2

    d = tmp_path / "frames"
    d.mkdir()
    # Write 5 tiny JPEG images (160 x 120 pixels, 3 color channels), each a different shade
    # of gray. The file names f000.jpg ... f004.jpg sort in order, like a video would.
    for i in range(5):
        cv2.imwrite(str(d / f"f{i:03d}.jpg"), np.full((120, 160, 3), 40 * i, np.uint8))
    return d


def approach_script_detections(cls="pasta", n_far=10, n_near=40):
    # Detection.centered(class, confidence, center_x, center_y, width, height); all 0..1.
    far = [Detection.centered(cls, 0.9, 0.2, 0.5, 0.1, 0.15)]
    near = [Detection.centered(cls, 0.9, 0.5, 0.5, 0.2, 0.45)]
    # [[]] * 5 means "five empty frames"; [far] * n_far repeats the far frame n_far times.
    return [[]] * 5 + [far] * n_far + [near] * n_near


@pytest.fixture
def scripted_detector():
    """A fake detector that plays back the approach story above, frame by frame."""
    return ScriptedDetector(frames=approach_script_detections(), names=["pasta", "coffee"])
