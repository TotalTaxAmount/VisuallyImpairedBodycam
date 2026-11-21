
from __future__ import annotations

# Generic classes baked into the shipped YOLO-World TensorRT engine. They are also
# used to configure a plain .pt YOLO-World model, which has no baked labels.
DETECTOR_CLASSES: tuple[str, ...] = (
    "product", "package", "can", "bottle", "box", "bag", "jar", "container",
)

# The hand class is reported by the EgoHands model, never by CLIP.
HAND_CLASS = "hand"
