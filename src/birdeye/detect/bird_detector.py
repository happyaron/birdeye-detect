"""YOLO bird detector with lazy ultralytics/torch imports.

Module-level import of this file must succeed without ML dependencies installed.
The heavy imports happen inside ``BirdDetector.detect()`` on first call.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

BIRD_CLASS_ID = 14  # COCO class index for "bird"


@dataclass
class Detection:
    """A single object detection result."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in image coords
    confidence: float
    class_id: int
    class_name: str


def ml_available() -> bool:
    """Return True if ultralytics is importable."""
    try:
        import ultralytics  # noqa: F401
        return True
    except ImportError:
        return False


class BirdDetector:
    """YOLOv8 bird detector with lazy model loading.

    Parameters are stored in ``__init__`` but the model is not loaded until
    the first ``detect()`` call.
    """

    def __init__(
        self,
        model: str = "yolov8n.pt",
        device: str = "cpu",
        imgsz: int = 640,
        conf: float = 0.25,
        half: bool = False,
    ) -> None:
        self._model_name = model
        self._device = device
        self._imgsz = imgsz
        self._conf = conf
        self._half = half and device != "cpu"
        self._model = None  # lazy-loaded

    def detect(self, rgb: np.ndarray) -> list[Detection]:
        """Run bird detection on an RGB uint8 ndarray.

        Returns detections filtered to COCO class 14 (bird), sorted by
        confidence descending.  Raises on model-load failure; the caller
        in ``check_focus`` catches and falls back.
        """
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO(self._model_name)

        results = self._model(
            rgb,
            device=self._device,
            imgsz=self._imgsz,
            conf=self._conf,
            half=self._half,
            verbose=False,
        )

        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                if cls_id != BIRD_CLASS_ID:
                    continue
                xyxy = boxes.xyxy[i].cpu().numpy()
                detections.append(
                    Detection(
                        bbox=(
                            int(round(xyxy[0])),
                            int(round(xyxy[1])),
                            int(round(xyxy[2])),
                            int(round(xyxy[3])),
                        ),
                        confidence=float(boxes.conf[i].item()),
                        class_id=cls_id,
                        class_name="bird",
                    )
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def detect_with_overrides(
        self,
        rgb: np.ndarray,
        *,
        imgsz: int,
        conf: float,
    ) -> list[Detection]:
        """Run YOLO with caller-supplied imgsz/conf, no permanent state change.

        Used by the triage path so the same model instance answers two
        different questions per file ("is there a bird at all" at imgsz=640
        on the preview, then "where exactly is the bird" at imgsz=1280 on the
        full demosaic). The model is loaded lazily exactly like ``detect``;
        no second YOLO instance is constructed.
        """
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO(self._model_name)

        results = self._model(
            rgb,
            device=self._device,
            imgsz=imgsz,
            conf=conf,
            half=self._half,
            verbose=False,
        )

        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                if cls_id != BIRD_CLASS_ID:
                    continue
                xyxy = boxes.xyxy[i].cpu().numpy()
                detections.append(
                    Detection(
                        bbox=(
                            int(round(xyxy[0])),
                            int(round(xyxy[1])),
                            int(round(xyxy[2])),
                            int(round(xyxy[3])),
                        ),
                        confidence=float(boxes.conf[i].item()),
                        class_id=cls_id,
                        class_name="bird",
                    )
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def detect_around(
        self,
        rgb: np.ndarray,
        center: tuple[int, int],
        crop_half: int = 1024,
    ) -> list[Detection]:
        """Crop around *center*, detect, and map bboxes back to full-image coords.

        This gives YOLO a much higher effective resolution on the region
        of interest — a 2048×2048 crop downscaled to 640 is 3.2:1 instead
        of 12.8:1 on a full 8192-wide frame.
        """
        h, w = rgb.shape[:2]
        cx, cy = center
        x1 = max(0, cx - crop_half)
        y1 = max(0, cy - crop_half)
        x2 = min(w, cx + crop_half)
        y2 = min(h, cy + crop_half)
        crop = rgb[y1:y2, x1:x2]

        detections = self.detect(crop)

        # Offset bboxes back to full-image coordinates.
        for det in detections:
            bx1, by1, bx2, by2 = det.bbox
            det.bbox = (bx1 + x1, by1 + y1, bx2 + x1, by2 + y1)

        return detections
