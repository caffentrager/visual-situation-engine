"""Replaceable object detector. The bundled HOG model detects people."""

from typing import Protocol

import cv2
import numpy as np

from .config import DetectorSettings


class ObjectDetector(Protocol):
    def detect(self, rgb: np.ndarray) -> list[dict]: ...


class HogPersonDetector:
    def __init__(self, settings: DetectorSettings):
        self.min_weight = settings.min_weight
        self.model = cv2.HOGDescriptor()
        self.model.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, rgb: np.ndarray) -> list[dict]:
        height, width = rgb.shape[:2]
        if min(height, width) < 64 or height < 128:
            return []
        scale = min(640 / max(height, width), 1.)
        resized = cv2.resize(rgb, (round(width * scale), round(height * scale)),
                             interpolation=cv2.INTER_AREA) if scale < 1 else rgb
        height, width = resized.shape[:2]
        if width < 64 or height < 128:
            return []
        boxes, weights = self.model.detectMultiScale(
            resized, hitThreshold=self.min_weight, winStride=(8, 8), scale=1.08)
        return [
            {"label": "person", "detector": "hog-person", "score_type": "svm_margin",
             "score": float(weight), "bbox_xyxy": [x / width, y / height,
                                                   (x + w) / width, (y + h) / height]}
            for (x, y, w, h), weight in zip(boxes, weights, strict=True)
        ]


def create_detector(settings: DetectorSettings) -> ObjectDetector | None:
    return HogPersonDetector(settings) if settings.kind == "hog-person" else None
