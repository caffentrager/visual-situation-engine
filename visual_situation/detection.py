"""Local person detectors and annotations for their preview frames."""

from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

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


class SSDLitePersonDetector:
    def __init__(self, settings: DetectorSettings, *, device: str, offline: bool, cpu_fallback: bool):
        import torch
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        self.torch = torch
        self.device = device
        self.cpu_fallback = cpu_fallback
        self.min_confidence = settings.min_confidence
        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        cache = Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(weights.url).path).name
        if offline and not cache.is_file():
            raise RuntimeError("SSDLite weights are missing from the local PyTorch cache")
        self.person_id = weights.meta["categories"].index("person")
        self.model = ssdlite320_mobilenet_v3_large(weights=weights, progress=False).eval()
        try:
            self.model.to(device)
        except torch.cuda.OutOfMemoryError:
            self._fallback()

    def _fallback(self):
        if self.device != "cuda" or not self.cpu_fallback:
            raise self.torch.cuda.OutOfMemoryError("SSDLite ran out of memory")
        self.model.to("cpu")
        self.device = "cpu"
        self.torch.cuda.empty_cache()

    def detect(self, rgb: np.ndarray) -> list[dict]:
        try:
            return self._detect(rgb)
        except self.torch.cuda.OutOfMemoryError:
            self._fallback()
        return self._detect(rgb)

    def _detect(self, rgb: np.ndarray) -> list[dict]:
        height, width = rgb.shape[:2]
        with self.torch.inference_mode():
            image = self.torch.from_numpy(rgb).permute(2, 0, 1)
            image = image.to(device=self.device, dtype=self.torch.float32).div_(255)
            output = self.model([image])[0]
            keep = (output["labels"] == self.person_id) & (output["scores"] >= self.min_confidence)
            scale = output["boxes"].new_tensor([width, height, width, height])
            boxes = (output["boxes"][keep] / scale).clamp_(0, 1).cpu().tolist()
            scores = output["scores"][keep].cpu().tolist()
        return [
            {"label": "person", "detector": "ssdlite-person", "score_type": "detector_confidence",
             "score": score, "bbox_xyxy": box}
            for box, score in zip(boxes, scores, strict=True)
        ]


def create_detector(settings: DetectorSettings, *, device: str, offline: bool,
                    cpu_fallback: bool) -> ObjectDetector | None:
    if settings.kind == "ssdlite-person":
        return SSDLitePersonDetector(settings, device=device, offline=offline, cpu_fallback=cpu_fallback)
    if settings.kind == "hog-person":
        return HogPersonDetector(settings)
    return None


def draw_detections(bgr: np.ndarray, detections: list[dict]) -> None:
    height, width = bgr.shape[:2]
    color = (130, 244, 90)
    for item in detections:
        x1, y1, x2, y2 = np.clip(item["bbox_xyxy"], 0, 1)
        left, right = round(x1 * (width - 1)), round(x2 * (width - 1))
        top, bottom = round(y1 * (height - 1)), round(y2 * (height - 1))
        if right <= left or bottom <= top:
            continue
        cv2.rectangle(bgr, (left, top), (right, bottom), color, 2)
        text = f"{item['label']} {item['score']:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_width, text_height), baseline = cv2.getTextSize(text, font, .5, 1)
        label_bottom = max(top, text_height + baseline + 6)
        cv2.rectangle(bgr, (left, label_bottom - text_height - baseline - 6),
                      (left + text_width + 8, label_bottom), color, cv2.FILLED)
        cv2.putText(bgr, text, (left + 4, label_bottom - baseline - 3),
                    font, .5, (24, 24, 24), 1, cv2.LINE_AA)
