"""Validated settings shared by file, API, and benchmark."""

import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


LabelName = Annotated[str, StringConstraints(pattern=r"^[\w.-]{1,48}$")]
Prompt = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]
Similarity = Annotated[float, Field(ge=-1, le=1)]
ModelID = Literal[
    "google/tipsv2-b14", "google/tipsv2-l14", "google/tipsv2-so400m14", "google/tipsv2-g14"
]


class ModelSettings(Settings):
    id: ModelID = "google/tipsv2-b14"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    precision: Literal["auto", "fp32", "fp16", "bf16"] = "auto"
    image_size: int = Field(224, ge=112, le=672, multiple_of=14)
    cpu_threads: int = Field(6, ge=1, le=64)
    cpu_fallback: bool = True
    gpu_memory_fraction: float | None = Field(None, gt=0, le=1)
    offline: bool = False
    inference_mode: bool = True


class Rectangle(Settings):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class CaptureSettings(Settings):
    kind: Literal["desktop", "webcam", "video"] = "desktop"
    desktop_backend: Literal["auto", "dxgi", "mss"] = "auto"
    monitor: int = Field(0, ge=-1)
    camera: int = Field(0, ge=0)
    video_path: str | None = None
    fps: float = Field(5, ge=.2, le=60)
    idle_fps: float = Field(2, ge=.2, le=60)
    adaptive_fps: bool = True
    width: int = Field(960, ge=32, le=3840)
    height: int = Field(540, ge=32, le=2160)
    roi: Rectangle | None = None

    @model_validator(mode="after")
    def validate_source(self):
        if self.idle_fps > self.fps:
            raise ValueError("idle_fps must be at most fps")
        if self.kind == "video" and not self.video_path:
            raise ValueError("video_path is required for video capture")
        return self


class Label(Settings):
    label: LabelName
    prompts: list[Prompt] = Field(min_length=1, max_length=12)
    enter: Similarity = .21
    exit: Similarity = .18
    context: str | None = Field(None, max_length=256)

    @model_validator(mode="after")
    def threshold_order(self):
        if self.exit >= self.enter:
            raise ValueError("exit must be below enter")
        return self


def initial_labels():
    return [
        Label(label="coding", prompts=["a screenshot of a code editor with programming source code"],
              context="The screen appears to show a source code editor."),
        Label(label="browser", prompts=["a screenshot of a web browser with a website and address bar"],
              context="The screen appears to show a web browser."),
        Label(label="gaming", prompts=["a video game being played on a computer screen"]),
        Label(label="error", prompts=["a computer screen showing an error dialog or stack trace"]),
        Label(label="person", prompts=["a webcam image of a person facing the camera"]),
        Label(label="video", prompts=["a movie frame in a video player with playback controls"]),
    ]


class CustomRule(Settings):
    label: LabelName
    name: LabelName
    min_seconds: float = Field(2, ge=0, le=3600)


class TemporalSettings(Settings):
    smoothing_samples: int = Field(3, ge=1, le=60)
    debounce_seconds: float = Field(.3, ge=0, le=60)
    cooldown_seconds: float = Field(2, ge=0, le=3600)
    persist_seconds: float = Field(10, gt=0, le=86400)
    idle_seconds: float = Field(8, gt=0, le=86400)
    pixel_change: float = Field(.018, gt=0, le=1)
    scene_distance: float = Field(.24, gt=0, le=2)
    max_inference_interval: float = Field(2, gt=0, le=60)
    change_gate: bool = True
    history_size: int = Field(200, ge=20, le=2000)
    custom: list[CustomRule] = Field(default_factory=list, max_length=64)


class PrivacySettings(Settings):
    preview: bool = True
    masks: list[Rectangle] = Field(default_factory=list, max_length=32)


class DetectorSettings(Settings):
    kind: Literal["none", "hog-person", "ssdlite-person"] = "none"
    min_weight: float = Field(.6, ge=0, le=10)
    min_confidence: float = Field(.4, gt=0, le=1)


class EngineConfig(Settings):
    model: ModelSettings = Field(default_factory=ModelSettings)
    capture: CaptureSettings = Field(default_factory=CaptureSettings)
    temporal: TemporalSettings = Field(default_factory=TemporalSettings)
    privacy: PrivacySettings = Field(default_factory=PrivacySettings)
    detector: DetectorSettings = Field(default_factory=DetectorSettings)
    labels: list[Label] = Field(default_factory=initial_labels, max_length=64)

    @model_validator(mode="after")
    def validate_labels(self):
        names = {spec.label for spec in self.labels}
        if len(names) != len(self.labels):
            raise ValueError("label names must be unique")
        if len({rule.name for rule in self.temporal.custom}) != len(self.temporal.custom):
            raise ValueError("custom event names must be unique")
        if any(rule.label not in names for rule in self.temporal.custom):
            raise ValueError("each custom event must refer to an existing label")
        return self


def load_config(path: Path) -> EngineConfig:
    return EngineConfig.model_validate_json(path.read_text(encoding="utf-8-sig"))


def save_config(path: Path, config: EngineConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(config.model_dump(), ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)
