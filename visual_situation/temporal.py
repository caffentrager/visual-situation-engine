"""Temporal decisions use monotonic sample time and bounded state."""

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import EngineConfig
from .vision import cosine


@dataclass
class Presence:
    since: float | None = None
    candidate_since: float | None = None
    persisted: bool = False
    scores: deque = field(default_factory=deque)


class TemporalState:
    def __init__(self, config: EngineConfig):
        self.settings = config.temporal
        self.labels = {label.label: label for label in config.labels}
        self.labels_state = {label: Presence() for label in self.labels}
        self.objects: dict[str, Presence] = {}
        self.raw_scores: dict[str, float] = {}
        self.detections: list[dict] = []
        self.previous_pixels = None
        self.inferred_pixels = None
        self.previous_embedding = None
        self.last_inference = None
        self.settling_samples = 0
        self.last_motion = None
        self.started = None
        self.scene_label = None
        self.reported_pending_exit = None
        self.idle = False
        self.recent = deque(maxlen=self.settings.history_size)
        self.last_emitted: dict[tuple, float] = {}
        self.custom_emitted: set[str] = set()

    @staticmethod
    def _difference(left, right):
        return float(cv2.norm(left, right, cv2.NORM_L1) / (255 * left.size)) if right is not None else 0.

    def observe(self, rgb: np.ndarray, now: float) -> tuple[np.ndarray, float, bool]:
        if self.started is None:
            self.started = now
        tiny = cv2.resize(rgb, (64, 36), interpolation=cv2.INTER_AREA)
        pixel_change = self._difference(tiny, self.previous_pixels)
        self.previous_pixels = tiny
        if self.last_motion is None or pixel_change >= self.settings.pixel_change:
            self.last_motion = now
            self.idle = False
        if self.last_inference is None or self._difference(tiny, self.inferred_pixels) >= self.settings.pixel_change:
            self.settling_samples = self.settings.smoothing_samples
        waiting_for_confirmation = any(
            state.candidate_since is not None
            and now - state.candidate_since >= self.settings.debounce_seconds
            for state in self.labels_state.values()
        )
        infer = (not self.settings.change_gate or self.settling_samples > 0 or waiting_for_confirmation
                 or now - self.last_inference >= self.settings.max_inference_interval)
        return tiny, pixel_change, infer

    def update(self, now, pixels, pixel_change, embedding=None, scores=None, detections=None):
        events = []
        distance = None

        def emit(kind, label=None, **fields):
            key = (kind, fields.get("name") or label) if kind != "SCENE_CHANGED" else (kind, None)
            last = self.last_emitted.get(key)
            if last is not None and now - last < self.settings.cooldown_seconds:
                return False
            self.last_emitted[key] = now
            event = {"type": kind, **fields}
            if label is not None:
                event["label"] = label
            events.append(event)
            return True

        def transition(state, present):
            if present == (state.since is not None):
                state.candidate_since = None
                return False
            if state.candidate_since is None:
                state.candidate_since = now
            if now - state.candidate_since < self.settings.debounce_seconds:
                return False
            state.since = state.candidate_since if present else None
            state.candidate_since = None
            state.persisted = False
            return True

        if embedding is not None:
            self.last_inference = now
            self.settling_samples = max(0, self.settling_samples - 1)
            self.inferred_pixels = pixels
            if self.previous_embedding is not None:
                distance = 1 - cosine(embedding, self.previous_embedding)
            self.previous_embedding = embedding
            self.raw_scores = scores
            for name, score in scores.items():
                state = self.labels_state[name]
                spec = self.labels[name]
                state.scores.append(score)
                if len(state.scores) > self.settings.smoothing_samples:
                    state.scores.popleft()
                value = sum(state.scores) / len(state.scores)
                active = state.since is not None
                present = value >= (spec.exit if active else spec.enter)
                since = state.since
                if transition(state, present):
                    if present:
                        emit("CONTEXT_ENTERED", name)
                    else:
                        emit("CONTEXT_EXITED", name, duration_seconds=now - since)
                        self.custom_emitted.difference_update(
                            rule.name for rule in self.settings.custom if rule.label == name)

        if detections is not None:
            self.detections = detections
            detected = {item["label"]: item for item in detections}
            for name in self.objects.keys() | detected.keys():
                state = self.objects.setdefault(name, Presence())
                present = name in detected
                if transition(state, present):
                    if present:
                        emit("OBJECT_DETECTED", name, detection=detected[name])
                    else:
                        emit("OBJECT_DISAPPEARED", name)
                if not present and state.since is None and state.candidate_since is None:
                    self.objects.pop(name)

        active_scores = [
            {"label": name, "similarity": sum(state.scores) / len(state.scores),
             "duration_seconds": now - state.since}
            for name, state in self.labels_state.items() if state.since is not None
        ]
        scene = max(active_scores, key=lambda item: item["similarity"], default=None)
        current_label = scene["label"] if scene else None
        semantic_switch = self.scene_label is not None and current_label is not None and (
            current_label != self.scene_label)
        already_reported = semantic_switch and self.reported_pending_exit == self.scene_label
        pixels_indicate_scene = distance is not None and distance >= self.settings.scene_distance
        if not already_reported and (semantic_switch or pixels_indicate_scene):
            announced_label = current_label if current_label != self.scene_label else None
            if emit("SCENE_CHANGED", announced_label, previous_label=self.scene_label,
                    distance=distance, reason="active_label_changed" if semantic_switch else "embedding_distance"):
                if current_label == self.scene_label and current_label is not None:
                    self.reported_pending_exit = current_label
        if current_label is None or self.labels_state[current_label].candidate_since is None:
            self.reported_pending_exit = None
        self.scene_label = current_label

        for item in active_scores:
            name = item["label"]
            seconds = item["duration_seconds"]
            state = self.labels_state[name]
            if not state.persisted and seconds >= self.settings.persist_seconds:
                state.persisted = emit("CONTEXT_PERSISTED", name, duration_seconds=seconds)
            for rule in self.settings.custom:
                if rule.label != name or rule.name in self.custom_emitted or seconds < rule.min_seconds:
                    continue
                if emit("CUSTOM_EVENT", name, name=rule.name, duration_seconds=seconds):
                    self.custom_emitted.add(rule.name)
        if not self.idle and now - self.last_motion >= self.settings.idle_seconds:
            self.idle = emit("SCREEN_IDLE", duration_seconds=now - self.last_motion)

        changed = any(event["type"] == "SCENE_CHANGED" for event in events)
        if changed or any(event["type"] in {"CONTEXT_ENTERED", "CONTEXT_EXITED"} for event in events):
            self.recent.append({"label": current_label, "elapsed_seconds": now - self.started})
        standings = [
            {"label": name, "similarity": score,
             "smoothed_similarity": sum(self.labels_state[name].scores) / len(self.labels_state[name].scores),
             "active": self.labels_state[name].since is not None}
            for name, score in self.raw_scores.items()
        ]
        return {"scene": scene, "events": events, "scene_changed": changed,
                "image_distance": distance, "pixel_change": pixel_change, "idle": self.idle,
                "scores": standings, "objects": self.detections,
                "recent_scenes": list(self.recent)}


def describe(scene: dict | None, config: EngineConfig) -> str:
    if scene is None:
        return "No configured context is active."
    label = next(item for item in config.labels if item.label == scene["label"])
    return label.context or f"The image matches the configured context '{label.label}'."
