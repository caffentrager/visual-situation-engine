"""Frame processing and thread-safe lifecycle. The capture queue retains one frame."""

from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, RLock, Thread
from time import monotonic

import cv2

from .config import EngineConfig, save_config
from .detection import create_detector, draw_detections
from .metrics import ResourceSampler, Throughput
from .sources import open_source, prepare_rgb
from .temporal import TemporalState, describe
from .vision import Classifier, TipsEncoder


class BusyError(RuntimeError):
    pass


class FrameProcessor:
    def __init__(self, config, encoder, *, cache_text=True):
        self.config = config
        self.encoder = encoder
        self.classifier = Classifier(encoder, config.labels, cache=cache_text)
        if cache_text:
            self.classifier.prepare()
        self.detector = create_detector(config.detector, device=encoder.device, offline=config.model.offline,
                                        cpu_fallback=config.model.cpu_fallback)
        self.inference_ms = None

    def process(self, rgb, state, sample_time, *, force=False, spatial=False):
        pixels, difference, infer = state.observe(rgb, sample_time)
        self.inference_ms = None
        args = {}
        if infer or force or spatial:
            start = monotonic()
            features = self.encoder.encode_image(rgb, spatial=spatial)
            args = {"embedding": features.embedding, "scores": self.classifier.score(features.embedding)}
            self.inference_ms = 1000 * (monotonic() - start)
        detections = self.detector.detect(rgb) if self.detector else None
        snapshot = state.update(sample_time, pixels, difference, detections=detections, **args)
        snapshot.update(score_type="cosine_similarity", inference_performed=bool(args),
                        context=describe(snapshot["scene"], self.config))
        if spatial:
            snapshot["spatial_shape"] = list(features.patches.shape) if features.patches is not None else None
        return snapshot


class Engine:
    def __init__(self, config: EngineConfig, config_path: Path | None = None,
                 *, encoder_factory=TipsEncoder, source_factory=open_source, enricher=None):
        self.config = config
        self.config_path = config_path
        self.encoder_factory = encoder_factory
        self.source_factory = source_factory
        self.enricher = enricher
        self.processor = None
        self._retained_encoder = None
        self.state_lock = Lock()
        self.inference_lock = Lock()
        self.capture_lock = RLock()
        self.external_slot = Lock()
        self.enrichment_slot = Lock()
        self.resources = ResourceSampler()
        self.resources_lock = Lock()
        self.resource_values = {}
        self.resources_sampled = 0.
        self.closing = False
        self.capture = None
        self.worker = None
        self.stop_signal = Event()
        self.error = None
        self.backend = None
        self.frames = Throughput()
        self.preview = None
        self.context = None
        self.context_revision = 0
        self.scene_revision = 0
        self.event_history = deque(maxlen=config.temporal.history_size)
        self.event_id = 0
        self.external_state = TemporalState(config)

    def replace_config(self, config):
        with self.capture_lock:
            if self._active():
                raise BusyError("Stop capture before changing configuration")
            if not self.inference_lock.acquire(blocking=False):
                raise BusyError("An image is currently being analyzed")
            try:
                if self.config_path:
                    save_config(self.config_path, config)
                if config.model != self.config.model:
                    self.processor = None
                elif self.processor is not None and (
                    config.labels != self.config.labels or config.detector != self.config.detector
                ):
                    encoder = self.processor.encoder
                    # Defer recomputing text embeddings until the next frame.
                    self.processor = None
                    self._retained_encoder = encoder
                if config.model != self.config.model:
                    self._retained_encoder = None
                self.external_state = TemporalState(config)
                with self.state_lock:
                    self.config = config
                    self.event_history = deque(self.event_history, maxlen=config.temporal.history_size)
                    self.context = self.preview = None
                    self.context_revision += 1
                    self.scene_revision += 1
                    self.error = None
            finally:
                self.inference_lock.release()

    def upsert_label(self, label):
        with self.capture_lock:
            data = self.config.model_dump()
            labels = data["labels"]
            for index, item in enumerate(labels):
                if item["label"] == label.label:
                    labels[index] = label.model_dump()
                    break
            else:
                labels.append(label.model_dump())
            config = EngineConfig.model_validate(data)
            self.replace_config(config)
            return config

    def _processor(self):
        if self.processor is None:
            encoder = self._retained_encoder or self.encoder_factory(self.config.model)
            self.processor = FrameProcessor(self.config, encoder)
            self._retained_encoder = None
        return self.processor

    def _record(self, snapshot, source, captured_at, latency):
        with self.state_lock:
            for event in snapshot["events"]:
                self.event_id += 1
                event.update(id=self.event_id, timestamp=captured_at, source=source)
                self.event_history.append(event)
            snapshot.update(timestamp=captured_at, source=source)
            prior = self.context
            prior_label = (prior["scene"] or {}).get("label") if prior else None
            label = (snapshot["scene"] or {}).get("label")
            if prior is None or prior["source"] != source or label != prior_label or snapshot["scene_changed"]:
                self.scene_revision += 1
            elif "vlm_context" in prior:
                snapshot["vlm_context"] = prior["vlm_context"]
            self.frames.processed += 1
            if latency is None:
                self.frames.skipped += 1
            else:
                self.frames.inferred.append(monotonic())
                self.frames.latencies.append(latency)
            self.context_revision += 1
            self.context = snapshot

    def _enrich(self, snapshot, rgb):
        if not self.enricher or not snapshot["scene_changed"]:
            return
        if not self.enrichment_slot.acquire(blocking=False):
            return
        with self.state_lock:
            revision = self.scene_revision

        def run():
            try:
                from copy import deepcopy
                text = self.enricher(rgb.copy(), deepcopy(snapshot))
                if isinstance(text, str) and text.strip():
                    with self.state_lock:
                        if self.context is not None and self.scene_revision == revision:
                            self.context = {**self.context, "vlm_context": text.strip()[:4096]}
                            self.context_revision += 1
            except Exception:
                import logging
                logging.getLogger(__name__).warning("VLM enrichment failed", exc_info=True)
            finally:
                self.enrichment_slot.release()

        Thread(target=run, daemon=True, name="vlm-enrichment").start()

    def analyze(self, bgr, *, spatial=False):
        if not self.external_slot.acquire(blocking=False):
            raise BusyError("An external frame is already pending")
        try:
            with self.inference_lock:
                rgb = prepare_rgb(bgr, self.config.capture, self.config.privacy)
                now = monotonic()
                processor = self._processor()
                snapshot = processor.process(rgb, self.external_state, now, force=True, spatial=spatial)
                self._record(snapshot, "external", datetime.now(timezone.utc).isoformat(),
                             processor.inference_ms)
                self._enrich(snapshot, rgb)
                return snapshot
        finally:
            self.external_slot.release()

    def _active(self):
        return ((self.capture is not None and self.capture.is_alive())
                or (self.worker is not None and self.worker.is_alive()))

    def start(self):
        with self.capture_lock:
            if self.closing or self._active():
                raise BusyError("Capture is already running or stopping")
            self.stop_signal = Event()
            done = Event()
            video_ready = Event()
            frames = Queue(maxsize=1)
            idle = Event()
            state = TemporalState(self.config)
            with self.state_lock:
                self.error = self.backend = self.preview = self.context = None
                self.context_revision += 1
                self.scene_revision += 1
                self.frames = Throughput()
            self.capture = Thread(target=self._capture, args=(frames, done, idle, video_ready),
                                  daemon=True, name="capture")
            self.worker = Thread(target=self._consume, args=(frames, done, idle, state, video_ready),
                                 daemon=True, name="inference")
            self.capture.start()
            self.worker.start()

    def _capture(self, frames, done, idle, video_ready):
        settings = self.config.capture
        try:
            if settings.kind == "video":
                while not video_ready.wait(.1):
                    if self.stop_signal.is_set():
                        return
                if self.stop_signal.is_set():
                    return
            with self.source_factory(settings) as (read, backend, media_fps):
                with self.state_lock:
                    self.backend = backend
                read_failures = 0
                deadline = monotonic()
                media_skip = 0.
                while not self.stop_signal.is_set():
                    try:
                        bgr = read()
                    except EOFError:
                        break
                    if bgr is None:
                        read_failures += 1
                        if read_failures >= 30:
                            raise RuntimeError("Capture produced no frames")
                    else:
                        read_failures = 0
                        rgb = prepare_rgb(bgr, settings, self.config.privacy)
                        self._offer(frames, rgb)
                    rate = settings.idle_fps if settings.adaptive_fps and idle.is_set() else settings.fps
                    if media_fps:
                        rate = min(media_fps, settings.fps)
                        media_skip += media_fps / rate - 1
                        try:
                            while media_skip >= 1:
                                read()
                                media_skip -= 1
                        except EOFError:
                            break
                    deadline = max(deadline + 1 / rate, monotonic())
                    self.stop_signal.wait(max(0., deadline - monotonic()))
        except Exception as error:
            self._fail(error)
        finally:
            done.set()

    def _publish_preview(self, rgb, detections=None):
        if not self.config.privacy.preview:
            return
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if detections:
            draw_detections(bgr, detections)
        success, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if success:
            with self.state_lock:
                if not self.stop_signal.is_set():
                    self.preview = jpeg.tobytes()

    def _offer(self, frames, rgb):
        now = monotonic()
        timestamp = datetime.now(timezone.utc).isoformat()
        with self.state_lock:
            self.frames.captured.append(now)
        if self.config.detector.kind == "none":
            self._publish_preview(rgb)
        item = (rgb, now, timestamp)
        try:
            frames.put_nowait(item)
        except Full:
            try:
                frames.get_nowait()
            except Empty:
                pass
            else:
                with self.state_lock:
                    self.frames.dropped += 1
            frames.put_nowait(item)

    def _consume(self, frames, done, idle, state, video_ready):
        try:
            if self.config.capture.kind == "video":
                with self.inference_lock:
                    if not self.stop_signal.is_set():
                        self._processor()
                video_ready.set()
            while not self.stop_signal.is_set():
                try:
                    rgb, sample_time, timestamp = frames.get(timeout=.1)
                except Empty:
                    if done.is_set():
                        break
                    continue
                with self.inference_lock:
                    if self.stop_signal.is_set():
                        break
                    processor = self._processor()
                    snapshot = processor.process(rgb, state, sample_time)
                    if self.stop_signal.is_set():
                        break
                    self._record(snapshot, self.config.capture.kind, timestamp, processor.inference_ms)
                    if processor.detector is not None:
                        self._publish_preview(rgb, snapshot["objects"])
                    self._enrich(snapshot, rgb)
                if snapshot["idle"]:
                    idle.set()
                else:
                    idle.clear()
        except Exception as error:
            self._fail(error)
        finally:
            with self.state_lock:
                self.preview = None

    def _fail(self, error):
        with self.state_lock:
            self.error = f"{type(error).__name__}: {error}"
        self.stop_signal.set()

    def stop(self):
        with self.capture_lock:
            self.stop_signal.set()
            for thread in (self.capture, self.worker):
                if thread is not None:
                    thread.join(timeout=.75)
            with self.state_lock:
                self.preview = None
                self.scene_revision += 1
        return self.status()

    def close(self):
        self.closing = True
        self.stop()
        with self.resources_lock:
            self.resources.close()

    def status(self):
        with self.capture_lock, self.state_lock:
            active = self._active()
            encoder = self.processor.encoder if self.processor is not None else self._retained_encoder
            return {"capturing": active and not self.stop_signal.is_set(), "worker_active": active,
                    "source": self.config.capture.kind if active else None, "capture_backend": self.backend,
                    "model_loaded": encoder is not None, "model": self.config.model.id,
                    "detector": self.config.detector.kind,
                    "device": encoder.device if encoder else None,
                    "precision": encoder.precision if encoder else None,
                    "fallback_reason": encoder.fallback_reason if encoder else None,
                    "external_enrichment": self.enricher is not None, "error": self.error}

    def get_context(self):
        with self.state_lock:
            return self.context_revision, self.context

    def get_events(self, after: int, limit: int):
        with self.state_lock:
            items = [event for event in self.event_history if event["id"] > after]
            return items[:limit]

    def metrics(self):
        with self.resources_lock:
            if monotonic() - self.resources_sampled >= .8:
                self.resource_values = self.resources.read()
                self.resources_sampled = monotonic()
            resource_values = self.resource_values.copy()
        with self.state_lock:
            return {**resource_values, **self.frames.snapshot()}
