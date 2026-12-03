from contextlib import contextmanager
from io import BytesIO
import os
import sys
from time import monotonic, sleep
from types import SimpleNamespace

import cv2

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from starlette.websockets import WebSocketDisconnect

from visual_situation.api import create_app
from visual_situation.config import (
    CaptureSettings, CustomRule, EngineConfig, Label, PrivacySettings, Rectangle, TemporalSettings,
    load_config,
)
from visual_situation.engine import Engine, FrameProcessor
from visual_situation.sources import prepare_rgb
from visual_situation.temporal import TemporalState
from visual_situation.vision import Classifier, ImageFeatures


class FakeEncoder:
    precision = "fp32"
    device = "cpu"
    fallback_reason = None

    def __init__(self, _settings):
        self.calls = 0

    def encode_image(self, rgb, *, spatial=False):
        vector = np.array([1., 0.] if rgb.mean() < 100 else [0., 1.])
        return ImageFeatures(vector, np.zeros((2, 2, 2)) if spatial else None)

    def encode_text(self, prompts):
        self.calls += 1
        return np.array([[1., 0.] if prompt == "dark" else [0., 1.] for prompt in prompts])


@pytest.fixture
def config():
    return EngineConfig(
        labels=[Label(label="dark", prompts=["dark"], enter=.8, exit=.55),
                Label(label="light", prompts=["light"], enter=.8, exit=.55)],
        temporal=TemporalSettings(smoothing_samples=1, debounce_seconds=.1, cooldown_seconds=.3,
                                  persist_seconds=.5, idle_seconds=1, max_inference_interval=.4,
                                  custom=[CustomRule(label="dark", name="dark-long", min_seconds=.3)]),
    )


def frame(value):
    return np.full((80, 100, 3), value, dtype=np.uint8)


def png(value):
    output = BytesIO()
    Image.fromarray(frame(value)).save(output, format="PNG")
    return output.getvalue()


def test_roi_and_masks_are_applied_before_resize():
    bgr = np.full((80, 100, 3), (8, 20, 255), dtype=np.uint8)
    region = Rectangle(x=20, y=20, width=40, height=40)
    settings = CaptureSettings(width=32, height=32, roi=region)
    privacy = PrivacySettings(masks=[Rectangle(x=20, y=20, width=20, height=40)])
    rgb = prepare_rgb(bgr, settings, privacy)
    assert rgb.shape == (32, 32, 3)
    assert not rgb[:, :16].any()
    assert tuple(rgb[0, 24]) == (255, 20, 8)
    assert bgr[20, 20, 2] == 255
    with pytest.raises(ValueError, match="outside"):
        prepare_rgb(frame(1)[:, :25], settings, privacy)


def test_text_cache_deduplicates_prompts(config):
    encoder = FakeEncoder(config.model)
    classifier = Classifier(encoder, config.labels + [Label(label="both", prompts=["dark", "light"])])
    classifier.prepare()
    assert classifier.score(np.array([1., 0.])) == {"dark": 1., "light": 0., "both": 1.}
    assert classifier.score(np.array([0., 1.]))["both"] == 1.
    assert encoder.calls == 1


def test_temporal_debounce_persist_idle_and_scene(config):
    state = TemporalState(config)
    processor = FrameProcessor(config, FakeEncoder(config.model))
    timeline = []
    snapshots = []
    for value, time in [(0, 0), (0, .45), (0, .7), (0, 1.1), (0, 1.3),
                        (255, 1.6), (255, 2.1)]:
        snapshot = processor.process(frame(value), state, time)
        snapshots.append(snapshot)
        timeline.extend(event["type"] for event in snapshot["events"])
    assert snapshots[0]["scene"] is None
    assert not snapshots[2]["inference_performed"]
    assert snapshots[-1]["scene"]["label"] == "light"
    assert timeline.count("SCREEN_IDLE") == 1
    assert timeline.count("SCENE_CHANGED") == 1
    assert {"CONTEXT_ENTERED", "CONTEXT_EXITED", "CONTEXT_PERSISTED", "CUSTOM_EVENT"} <= set(timeline)


def test_hysteresis_and_object_lifecycle(config):
    config.temporal.debounce_seconds = 0
    state = TemporalState(config)
    for i, (score, seen) in enumerate([(1, True), (.7, True), (.54, False)]):
        pixels, change, _ = state.observe(frame(i), float(i))
        snapshot = state.update(float(i), pixels, change, np.array([1., 0.]),
                                {"dark": score}, [{"label": "person", "bbox_xyxy": [0, 0, 1, 1]}] if seen else [])
        if i == 0:
            assert "OBJECT_DETECTED" in {e["type"] for e in snapshot["events"]}
        if i == 1:
            assert snapshot["scene"]["label"] == "dark"
        if i == 2:
            assert snapshot["scene"] is None
            assert "OBJECT_DISAPPEARED" in {e["type"] for e in snapshot["events"]}


def test_change_gate_confirms_short_contexts(config):
    config.temporal.max_inference_interval = 4
    config.temporal.smoothing_samples = 2
    processor = FrameProcessor(config, FakeEncoder(config.model))
    state = TemporalState(config)
    snapshots = [processor.process(frame(value), state, now)
                 for value, now in [(0, 0), (0, .2), (0, .4), (255, .6), (255, .8), (255, 1.)]]
    assert not snapshots[2]["inference_performed"]
    assert snapshots[-1]["scene"]["label"] == "light"
    assert snapshots[-1]["inference_performed"]


def test_api_and_websocket_contract(config, tmp_path):
    config.temporal.debounce_seconds = 0
    path = tmp_path / "config.json"
    app = create_app(engine=Engine(config, path, encoder_factory=FakeEncoder))
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/").status_code == 200
        assert client.get("/dashboard/app.js").status_code == 200
        assert client.get("/health").json() == {"ok": True, "auth_required": False}
        assert client.get("/context").json() is None
        assert client.get("/models").json()[0]["default"]
        assert client.get("/metrics").json()["processed"] == 0
        assert client.post("/analyze", content=b"untyped").status_code == 415
        assert client.post("/analyze", content=b"bad", headers={"Content-Type": "image/png"}).status_code == 422
        response = client.post("/analyze?spatial=true", content=png(0), headers={"Content-Type": "image/png"})
        assert response.status_code == 200, response.text
        assert response.json()["spatial_shape"] == [2, 2, 2]
        assert response.json()["score_type"] == "cosine_similarity"
        with client.websocket_connect("ws://localhost/ws/events") as stream:
            entered = stream.receive_json()
            assert entered["type"] == "CONTEXT_ENTERED"
            assert client.get("/events", params={"after": entered["id"]}).json() == []
        with client.websocket_connect("ws://localhost/ws/context") as stream:
            assert stream.receive_json()["scene"]["label"] == "dark"
        with client.websocket_connect("ws://localhost/ws/metrics") as stream:
            assert stream.receive_json()["processed"] == 1
        saved = client.post("/labels", json={"label": "new", "prompts": ["dark"]})
        assert saved.status_code == 200
        assert load_config(path).labels[-1].label == "new"
        assert client.put("/config", json=saved.json()).status_code == 200


def test_auth_and_origin(config):
    token = "test-token-only-for-automated-test"
    with pytest.raises(ValueError):
        create_app(config, allow_remote=True)
    app = create_app(token=token, allow_remote=True, engine=Engine(config, encoder_factory=FakeEncoder))
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/status").status_code == 401
        assert client.get("/status", headers={"Authorization": f"Bearer {token}"}).status_code == 200
        assert client.get("/health", headers={"Origin": "https://different.invalid"}).status_code == 403
        with pytest.raises(WebSocketDisconnect) as error:
            with client.websocket_connect("/ws/context") as stream:
                stream.send_json({"token": "wrong"})
                stream.receive_json()
        assert error.value.code == 1008
        with client.websocket_connect("/ws/context") as stream:
            stream.send_json({"token": token})
            assert stream.receive_json() is None


def test_capture_api_masks_and_stops(config):
    @contextmanager
    def source(_settings):
        yield lambda: frame(255), "fixture", None

    config.privacy = PrivacySettings(masks=[Rectangle(x=0, y=0, width=100, height=80)])
    engine = Engine(config, encoder_factory=FakeEncoder, source_factory=source)
    with TestClient(create_app(engine=engine), base_url="http://127.0.0.1") as client:
        assert client.post("/capture/start").status_code == 202
        assert client.post("/capture/start").status_code == 409
        assert client.put("/config", json=config.model_dump()).status_code == 409
        expires = monotonic() + 3
        while monotonic() < expires:
            response = client.get("/preview.jpg")
            if response.status_code == 200:
                break
            sleep(.03)
        assert response.status_code == 200
        assert np.asarray(Image.open(BytesIO(response.content))).max() == 0
        assert not client.post("/capture/stop").json()["capturing"]
        assert client.get("/preview.jpg").status_code == 404


def test_object_events_continue_when_semantic_inference_is_skipped(config, monkeypatch):
    config.temporal.debounce_seconds = 0.
    detection = {"label": "person", "score": .9, "bbox_xyxy": [.2, .2, .8, .8]}
    observations = iter(([], [detection], []))
    monkeypatch.setattr("visual_situation.engine.create_detector",
                        lambda *_args, **_kwargs: SimpleNamespace(detect=lambda _rgb: next(observations)))
    processor = FrameProcessor(config, FakeEncoder(config.model))
    state = TemporalState(config)

    assert processor.process(frame(0), state, 1.)["inference_performed"]
    entered = processor.process(frame(0), state, 1.1)
    assert not entered["inference_performed"]
    assert entered["objects"] == [detection]
    assert entered["events"][0]["type"] == "OBJECT_DETECTED"
    left = processor.process(frame(0), state, 1.2)
    assert not left["objects"]
    assert left["events"][0]["type"] == "OBJECT_DISAPPEARED"


def test_capture_preview_draws_boxes_on_the_detected_frame(config, monkeypatch):
    @contextmanager
    def source(_settings):
        values = iter([35, 145] * 100)
        yield lambda: frame(next(values)), "fixture", None

    def detect(rgb):
        left = .15 if rgb[0, 0, 0] == 35 else .65
        return [{"label": "person", "score": .9, "bbox_xyxy": [left, .2, left + .18, .85]}]

    config.detector.kind = "ssdlite-person"
    monkeypatch.setattr("visual_situation.engine.create_detector",
                        lambda *_args, **_kwargs: SimpleNamespace(detect=detect))
    engine = Engine(config, encoder_factory=FakeEncoder, source_factory=source)
    with TestClient(create_app(engine=engine), base_url="http://127.0.0.1") as client:
        assert client.post("/capture/start").status_code == 202
        levels = set()
        expires = monotonic() + 3
        while len(levels) < 2 and monotonic() < expires:
            response = client.get("/preview.jpg")
            if response.status_code == 200:
                rgb = np.asarray(Image.open(BytesIO(response.content))).astype(int)
                dark = rgb[-1, 0, 0] < 90
                levels.add(dark)
                x = 15 if dark else 64
                other = 64 if dark else 15
                assert rgb[45, x, 1] - rgb[45, x, 0] > 60
                assert abs(rgb[45, other, 1] - rgb[45, other, 0]) < 12
            sleep(.03)
        assert len(levels) == 2


def test_local_default_rejects_untrusted_host(config):
    app = create_app(engine=Engine(config, encoder_factory=FakeEncoder))
    with TestClient(app, base_url="http://public.invalid") as client:
        assert client.get("/health").status_code == 403


def test_local_video_is_sampled_and_releases_at_eof(config, tmp_path):
    path = tmp_path / "capture.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (100, 80))
    if not writer.isOpened():
        pytest.skip("OpenCV build does not provide the MJPG video writer")
    for index in range(12):
        writer.write(frame(0 if index < 6 else 255))
    writer.release()
    config.capture = CaptureSettings(kind="video", video_path=str(path), fps=6)
    config.temporal.debounce_seconds = 0
    engine = Engine(config, encoder_factory=FakeEncoder)
    with TestClient(create_app(engine=engine), base_url="http://localhost") as client:
        assert client.post("/capture/start").status_code == 202
        timeout = monotonic() + 5
        while engine.status()["worker_active"] and monotonic() < timeout:
            sleep(.03)
        status = engine.status()
        assert not status["worker_active"] and status["error"] is None
        assert status["capture_backend"] == "opencv"
        assert engine.metrics()["processed"] == 6
        assert engine.get_context()[1]["scene"]["label"] == "light"


@pytest.mark.skipif(sys.platform != "win32" or os.environ.get("VISION_TEST_DESKTOP") != "1",
                    reason="requires an interactive Windows desktop")
def test_dxgi_mask_and_adaptive_sampling(config):
    area = Rectangle(x=0, y=0, width=64, height=64)
    config.capture = CaptureSettings(desktop_backend="dxgi", fps=6, idle_fps=2, roi=area)
    config.privacy = PrivacySettings(masks=[area], preview=True)
    config.temporal.idle_seconds = 3
    engine = Engine(config, encoder_factory=FakeEncoder)
    try:
        engine.start()
        timeout = monotonic() + 3
        while engine.preview is None and engine.status()["error"] is None and monotonic() < timeout:
            sleep(.05)
        assert engine.preview is not None, engine.status()
        assert np.asarray(Image.open(BytesIO(engine.preview))).max() == 0
        sleep(2)
        active = engine.metrics()["capture_fps"]
        sleep(3.3)
        idle = engine.metrics()["capture_fps"]
        print(f"DXGI capture FPS: active={active}, idle={idle}")
        assert active >= 4 and 1 <= idle <= 3
        assert engine.status()["capture_backend"] == "dxgi"
    finally:
        engine.close()
