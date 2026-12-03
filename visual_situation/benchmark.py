"""Run measured model, temporal, and resource benchmarks on local inputs."""

import argparse
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import cv2
import numpy as np

from .config import EngineConfig, Label, load_config
from .engine import FrameProcessor
from .metrics import ResourceSampler
from .sources import prepare_rgb
from .temporal import TemporalState
from .vision import MODEL_CATALOG, TipsEncoder


def summary(values):
    if not values:
        return None
    percentiles = np.percentile(values, [50, 95, 99])
    return {"mean": float(np.mean(values)), "p50": float(percentiles[0]), "p95": float(percentiles[1]),
            "p99": float(percentiles[2]), "max": float(max(values))}


def built_in():
    red = np.zeros((360, 640, 3), dtype=np.uint8)
    green = red.copy()
    cv2.rectangle(red, (125, 34), (515, 326), (230, 10, 20), -1)
    cv2.circle(green, (320, 180), 152, (10, 225, 22), -1)
    images = {"red": red, "green": green}
    labels = [
        Label(label="red", prompts=["a big red rectangle on a black background"], enter=.14, exit=.11),
        Label(label="green", prompts=["a green circle on a black background"], enter=.14, exit=.11),
    ]
    frames = []
    for index in range(32):
        key = "red" if (index // 8) % 2 == 0 else "green"
        start = index % 8 == 0
        row = {"seconds": index / 5, "expected_label": key,
               "scene_changed": start and index > 0, "expected_events": []}
        if start:
            row["expected_events"].append({"type": "CONTEXT_ENTERED", "label": key})
        frames.append((images[key], row))
    return labels, frames


def dataset(path):
    labels, frames = built_in()
    if path is None:
        return labels, frames
    content = json.loads(path.read_text(encoding="utf-8-sig"))
    labels = [Label.model_validate(item) for item in content["labels"]]
    frames = []
    previous = -1
    for item in content["frames"]:
        now = float(item["seconds"])
        if not np.isfinite(now) or now < 0 or now <= previous:
            raise ValueError("Manifest timestamps must be finite, nonnegative and strictly increasing")
        previous = now
        frame_path = path.parent / item["image"]
        bgr = cv2.imdecode(np.frombuffer(frame_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not load {frame_path}")
        frames.append((cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), item))
    if not frames:
        raise ValueError("Manifest has no frames")
    return labels, frames


def match_events(expected, actual, window):
    delays = []
    available = set(range(len(actual)))
    for when, truth in expected:
        for index, (time, event, process_ms) in enumerate(actual):
            if index in available and 0 <= time - when <= window and all(
                event.get(key) == value for key, value in truth.items()
            ):
                delays.append((time - when) * 1000 + process_ms)
                available.remove(index)
                break
    return delays


def temporal_benchmark(processor, frames, args):
    state = TemporalState(processor.config)
    results, truth_events, predicted_events = [], [], []
    top_correct = stable_correct = classified = positive = negative = 0
    for rgb, row in frames:
        rgb = prepare_rgb(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), processor.config.capture,
                          processor.config.privacy)
        when = float(row["seconds"])
        started = perf_counter()
        observation = processor.process(rgb, state, when)
        process_ms = (perf_counter() - started) * 1000
        label = observation["scene"]["label"] if observation["scene"] else None
        scores = {item["label"]: item["similarity"] for item in observation["scores"]}
        proposed = max(scores, key=scores.get, default=None)
        if "expected_label" in row:
            classified += 1
            top_correct += proposed == row["expected_label"]
            stable_correct += label == row["expected_label"]
        if row.get("scene_changed") is True:
            positive += 1
            truth_events.append((when, {"type": "SCENE_CHANGED"}))
        elif row.get("scene_changed") is False:
            negative += 1
        truth_events.extend((when, event) for event in row.get("expected_events", []))
        predicted_events.extend((when, event, process_ms) for event in observation["events"])
        results.append({"seconds": when, "expected_label": row.get("expected_label"),
                        "top_label": proposed, "active_label": label, "scores": scores,
                        "inference_ms": processor.inference_ms, "frame_ms": process_ms,
                        "events": observation["events"]})
    scene_expected = [item for item in truth_events if item[1]["type"] == "SCENE_CHANGED"]
    scene_predicted = [item for item in predicted_events if item[1]["type"] == "SCENE_CHANGED"]
    scene_delays = match_events(scene_expected, scene_predicted, args.match_window)
    event_delays = match_events(truth_events, predicted_events, args.match_window)
    tp = len(scene_delays)
    fp = len(scene_predicted) - tp
    all_scenes_annotated = positive + negative == len(results)
    times = [row["inference_ms"] for row in results if row["inference_ms"] is not None]
    return {"frames": len(results), "inference_calls": len(times),
            "inference_ms": summary(times), "pipeline_frame_ms": summary([item["frame_ms"] for item in results]),
            "top1_accuracy": top_correct / classified if classified else None,
            "active_label_accuracy": stable_correct / classified if classified else None,
            "scene_change": {"true_positive": tp, "false_positive": fp if all_scenes_annotated else None,
                             "false_negative": positive - tp,
                             "accuracy": (tp + max(0, negative - fp)) / len(results)
                             if all_scenes_annotated else None,
                             "precision": tp / len(scene_predicted)
                             if all_scenes_annotated and scene_predicted else None,
                             "recall": tp / positive if positive else None},
            "event_matches": len(event_delays), "expected_events": len(truth_events),
            "event_detection_delay_ms": summary(event_delays), "samples": results}


def run(args):
    recorded_at = datetime.now(timezone.utc).isoformat()
    config = load_config(args.config) if args.config else EngineConfig()
    labels, frames = dataset(args.manifest)
    config.labels = labels
    config.model = config.model.model_copy(update={"id": args.model, "device": args.device,
                                                   "precision": args.precision, "image_size": args.size,
                                                   "offline": not args.download, "cpu_fallback": False,
                                                   "inference_mode": not args.no_inference_mode})
    config.temporal.change_gate = not args.no_gate
    resources = ResourceSampler()
    usage = []
    finished = Event()

    def sample():
        while not finished.wait(.2):
            usage.append(resources.read())

    baseline = resources.read()
    monitor = Thread(target=sample, daemon=True)
    monitor.start()
    try:
        t0 = perf_counter()
        encoder = TipsEncoder(config.model)
        load_ms = (perf_counter() - t0) * 1000
        image = frames[0][0]
        t0 = perf_counter()
        encoder.encode_image(image, spatial=True)
        first_image_ms = (perf_counter() - t0) * 1000
        t0 = perf_counter()
        processor = FrameProcessor(config, encoder, cache_text=not args.no_text_cache)
        startup_text_ms = (perf_counter() - t0) * 1000
        latencies = []
        for index in range(args.iterations):
            rgb = frames[index % len(frames)][0]
            t0 = perf_counter()
            vector = encoder.encode_image(rgb).embedding
            processor.classifier.score(vector)
            latencies.append((perf_counter() - t0) * 1000)
        measured = temporal_benchmark(processor, frames, args)
        gpu_peak = (encoder.torch.cuda.max_memory_reserved() if encoder.device == "cuda" else None)
        gpu_allocated = (encoder.torch.cuda.max_memory_allocated() if encoder.device == "cuda" else None)
    finally:
        finished.set()
        monitor.join()
        usage.append(resources.read())
        resources.close()

    return {
        "measurement": "measured", "recorded_at_utc": recorded_at, "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": encoder.torch.__version__, "model": config.model.id, "device": encoder.device,
        "gpu": encoder.torch.cuda.get_device_name() if encoder.device == "cuda" else None,
        "precision": encoder.precision, "size": args.size, "iterations": args.iterations,
        "manifest": str(args.manifest) if args.manifest else "generated red rectangle / green circle",
        "config": config.model_dump(mode="json"),
        "options": {"change_gate": not args.no_gate, "text_cache": not args.no_text_cache,
                    "inference_mode": not args.no_inference_mode, "match_window_seconds": args.match_window},
        "model_load_ms": load_ms, "first_image_inference_with_patches_ms": first_image_ms,
        "text_prepare_ms": startup_text_ms if not args.no_text_cache else None,
        "steady_image_and_classification_ms": summary(latencies),
        "sustained_serial_fps": 1000 / float(np.mean(latencies)),
        "fastest_sample_equivalent_fps": 1000 / min(latencies),
        "torch_peak_vram_reserved_bytes": gpu_peak, "torch_peak_vram_allocated_bytes": gpu_allocated,
        "hardware_baseline": baseline,
        "resources": {key: summary([item[key] for item in usage if item[key] is not None])
                      for key in baseline},
        "temporal": measured,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--model", default="google/tipsv2-b14", choices=MODEL_CATALOG)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--match-window", type=float, default=1.)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--no-gate", action="store_true")
    parser.add_argument("--no-text-cache", action="store_true")
    parser.add_argument("--no-inference-mode", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.size < 112 or args.size > 672 or args.size % 14:
        parser.error("--size must be a multiple of 14 between 112 and 672")
    if args.iterations < 1 or not np.isfinite(args.match_window) or args.match_window < 0:
        parser.error("Choose a positive iteration count and a finite, nonnegative match window")
    os.environ.setdefault("HF_HOME", str(Path(".runtime/huggingface").resolve()))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    report = json.dumps(run(args), indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(args.output)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
