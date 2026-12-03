"""Research-only probe for fixed-shape B/14 global embeddings."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
import torch

from visual_situation.config import ModelSettings
from visual_situation.vision import TipsEncoder


class ImageTower(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.vision_model = model.vision_model

    def forward(self, pixel_values):
        embedding = self.vision_model(pixel_values=pixel_values).pooler_output
        return torch.nn.functional.normalize(embedding, dim=-1)


class TextTower(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.text_model = model.text_model

    def forward(self, input_ids, attention_mask):
        embedding = self.text_model(input_ids=input_ids, attention_mask=attention_mask).pooler_output
        return torch.nn.functional.normalize(embedding, dim=-1)


def steady_latency(call):
    for _ in range(2):
        call()
    timings = []
    for _ in range(15):
        started = perf_counter()
        call()
        timings.append(1000 * (perf_counter() - started))
    return {"p50": float(np.percentile(timings, 50)), "p95": float(np.percentile(timings, 95))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tower", choices=["image", "text"], required=True)
    parser.add_argument("--size", type=int, default=224, choices=[224, 448])
    parser.add_argument("--static-positions", action="store_true",
                        help="Precompute the exact position embeddings for the fixed image size")
    parser.add_argument("--directory", type=Path, default=Path(".runtime/onnx"))
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.static_positions and args.tower != "image":
        parser.error("--static-positions requires --tower image")
    os.environ.setdefault("HF_HOME", str(Path(".runtime/huggingface").resolve()))
    encoder = TipsEncoder(ModelSettings(device="cpu", precision="fp32", image_size=args.size, offline=True))
    if args.tower == "image":
        module = ImageTower(encoder.model).eval()
        inputs = (torch.rand(1, 3, args.size, args.size, generator=torch.Generator().manual_seed(42)),)
        names = ["pixel_values"]
        rgb = (inputs[0][0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        inputs = (torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255,)
        native = encoder.encode_image(rgb).embedding[None, :]
        if args.static_positions:
            layer = module.vision_model.embeddings
            patches = (args.size // module.vision_model.config.patch_size) ** 2
            template = torch.empty(1, patches + 1, module.vision_model.config.hidden_size)
            with torch.no_grad():
                fixed = layer.interpolate_pos_encoding(template, args.size, args.size)
            layer.position_embeddings = torch.nn.Parameter(fixed, requires_grad=False)
    else:
        module = TextTower(encoder.model).eval()
        prompts = ["a black screen", "a bright street"]
        fields = encoder.processor(text=prompts, padding=True, truncation=True, max_length=64,
                                   return_tensors="pt")
        names = ["input_ids", "attention_mask"]
        inputs = tuple(fields[name] for name in names)
        native = encoder.encode_text(prompts)
    args.directory.mkdir(parents=True, exist_ok=True)
    suffix = "-static" if args.static_positions else ""
    path = args.directory / f"tipsv2-b14-{args.tower}-{args.size}{suffix}.onnx"
    with torch.no_grad():
        torch.onnx.export(module, inputs, path, input_names=names, output_names=["embedding"],
                          dynamo=True, opset_version=20,
                          external_data=True, verbose=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 6
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    feeds = {name: value.numpy() for name, value in zip(names, inputs, strict=True)}
    result = session.run(None, feeds)[0]
    max_error = float(np.max(np.abs(result - native)))
    minimum_cosine = float(np.min((result * native).sum(axis=-1)))

    def run_torch():
        with torch.inference_mode():
            return module(*inputs)

    report = json.dumps({"measurement": "measured", "tower": args.tower, "image_size": args.size,
                         "input_shapes": {key: list(value.shape) for key, value in feeds.items()},
                         "output_shape": list(result.shape), "provider": session.get_providers()[0],
                         "max_abs_error": max_error, "min_cosine": minimum_cosine,
                         "onnxruntime": ort.__version__, "torch": torch.__version__,
                         "static_positions": args.static_positions,
                         "ort_cpu_ms": steady_latency(lambda: session.run(None, feeds)),
                         "torch_cpu_ms": steady_latency(run_torch)}, indent=2)
    print(report)
    if minimum_cosine < .9999 or max_error > .001:
        raise SystemExit("Exported output differs from the native model")
    if args.report:
        args.report.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
