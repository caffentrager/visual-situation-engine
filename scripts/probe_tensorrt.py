"""Research-only TensorRT test for the fixed-size B/14 image ONNX graph."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from visual_situation.config import ModelSettings
from visual_situation.vision import TipsEncoder


def cuda_latency(call):
    stream = torch.cuda.current_stream()
    with torch.inference_mode():
        for _ in range(6):
            call()
        stream.synchronize()
        elapsed = []
        for _ in range(40):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            call()
            end.record(stream)
            end.synchronize()
            elapsed.append(start.elapsed_time(end))
    return {name: float(np.percentile(elapsed, q)) for name, q in [("p50", 50), ("p95", 95), ("p99", 99)]}


def build(trt, logger, onnx_path, workspace_mib):
    builder = trt.Builder(logger)
    graph = builder.create_network(0)
    parser = trt.OnnxParser(graph, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(index)) for index in range(parser.num_errors)]
        raise RuntimeError("ONNX parser rejected the graph\n" + "\n".join(errors))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib * 2**20)
    config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level = 2
    started = perf_counter()
    serialized = builder.build_serialized_network(graph, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")
    return bytes(serialized), (perf_counter() - started) * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, default=Path(".runtime/onnx/tipsv2-b14-image-224-static.onnx"))
    parser.add_argument("--engine", type=Path, default=Path(".runtime/onnx/tipsv2-b14-image-224.plan"))
    parser.add_argument("--workspace-mib", type=int, default=768)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    isolated = Path(".runtime/tensorrt").resolve()
    if isolated.is_dir():
        sys.path.insert(0, str(isolated))
    import tensorrt as trt

    os.environ.setdefault("HF_HOME", str(Path(".runtime/huggingface").resolve()))
    logger = trt.Logger(trt.Logger.WARNING)
    plan, build_ms = build(trt, logger, args.onnx.resolve(), args.workspace_mib)
    args.engine.write_bytes(plan)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("TensorRT engine could not be loaded")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("TensorRT execution context could not be allocated")
    pixels = torch.rand(1, 3, 224, 224, generator=torch.Generator().manual_seed(42)).cuda()
    output = torch.empty((1, 768), dtype=torch.float32, device="cuda")
    for name, tensor in {"pixel_values": pixels, "embedding": output}.items():
        if (tuple(engine.get_tensor_shape(name)) != tuple(tensor.shape)
                or engine.get_tensor_dtype(name) != trt.float32
                or not context.set_tensor_address(name, tensor.data_ptr())):
            raise RuntimeError(f"TensorRT tensor {name} does not match the image ONNX graph")
    encoder = TipsEncoder(ModelSettings(device="cuda", precision="fp16", offline=True, cpu_fallback=False))
    half_pixels = pixels.half()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def trt_run():
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT inference failed")

    def torch_run():
        model_out = encoder.model.get_image_features(pixel_values=half_pixels).pooler_output
        return torch.nn.functional.normalize(model_out.float(), dim=-1)

    with torch.cuda.stream(stream), torch.inference_mode():
        trt_run()
        reference = torch_run()
        max_error = float((reference - output).abs().max().item())
        agreement = float(torch.nn.functional.cosine_similarity(reference, output).item())
        trt_latency = cuda_latency(trt_run)
        torch_latency = cuda_latency(torch_run)
    report = {"measurement": "measured", "model": encoder.settings.id, "gpu": torch.cuda.get_device_name(),
              "input": [1, 3, 224, 224], "tensorrt": trt.__version__, "torch": torch.__version__,
              "workspace_limit_mib": args.workspace_mib, "tensorrt_engine_build_ms": build_ms,
              "tensorrt_engine_bytes": len(plan), "precision": "FP16 allowed by TensorRT builder",
              "tensorrt_gpu_ms": trt_latency, "torch_fp16_gpu_ms": torch_latency,
              "max_abs_error_to_torch_fp16": max_error, "cosine_to_torch_fp16": agreement}
    print(json.dumps(report, indent=2))
    if agreement < .999 or max_error > .006 or not np.isfinite(agreement):
        raise SystemExit("TensorRT output differs from the PyTorch FP16 reference")
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
