"""Process resources, GPU telemetry and low-overhead rates."""

from collections import deque
from time import monotonic

import numpy as np
import psutil


class ResourceSampler:
    def __init__(self):
        self.process = psutil.Process()
        self.process.cpu_percent()
        psutil.cpu_percent()
        self.nvml = self.gpu = None
        try:
            import pynvml
            pynvml.nvmlInit()
            try:
                self.gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
                self.nvml = pynvml
            except pynvml.NVMLError:
                pynvml.nvmlShutdown()
        except (ImportError, OSError):
            pass
        except pynvml.NVMLError:
            pass

    def read(self) -> dict:
        values = {"process_ram_bytes": self.process.memory_info().rss,
                  "system_ram_bytes": psutil.virtual_memory().used,
                  "process_cpu_percent": self.process.cpu_percent(),
                  "system_cpu_percent": psutil.cpu_percent(),
                  "gpu_utilization_percent": None, "gpu_vram_used_bytes": None,
                  "gpu_vram_total_bytes": None}
        if self.gpu is not None:
            try:
                memory = self.nvml.nvmlDeviceGetMemoryInfo(self.gpu)
                values.update(gpu_vram_used_bytes=memory.used, gpu_vram_total_bytes=memory.total)
                values["gpu_utilization_percent"] = self.nvml.nvmlDeviceGetUtilizationRates(self.gpu).gpu
            except self.nvml.NVMLError:
                pass
        return values

    def close(self):
        if self.nvml is not None:
            self.nvml.nvmlShutdown()


class Throughput:
    def __init__(self):
        self.captured = deque(maxlen=1000)
        self.inferred = deque(maxlen=1000)
        self.latencies = deque(maxlen=300)
        self.dropped = self.skipped = self.processed = 0

    def snapshot(self):
        now = monotonic()
        return {"capture_fps": sum(now - ts <= 2 for ts in self.captured) / 2,
                "inference_fps": sum(now - ts <= 2 for ts in self.inferred) / 2,
                "inference_ms": self.latencies[-1] if self.latencies else None,
                "inference_p95_ms": float(np.percentile(self.latencies, 95)) if self.latencies else None,
                "processed": self.processed, "skipped_inferences": self.skipped, "dropped_frames": self.dropped}
