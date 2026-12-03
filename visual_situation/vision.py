"""Replaceable image/text encoder and zero-shot scoring."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from PIL import Image

from .config import Label, ModelSettings


MODEL_CATALOG = {
    "google/tipsv2-b14": {"vision_params": "85.7M", "text_params": "109.6M", "dimension": 768},
    "google/tipsv2-l14": {"vision_params": "303.2M", "text_params": "183.9M", "dimension": 1024},
    "google/tipsv2-so400m14": {"vision_params": "412.4M", "text_params": "448.3M", "dimension": 1152},
    "google/tipsv2-g14": {"vision_params": "1.1B", "text_params": "389.1M", "dimension": 1536},
}


@dataclass
class ImageFeatures:
    embedding: np.ndarray
    patches: np.ndarray | None = None  # height, width, channels


class VisionEncoder(Protocol):
    device: str
    precision: str
    fallback_reason: str | None

    def encode_image(self, rgb: np.ndarray, *, spatial: bool = False) -> ImageFeatures: ...
    def encode_text(self, prompts: list[str]) -> np.ndarray: ...


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    """Both arguments are unit vectors produced by an encoder."""
    return float(np.clip(left @ right, -1, 1))


class TipsEncoder:
    def __init__(self, settings: ModelSettings):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.settings = settings
        self.torch = torch
        self.fallback_reason = None
        self.device = settings.device
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda" and not torch.cuda.is_available():
            self._fallback("CUDA is unavailable")
        self.precision = settings.precision
        if self.precision == "auto":
            self.precision = "fp16" if self.device == "cuda" else "fp32"
        if self.fallback_reason:
            self.precision = "fp32"
        if self.device == "cpu" and self.precision == "fp16":
            raise ValueError("Select fp32 or bf16 for CPU inference")
        if self.device == "cuda" and self.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("This CUDA device does not support bf16")

        model_args = {"trust_remote_code": False, "local_files_only": settings.offline}
        self.processor = AutoProcessor.from_pretrained(settings.id, **model_args)
        model_class = AutoModel
        try:
            self.model = self._load(model_class, model_args)
        except torch.cuda.OutOfMemoryError:
            self._fallback("CUDA ran out of memory during model loading")
        if self.device == "cpu" and not hasattr(self, "model"):
            torch.cuda.empty_cache()
            self.model = self._load(model_class, model_args)

    def _fallback(self, reason: str) -> None:
        if not self.settings.cpu_fallback:
            raise RuntimeError(reason)
        self.fallback_reason = reason
        self.device = "cpu"
        self.precision = "fp32"

    def _dtype(self):
        return {"fp32": self.torch.float32, "fp16": self.torch.float16,
                "bf16": self.torch.bfloat16}[self.precision]

    def _load(self, model_class, model_args):
        if self.device == "cuda":
            if self.settings.gpu_memory_fraction is not None:
                self.torch.cuda.empty_cache()
            self.torch.cuda.set_per_process_memory_fraction(self.settings.gpu_memory_fraction or 1.)
        else:
            self.torch.set_num_threads(self.settings.cpu_threads)
        model = model_class.from_pretrained(self.settings.id, dtype=self._dtype(),
                                            use_safetensors=True, **model_args)
        return model.to(device=self.device).eval()

    def _forward(self, method, inputs, image=False):
        def compute():
            device_inputs = {key: (value.to(device=self.device, dtype=self._dtype())
                                   if image and value.is_floating_point()
                                   else value.to(device=self.device))
                             for key, value in inputs.items()}
            guard = self.torch.inference_mode if self.settings.inference_mode else self.torch.no_grad
            with guard():
                return method(**device_inputs)
        try:
            return compute()
        except self.torch.cuda.OutOfMemoryError:
            if self.device != "cuda":
                raise
            self._fallback("CUDA ran out of memory during inference")
        self.model.to(device="cpu", dtype=self.torch.float32)
        self.torch.cuda.empty_cache()
        self.torch.set_num_threads(self.settings.cpu_threads)
        return compute()

    def _normalized(self, output) -> np.ndarray:
        values = self.torch.nn.functional.normalize(output.float(), dim=-1).detach().cpu().numpy()
        if not np.isfinite(values).all():
            raise RuntimeError(f"Non-finite TIPSv2 embeddings in {self.precision} on {self.device}")
        return values

    def encode_image(self, rgb: np.ndarray, *, spatial: bool = False) -> ImageFeatures:
        side = self.settings.image_size
        inputs = self.processor(images=Image.fromarray(rgb), return_tensors="pt",
                                images_kwargs={"size": {"height": side, "width": side}})
        result = self._forward(self.model.get_image_features, inputs, image=True)
        embedding = self._normalized(result.pooler_output)[0]
        if not spatial:
            return ImageFeatures(embedding)
        vision = self.model.config.vision_config
        tokens = result.last_hidden_state[0, 1 + vision.num_register_tokens:]
        grid = side // 14
        return ImageFeatures(embedding, tokens.reshape(grid, grid, -1).float().detach().cpu().numpy())

    def encode_text(self, prompts: list[str]) -> np.ndarray:
        inputs = self.processor(text=prompts, return_tensors="pt", padding=True,
                                truncation=True, max_length=64)
        result = self._forward(self.model.get_text_features, inputs)
        return self._normalized(result.pooler_output)


class Classifier:
    def __init__(self, encoder: VisionEncoder, labels: list[Label], *, cache: bool = True):
        self.encoder = encoder
        self.labels = labels
        self.use_cache = cache
        self._texts: np.ndarray | None = None
        self._precision = None
        self.prompts = list(dict.fromkeys(prompt for label in labels for prompt in label.prompts))
        prompt_index = {prompt: index for index, prompt in enumerate(self.prompts)}
        self.indices = [[prompt_index[prompt] for prompt in label.prompts] for label in labels]

    def prepare(self) -> None:
        if self.prompts:
            self._texts = np.concatenate([
                self.encoder.encode_text(self.prompts[start:start + 32])
                for start in range(0, len(self.prompts), 32)
            ])
            self._precision = self.encoder.precision

    def score(self, embedding: np.ndarray) -> dict[str, float]:
        if not self.prompts:
            return {}
        if not self.use_cache or self._texts is None or self._precision != self.encoder.precision:
            self.prepare()
        similarities = np.clip(self._texts @ embedding, -1, 1)
        return {label.label: float(similarities[indices].max())
                for label, indices in zip(self.labels, self.indices, strict=True)}
