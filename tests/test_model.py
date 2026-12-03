import os

import numpy as np
import pytest

from visual_situation.config import ModelSettings
from visual_situation.vision import TipsEncoder, cosine


@pytest.mark.skipif(os.environ.get("VISION_TEST_MODEL") != "1", reason="requires cached official model")
def test_official_tipsv2_embeddings_and_zero_shot():
    model = TipsEncoder(ModelSettings(offline=True))
    dark = np.zeros((256, 384, 3), dtype=np.uint8)
    image = model.encode_image(dark, spatial=True)
    texts = model.encode_text(["a black screen", "a bright street"])
    assert image.embedding.shape == (768,)
    assert image.patches.shape == (16, 16, 768)
    assert texts.shape == (2, 768)
    assert np.isfinite(image.patches).all()
    assert np.allclose(np.linalg.norm(texts, axis=1), 1)
    assert cosine(image.embedding, image.embedding) == pytest.approx(1)
    assert cosine(image.embedding, texts[0]) > cosine(image.embedding, texts[1])


@pytest.mark.skipif(os.environ.get("VISION_TEST_MODEL") != "1", reason="requires cached official model")
def test_cuda_cap_can_fall_back_to_cpu():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA GPU")
    settings = ModelSettings(offline=True, device="cuda", gpu_memory_fraction=.0001)
    try:
        model = TipsEncoder(settings)
        assert model.device == "cpu"
        assert model.precision == "fp32"
        assert "ran out of memory" in model.fallback_reason
        assert model.encode_text(["a black screen"]).shape == (1, 768)
    finally:
        torch.cuda.set_per_process_memory_fraction(1.)
