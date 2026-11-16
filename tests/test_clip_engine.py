
from __future__ import annotations

import numpy as np
import pytest
from conftest import ROOT

ENGINE = ROOT / "models" / "tensorrt" / "clip_vit_b16_fp16.engine"


@pytest.mark.skipif(not ENGINE.exists(), reason="CLIP TensorRT engine not built")
def test_clip_engine_returns_normalized_embeddings():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the TensorRT engine")

    from slr.server.clip_engine import ClipEngine

    engine = ClipEngine(ENGINE, batch_size=2, device="cuda:0")
    crops = [np.full((120, 120, 3), 128, np.uint8),
             np.full((200, 200, 3), 200, np.uint8)]
    out = engine.encode(crops)
    assert out.shape == (2, 512)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-4)

    # Four crops with a batch size of two must produce four rows, in order.
    out = engine.encode(crops * 2)
    assert out.shape == (4, 512)
    assert np.allclose(out[0], out[2], atol=1e-4)


@pytest.mark.skipif(not ENGINE.exists(), reason="CLIP TensorRT engine not built")
def test_clip_engine_handles_an_empty_list():
    pytest.importorskip("torch")
    from slr.server.clip_engine import ClipEngine

    engine = ClipEngine(ENGINE, batch_size=2, device="cuda:0")
    out = engine.encode([])
    assert out.shape == (0, 1)
