import numpy as np
import pytest
import torch

pytestmark = pytest.mark.slow


def test_mae_conversion_and_cont_step0(tmp_path):
    from transformers import ViTMAEModel
    from ood_ssl.models.backbones import build_backbone, hf_mae_to_timm_state
    bb = build_backbone("mae_in1k").eval()
    hf = ViTMAEModel.from_pretrained("facebook/vit-mae-base", mask_ratio=0.0).eval()
    x = torch.randn(2, 3, 224, 224)
    noise = torch.arange(196, dtype=torch.float32).repeat(2, 1)  # ascending -> identity order, nothing dropped
    with torch.no_grad():
        h = hf(pixel_values=x, noise=noise).last_hidden_state[:, 1:].mean(1)
        f = bb(x)
    assert f.shape == (2, 768)
    assert torch.allclose(f, h, atol=1e-4), (f - h).abs().max()
    # step-0 checkpoint through the same converter -> mae_cont identical to mae_in1k
    ck = tmp_path / "c.pt"
    torch.save(hf_mae_to_timm_state(hf.state_dict()), ck)
    bc = build_backbone("mae_cont", "x", ckpt_path=ck).eval()
    with torch.no_grad():
        assert torch.equal(bc(x), f)
