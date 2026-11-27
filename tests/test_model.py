"""Testy modelu dyfuzyjnego (D1): embedding t, U-Net, sampler DDIM.

Kontrakty (docs/contracts.md, sekcja 5a): t do embeddingu jako UŁAMEK,
rdzeń 128 = 4·base 32, W przelotowa (dowolna, niepodzielna), modulacja t
zmienia wyjście, DDIM eta=0 deterministyczny. Model celowo mały — test
pilnuje też górnej granicy parametrów (mniej niż 5M: laptop-fit).
"""

import pytest
import torch
import torch.nn as nn

from model.ddim import ddim_sample
from model.time_embed import SinEmb, sinusoidal_embedding
from model.unet import UNet


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def test_sinusoidal_embedding_shapes_and_dim():
    t = torch.rand(4)
    out = sinusoidal_embedding(t)                       # domyślnie dim=128
    assert out.shape == (4, 128)
    assert 128 == 4 * 32                                 # rdzeń = 4·base 32
    out64 = sinusoidal_embedding(t, dim=64)
    assert out64.shape == (4, 64)


def test_sinusoidal_embedding_determinism_and_bounds():
    t = torch.tensor([0.0, 0.3, 1.0])
    out = sinusoidal_embedding(t)
    assert torch.equal(out, sinusoidal_embedding(t))     # czysta funkcja
    assert float(out.min()) >= -1.0 and float(out.max()) <= 1.0
    assert not torch.allclose(out[0], out[2])             # t=0 != t=1
    with pytest.raises(ValueError):
        sinusoidal_embedding(torch.rand(2, 1))            # t musi być (B,)


def test_sinusoidal_embedding_nearby_t_similar():
    """Notatka D1: bliskie t -> podobne wektory (generalizacja między krokami)."""
    base = sinusoidal_embedding(torch.tensor([0.30]))[0]
    near = sinusoidal_embedding(torch.tensor([0.32]))[0]
    far = sinusoidal_embedding(torch.tensor([1.00]))[0]
    assert _cos(base, near) > _cos(base, far)


def test_sin_emb_mlp():
    emb = SinEmb()
    t = torch.tensor([0.0, 0.5, 1.0])
    out = emb(t)
    assert out.shape == (3, 128)
    assert not torch.allclose(out[0], out[1])


def test_unet_forward_dummy_passthrough_w():
    """Bramka D1: forward na Dummy (1,1,32,W) — dowolna W, emb opcjonalne."""
    model = UNet()
    model.eval()
    with torch.no_grad():
        x = torch.rand(1, 1, 32, 137)                    # W niepodzielna przez 8
        assert model(x).shape == x.shape                 # bez emb (tor S)
        emb = torch.randn(1, 128)
        assert model(x, emb).shape == x.shape            # z emb (tor D)


def test_unet_batch_and_modulation():
    torch.manual_seed(0)
    model = UNet()
    model.eval()
    x = torch.rand(2, 1, 32, 200)
    emb = torch.randn(2, 128)
    with torch.no_grad():
        out = model(x, emb)
        assert out.shape == x.shape
        assert not torch.allclose(out, model(x))         # modulacja t działa


def test_unet_detector_variant_and_size():
    model = UNet(emb_dim=0)                              # detektor (S1): bez t
    x = torch.rand(1, 1, 64, 128)                       # strona może mieć inne H
    with torch.no_grad():
        assert model(x).shape == x.shape
    n = sum(p.numel() for p in model.parameters())
    assert n < 5_000_000, f"model puchnie: {n / 1e6:.2f}M parametrów"


class _ZeroEps(nn.Module):
    """Deterministyczny 'model': ε̂ = 0 — do testów samplera bez uczenia."""

    def forward(self, x, emb):
        return torch.zeros_like(x)


def test_ddim_shapes_and_determinism():
    acp = torch.tensor([0.9998, 0.95, 0.6, 0.2, 0.01])   # mini-harmonogram
    model, emb_fn = _ZeroEps(), (lambda t: torch.zeros(1, 128))
    x = torch.randn(2, 1, 32, 100)
    a = ddim_sample(model, emb_fn, x, t_start_idx=4, acp=acp, num_steps=4)
    b = ddim_sample(model, emb_fn, x, t_start_idx=4, acp=acp, num_steps=4)
    assert a.shape == x.shape                           # W przelotowa
    assert torch.equal(a, b)                            # eta=0: determinizm
    c = ddim_sample(model, emb_fn, x, t_start_idx=4, acp=acp, num_steps=99)
    assert c.shape == x.shape                           # steps > poziomów: clamp
    with pytest.raises(ValueError):
        ddim_sample(model, emb_fn, x, t_start_idx=99, acp=acp, num_steps=4)
