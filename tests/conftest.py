"""Widoczność pakietów repo (configs, data, model, pipeline) dla pytesta —
niezależnie od cwd. Styl jak w crnn-ocr/tests/conftest.py.

Dodatkowo session-fixture mini_ckpt_path: mały checkpoint dyfuzora
wytrenowany w tmp (300 kroków overfitu 1 linii syntetycznej PIL, stały
seed) — testy D2/D3 nie dotykają checkpoints/ ani GPU.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import torch
import torch.nn.functional as F

from configs.schedule import cosine_schedule, q_sample
from model.time_embed import SinEmb
from model.unet import UNet
from tests.test_smoke import _synth_line


@pytest.fixture(scope="session")
def mini_ckpt_path(tmp_path_factory) -> Path:
    """Mini-checkpoint dyfuzora w tmp: UNet + SinEmb po overfit-cie
    na 1 linii syntetycznej (300 kroków, stały seed).

    "ema" = końcowe wagi (wystarczy: testy D2/D3 sprawdzają kontrakty —
    przelotowość, determinizm, walidację — nie ostrość restore).
    """
    out = tmp_path_factory.mktemp("mini-ckpt") / "mini.pt"
    torch.manual_seed(0)
    model, sin_emb = UNet(), SinEmb()
    opt = torch.optim.AdamW([*model.parameters(), *sin_emb.parameters()], lr=3e-4)
    acp = torch.as_tensor(cosine_schedule(300)["alphas_cumprod"],
                          dtype=torch.float32)
    x0 = 2 * _synth_line("Zażółć gęślą jaźń", 128) - 1     # (1,1,32,128)
    for _ in range(300):
        t_idx = torch.randint(0, acp.shape[0], (1,))
        eps = torch.randn(x0.shape)
        xt = q_sample(x0, t_idx, eps, acp)
        pred = model(xt, sin_emb(t_idx.float() / (acp.shape[0] - 1)))
        loss = F.mse_loss(pred, eps)
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save({"model": model.state_dict(),
                "ema": {k: v.detach().clone()
                        for k, v in model.state_dict().items()},
                "sin_emb": sin_emb.state_dict(), "step": 300,
                "val_loss": float(loss.detach()),
                "config": {"T": 300, "s": 0.008, "beta_max": 0.999}}, out)
    return out
