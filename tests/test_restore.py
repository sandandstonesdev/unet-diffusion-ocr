"""Testy D2 — pipeline/restore.py: brama skip, przelotowość, determinizm,
walidacja wejścia/checkpointu (docs/contracts.md, sekcje 6 i 8).

Bez checkpoints/ i bez GPU: fixture mini_ckpt_path (conftest.py) wytrenia
mini-model w tmp. Jakość restore NIE jest tu miarą — bramką jakości jest
make_d2_sheet.py (ocena wzrokiem) i ΔCER w D3.
"""
import pytest
import torch

from pipeline.restore import Restorer, derive_seed, get_restorer, restore

T0_GRID = [0.2, 0.3, 0.5, 0.7]


@pytest.fixture(scope="session")
def restorer(mini_ckpt_path):
    return Restorer(mini_ckpt_path, ddim_steps=20, seed=42, device="cpu")


@pytest.fixture
def degraded():
    torch.manual_seed(3)
    return torch.rand(1, 32, 100)     # W=100: niezielona z 8 (ćwiczy padding UNet)


def test_skip_gate(restorer, degraded):
    # t0 w {None, 0.0, -0.5} -> przelot bajtowo identyczny, dyfuzor nie ruszony
    for t0 in (None, 0.0, -0.5):
        out = restorer.restore(degraded, t0)
        assert torch.equal(out, degraded)
        assert out is not degraded                       # kopia, nie alias


def test_restore_passthrough(restorer, degraded):
    out = restorer.restore(degraded, 0.3)
    assert out.shape == degraded.shape                  # ta sama W
    assert out.dtype == torch.float32
    assert 0.0 <= float(out.min()) <= float(out.max()) <= 1.0


def test_t0_grid_passthrough(restorer, degraded):
    for t0 in T0_GRID:
        out = restorer.restore(degraded, t0)
        assert out.shape == degraded.shape
        assert 0.0 <= float(out.min()) <= float(out.max()) <= 1.0


def test_determinism_same_seed_and_line(restorer, degraded):
    a = restorer.restore(degraded, 0.5, seed=7, line_id="line0001")
    b = restorer.restore(degraded, 0.5, seed=7, line_id="line0001")
    assert torch.equal(a, b)                           # bajtowo identycznie


def test_determinism_call_order(restorer, degraded):
    # odwrócona kolejność wołań -> te same wyniki (epsilon per line_id,
    # nie per stan globalnego generatora)
    torch.manual_seed(9)
    other = torch.rand(1, 32, 100)
    first = [restorer.restore(x, 0.4, seed=7, line_id=lid)
             for x, lid in [(degraded, "a"), (other, "b")]]
    second = [restorer.restore(x, 0.4, seed=7, line_id=lid)
              for x, lid in [(other, "b"), (degraded, "a")]]
    assert torch.equal(first[0], second[1])
    assert torch.equal(first[1], second[0])


def test_determinism_line_id(restorer, degraded):
    a = restorer.restore(degraded, 0.4, seed=7, line_id="line0001")
    b = restorer.restore(degraded, 0.4, seed=7, line_id="line0002")
    assert not torch.equal(a, b)                       # różne epsilony


def test_t0_validation(restorer, degraded):
    with pytest.raises(ValueError):
        restorer.restore(degraded, 1.2)                # t0 poza (0, 1]


def test_input_validation(restorer):
    with pytest.raises(ValueError):                    # 4 osie — nie cichy squeeze
        restorer.restore(torch.rand(1, 1, 32, 64), 0.3)
    with pytest.raises(ValueError):                    # batch nie tutaj
        restorer.restore(torch.rand(2, 32, 64), 0.3)
    with pytest.raises(ValueError):                    # H != 32
        restorer.restore(torch.rand(1, 16, 64), 0.3)


def test_ckpt_validation(tmp_path):
    bad = tmp_path / "bad.pt"
    torch.save({"model": {}}, bad)
    with pytest.raises(ValueError, match="ema"):
        Restorer(bad)


def test_module_restore_and_cache(mini_ckpt_path, degraded):
    # funkcja modułowa (sygnatura z README) + cache instancji Restorer
    a = restore(degraded, 0.3, ckpt=mini_ckpt_path, ddim_steps=10, seed=1,
                line_id="x", device="cpu")
    b = restore(degraded, 0.3, ckpt=mini_ckpt_path, ddim_steps=10, seed=1,
                line_id="x", device="cpu")
    assert torch.equal(a, b)
    assert a.shape == degraded.shape
    ra = get_restorer(ckpt=mini_ckpt_path, ddim_steps=10, seed=1, device="cpu")
    rb = get_restorer(ckpt=mini_ckpt_path, ddim_steps=10, seed=1, device="cpu")
    assert ra is rb


def test_derive_seed():
    assert derive_seed(42, "a") == derive_seed(42, "a")
    assert derive_seed(42, "a") != derive_seed(42, "b")
    assert derive_seed(42, None) == 42                  # bez line_id: baza wprost
    assert 0 <= derive_seed(42, "c") < 2**31


if __name__ == "__main__":
    import pytest as _pytest

    raise SystemExit(_pytest.main([__file__, "-v"]))
