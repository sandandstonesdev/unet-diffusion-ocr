"""Testy D3 — evaluate.py + pipeline/ocr_bridge.py (docs/contracts.md, sekcja 8).

Część działa bez crnn-ocr (referencje NFC, filtr alfabetu, strona
restorera); część CRNN ma skipif (brak ../crnn-ocr/checkpoints/best.pt) —
żaden test nie zalega czerwony "na zapas".
"""
import unicodedata
from pathlib import Path

import pytest
import torch

from evaluate import passes_alphabet, read_reference
from pipeline.restore import Restorer

REPO_ROOT = Path(__file__).resolve().parent.parent
CRNN_CKPT = REPO_ROOT.parent / "crnn-ocr" / "checkpoints" / "best.pt"
requires_crnn = pytest.mark.skipif(
    not CRNN_CKPT.is_file(), reason="brak ../crnn-ocr/checkpoints/best.pt")


def test_read_reference_nfc_and_strip(tmp_path):
    # .txt z rozłożonymi znakami (NFD) i białymi znakami -> referencja
    # zawsze w NFC + strip (jak read_transcripts w crnn-ocr/data/charset.py)
    text = unicodedata.normalize("NFD", "Zażółć gęślą jaźń")
    (tmp_path / "line.txt").write_text(f"  {text} \n", encoding="utf-8")
    ref = read_reference(tmp_path / "line.png")     # brak .png nie przeszkadza
    assert ref == "Zażółć gęślą jaźń"
    assert ref == unicodedata.normalize("NFC", ref)


def test_read_reference_missing(tmp_path):
    assert read_reference(tmp_path / "brak.png") == ""


def test_passes_alphabet():
    itos = ["<blank>", "a", "b", "ć"]
    assert passes_alphabet("abć", itos)
    assert not passes_alphabet("aź", itos)          # ź poza alfabetem CRNN
    assert not passes_alphabet("", itos)            # pusta referencja pomijana


def test_restorer_side_ready(mini_ckpt_path):
    # strona dyfuzora: degrade -> restore przechodzi przelotowo (D2 wpięte)
    from configs.schedule import cosine_schedule
    from data.degrade import degrade_g

    r = Restorer(mini_ckpt_path, ddim_steps=10, seed=42, device="cpu")
    x = torch.rand(1, 32, 100)
    deg = degrade_g(x, 0.5, cosine_schedule(300), seed=1)
    out = r.restore(deg, 0.5, seed=42, line_id="test-line")
    assert out.shape == deg.shape                    # ta sama W
    assert 0.0 <= float(out.min()) <= float(out.max()) <= 1.0


@requires_crnn
def test_ocr_reader_read():
    # mostek: CRNN z ../crnn-ocr czyta naszą linię (1, 32, W) [0,1]
    from pipeline.ocr_bridge import OCRReader
    from tests.test_smoke import _synth_line

    reader = OCRReader()                             # default: ../crnn-ocr + best.pt
    x = _synth_line("Zażółć gęślą jaźń", 256)[0]     # (1, 32, W)
    text = reader.read(x)
    assert isinstance(text, str)
    assert len(reader.itos) > 1                      # metadane ckpt w atrybutach
    with pytest.raises(ValueError):
        reader.read(torch.rand(1, 1, 32, 64))        # 4 osie -> ValueError


@requires_crnn
def test_cer_from_crnn():
    # jedno źródło definicji CER: crnn-ocr/metrics.py (rapidfuzz)
    from pipeline.ocr_bridge import cer

    assert cer("kot", "kat") == pytest.approx(1 / 3)
    assert cer("kot", "kot") == 0.0


if __name__ == "__main__":
    import pytest as _pytest

    raise SystemExit(_pytest.main([__file__, "-v"]))
