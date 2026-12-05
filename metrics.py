"""ΔCER w wariancie retrofit — pary val (zdegradowana) vs val (restaurowana).

Bramka D3 (raport ΔCER per (t_degr, t0) + heatmapa) jest zaimplementowana
w evaluate.py (konsumuje pipeline/ocr_bridge.py + pipeline/restore.py).
Ten moduł jest zarezerwowany dla wariantu retrofit z README (sekcja
Integracja z crnn-ocr): restore na data/raw/val -> zapis do
data/restored/val/ -> ta sama ewaluacja CRNN na obu katalogach.
"""
