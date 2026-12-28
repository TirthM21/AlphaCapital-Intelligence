import json
from pathlib import Path

import pytest

import run_extended_scan as scanner


def test_generate_report_creates_pdf_text_and_full_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(scanner, "assign_cross_sectional_ranks", lambda rows: rows)
    sample = [
        {
            "ticker": "RELIANCE.NS", "price": 1450.25, "date": "2026-12-26",
            "signals": ["Bullish MACD Cross", "Golden Cross", "Volume Breakout (>2x)"],
            "combined_bias": "bullish", "bias_status": "aligned",
            "bullish_score": 4, "bearish_score": 0,
            "rsi": 61.2, "forecast_strength": 82,
        },
        {
            "ticker": "TCS.NS", "price": 3100.0, "date": "2026-12-26",
            "signals": [], "combined_bias": "neutral",
        },
        {
            "ticker": "INFY.NS", "signals": [], "error": "Provider timeout",
        },
    ]

    pdf_path = Path(scanner.generate_report(sample, "TEST UNIVERSE"))
    assert pdf_path.exists()
    assert pdf_path.read_bytes().startswith(b"%PDF")
    assert pdf_path.stat().st_size > 1000

    report_dir = tmp_path / "data" / "reports"
    text_files = list(report_dir.glob("*.txt"))
    json_files = list(report_dir.glob("*.json"))
    assert len(text_files) == 1
    assert len(json_files) == 1
    text_report = text_files[0].read_text(encoding="utf-8")
    assert "FULL UNIVERSE DATA" in text_report
    assert "RELIANCE.NS" in text_report
    assert "INFY.NS" not in text_report
    raw = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert len(raw) == 3


def test_report_handles_empty_universe(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(scanner, "assign_cross_sectional_ranks", lambda rows: rows)
    pdf_path = Path(scanner.generate_report([], "EMPTY UNIVERSE"))
    assert pdf_path.exists()
    assert pdf_path.read_bytes().startswith(b"%PDF")
