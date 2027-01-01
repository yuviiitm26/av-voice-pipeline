import json
from pathlib import Path

from skydive.report import format_markdown_report, load_telemetry, percentile, summarize_telemetry


def test_percentile_calculation():
    assert percentile([], 50) == 0.0
    assert percentile([10, 20, 30, 40, 50], 50) == 30.0
    assert percentile([10, 20, 30, 40, 50], 95) == 48.0


def test_report_summarizes_tiers_and_token_savings(tmp_path: Path):
    log_file = tmp_path / "telemetry.jsonl"
    sample_rows = [
        {"tier": "tier0_local", "total_ms": 1.2, "uia_ms": 0.0, "llm_ms": 0.0, "prompt_tokens": 0, "completion_tokens": 0},
        {"tier": "tier0_local", "total_ms": 0.8, "uia_ms": 0.0, "llm_ms": 0.0, "prompt_tokens": 0, "completion_tokens": 0},
        {"tier": "tier1_uia_llm", "total_ms": 260.0, "uia_ms": 22.0, "llm_ms": 235.0, "prompt_tokens": 280, "completion_tokens": 40},
        {"tier": "tier2_vision", "total_ms": 840.0, "uia_ms": 20.0, "llm_ms": 800.0, "prompt_tokens": 1100, "completion_tokens": 50},
    ]
    log_file.write_text("\n".join(json.dumps(r) for r in sample_rows) + "\n", encoding="utf-8")

    rows = load_telemetry(log_file)
    summary = summarize_telemetry(rows)
    assert summary["total_steps"] == 4
    assert summary["tiers"]["tier0_local"]["share_pct"] == 50.0
    assert summary["tiers"]["tier1_uia_llm"]["share_pct"] == 25.0
    assert summary["token_savings_pct"] > 70.0

    md = format_markdown_report(summary)
    assert "tier0_local" in md
    assert "token reduction" in md
