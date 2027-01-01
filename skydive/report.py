"""
Empirical Benchmark & Proof Report Generator (`python -m skydive.report`).
Reads benchmarks/telemetry.jsonl and computes real Tier %, p50/p95 latencies,
and token/cost savings vs. a brute-force pure-VLM baseline.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_TELEMETRY = Path(__file__).resolve().parent.parent / "benchmarks" / "telemetry.jsonl"
PURE_VLM_BASELINE_TOKENS_PER_STEP = 1600  # Conservative estimate for 1280x720 screenshot + prompt


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(float(s[int(k)]), 1)
    return round(float(s[f] * (c - k) + s[c] * (k - f)), 1)


def load_telemetry(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    target = path or DEFAULT_TELEMETRY
    if not target.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def summarize_telemetry(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    if total == 0:
        return {"total_steps": 0, "tiers": {}, "overall": {}, "token_savings_pct": 0.0}

    by_tier: Dict[str, List[Dict[str, Any]]] = {}
    all_lat: List[float] = []
    actual_tokens = 0

    for r in rows:
        t = str(r.get("tier", "unknown"))
        by_tier.setdefault(t, []).append(r)
        all_lat.append(float(r.get("total_ms", 0.0)))
        actual_tokens += int(r.get("prompt_tokens", 0)) + int(r.get("completion_tokens", 0))

    tier_stats: Dict[str, Dict[str, Any]] = {}
    for t, items in sorted(by_tier.items()):
        lats = [float(x.get("total_ms", 0.0)) for x in items]
        uias = [float(x.get("uia_ms", 0.0)) for x in items if float(x.get("uia_ms", 0.0)) > 0]
        llms = [float(x.get("llm_ms", 0.0)) for x in items if float(x.get("llm_ms", 0.0)) > 0]
        tier_stats[t] = {
            "count": len(items),
            "share_pct": round(100.0 * len(items) / total, 1),
            "mean_ms": round(sum(lats) / len(lats), 1),
            "p50_ms": percentile(lats, 50),
            "p95_ms": percentile(lats, 95),
            "mean_uia_ms": round(sum(uias) / len(uias), 1) if uias else 0.0,
            "mean_llm_ms": round(sum(llms) / len(llms), 1) if llms else 0.0,
        }

    baseline_tokens = total * PURE_VLM_BASELINE_TOKENS_PER_STEP
    savings_pct = round(max(0.0, 100.0 * (1.0 - (actual_tokens / float(baseline_tokens)))), 1) if baseline_tokens else 0.0

    return {
        "total_steps": total,
        "tiers": tier_stats,
        "overall": {
            "mean_ms": round(sum(all_lat) / total, 1),
            "p50_ms": percentile(all_lat, 50),
            "p95_ms": percentile(all_lat, 95),
            "actual_tokens": actual_tokens,
            "baseline_vlm_tokens": baseline_tokens,
        },
        "token_savings_pct": savings_pct,
    }


def format_markdown_report(summary: Dict[str, Any]) -> str:
    if summary["total_steps"] == 0:
        return "No telemetry recorded yet. Run `python app.py` and execute a few commands first!"

    lines = [
        f"### Empirical Cascade Benchmark ({summary['total_steps']} Recorded Steps)",
        "",
        "| Tier | Steps | Share | Mean Latency | p50 | p95 | Mean UIA | Mean LLM |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tier, s in summary["tiers"].items():
        lines.append(
            f"| `{tier}` | {s['count']} | {s['share_pct']}% | {s['mean_ms']} ms | "
            f"{s['p50_ms']} ms | {s['p95_ms']} ms | {s['mean_uia_ms']} ms | {s['mean_llm_ms']} ms |"
        )
    ov = summary["overall"]
    lines.extend([
        "",
        f"- **Overall Latency:** Mean `{ov['mean_ms']} ms` | p50 `{ov['p50_ms']} ms` | p95 `{ov['p95_ms']} ms`",
        f"- **Token Efficiency vs. Pure-VLM Baseline:** `{ov['actual_tokens']:,}` tokens used vs. "
        f"`~{ov['baseline_vlm_tokens']:,}` pure-VLM baseline (**{summary['token_savings_pct']}% token reduction**)",
    ])
    return "\n".join(lines)


def main() -> None:
    rows = load_telemetry()
    summary = summarize_telemetry(rows)
    print(format_markdown_report(summary))


if __name__ == "__main__":
    main()
