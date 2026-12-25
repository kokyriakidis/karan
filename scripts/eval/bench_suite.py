#!/usr/bin/env python3
"""Repeatable M5 Pro benchmark runner (median of N runs + peak RSS) for karan wave gates."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def _run_once(binary: Path) -> tuple[dict[str, float], int]:
    is_mac = sys.platform == "darwin"
    cmd = ["/usr/bin/time", "-l", str(binary)] if is_mac else [str(binary)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    metrics: dict[str, float] = {}
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split("\t")]
        if len(parts) >= 2:
            try:
                metrics[parts[0]] = float(parts[1])
            except ValueError:
                pass
    rss_bytes = 0
    if is_mac:
        m = re.search(r"^\s*(\d+)\s+maximum resident set size", proc.stderr, re.MULTILINE)
        if m:
            rss_bytes = int(m.group(1))
    return metrics, rss_bytes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--compare", type=Path, default=None)
    args = parser.parse_args()

    binary = ROOT / "build" / "wave_bench"
    subprocess.run(
        ["mojo", "build", "-I", str(ROOT), str(ROOT / "benchmarks" / "wave_bench.mojo"), "-o", str(binary)],
        check=True,
    )
    all_runs: dict[str, list[float]] = {}
    rss_runs: list[int] = []
    for _ in range(args.rounds):
        metrics, rss = _run_once(binary)
        rss_runs.append(rss)
        for k, v in metrics.items():
            all_runs.setdefault(k, []).append(v)

    medians = {k: round(statistics.median(vs), 3) for k, vs in all_runs.items()}
    peak_rss_mb = round(statistics.median(rss_runs) / (1024 * 1024), 2) if rss_runs else 0.0
    result = {"rounds": args.rounds, "peak_rss_mb": peak_rss_mb, "metrics_ms": medians}

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")

    base = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare and args.compare.exists() else None
    hdr = f"benchmark                      ms        "
    if base:
        hdr += f"    base_ms    ratio"
    print(hdr)
    for k, v in medians.items():
        if base and k in base.get("metrics_ms", {}):
            bv = base["metrics_ms"][k]
            ratio = (bv / v) if v > 0 else 0.0
            print(f"{k:30s} {v:10.3f} {bv:10.3f} {ratio:7.2f}x")
        else:
            print(f"{k:30s} {v:10.3f}")
    rss_line = f"peak_rss_mb: {peak_rss_mb:.2f}"
    if base:
        rss_line += f" (baseline: {base.get('peak_rss_mb', 0.0):.2f})"
    print(rss_line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
