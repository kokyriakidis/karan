#!/usr/bin/env python3
"""Determinism verification gate for Mojo tests and CLI output.

Runs:
1. `bash tests/run.sh test_determinism` (strict zero warnings).
2. The `karan` CLI with `--threads 1` vs `--threads 18` (configurable) on a
   deterministic multi-pair TSV with varied lengths and divergences across
   `tsv`, `sam`, and `paf` output formats (forward-only and `--both-strands`).

Stdlib-only; must pass `python3 -I scripts/eval/check_determinism.py`.
"""

from __future__ import annotations

import argparse
import difflib
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DNA = "ACGT"
COMP = str.maketrans("ACGT", "TGCA")
LENGTHS = (0, 1, 13, 48, 120, 250, 480, 900, 1500)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def find_mojo(root: Path) -> str | None:
    found = shutil.which("mojo")
    if found:
        return found
    pixi_mojo = root / ".pixi" / "envs" / "default" / "bin" / "mojo"
    if pixi_mojo.is_file() and os.access(pixi_mojo, os.X_OK):
        return str(pixi_mojo)
    return None


def make_dna(rng: random.Random, length: int) -> str:
    if length == 0:
        return ""
    return "".join(rng.choices(DNA, k=length))


def make_repeat_dna(rng: random.Random, length: int, period: int) -> str:
    if length == 0:
        return ""
    motif = make_dna(rng, period)
    out = []
    for i in range(length):
        if i > 0 and i % 17 == 0:
            out.append(rng.choice(DNA))
        else:
            out.append(motif[i % period])
    return "".join(out)


def mutate_dna(rng: random.Random, seq: str, sub_prob: float, indel_prob: float) -> str:
    out: list[str] = []
    i = 0
    n = len(seq)
    while i < n:
        roll = rng.random()
        if roll < indel_prob * 0.5:
            i += rng.randint(1, 3)
            continue
        if roll < indel_prob:
            out.extend(rng.choices(DNA, k=rng.randint(1, 3)))
        ch = seq[i]
        if rng.random() < sub_prob:
            alts = [b for b in DNA if b != ch]
            ch = rng.choice(alts)
        out.append(ch)
        i += 1
    return "".join(out)


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def write_pairs_tsv(path: Path) -> int:
    rng = random.Random(20261225)
    rows: list[tuple[str, str, str]] = []
    for length in LENGTHS:
        # Exact/low divergence
        r_low = make_dna(rng, length)
        q_low = mutate_dna(rng, r_low, 0.03, 0.02)
        rows.append((f"len{length}_low", r_low, q_low))

        # Moderate divergence
        r_mid = make_dna(rng, length)
        q_mid = mutate_dna(rng, r_mid, 0.12, 0.06)
        rows.append((f"len{length}_mid", r_mid, q_mid))

        # Repeat-rich, high divergence
        r_hi = make_repeat_dna(rng, length, 5 if length > 5 else 2)
        q_hi = mutate_dna(rng, r_hi, 0.25, 0.10)
        rows.append((f"len{length}_hi", r_hi, q_hi))

        # Reverse-complemented query for --both-strands coverage
        if length >= 13:
            r_rc = make_dna(rng, length)
            q_rc = revcomp(mutate_dna(rng, r_rc, 0.06, 0.03))
            rows.append((f"len{length}_rc", r_rc, q_rc))

    # Unequal-length pairs (infix / overlap / extension stress)
    long_ref = make_dna(rng, 480)
    rows.append(("infix_480_120", long_ref, mutate_dna(rng, long_ref[120:240], 0.05, 0.04)))
    rows.append(("infix_480_120_rc", long_ref, revcomp(mutate_dna(rng, long_ref[150:270], 0.05, 0.04))))
    rows.append(("unequal_250_480", long_ref[:250], mutate_dna(rng, long_ref, 0.04, 0.02)))

    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for name, ref, qry in rows:
            fh.write(f"{name}\t{ref}\t{qry}\n")
    return len(rows)


def resolve_cli(root: Path, explicit: str | None, tmpdir: Path) -> Path:
    if explicit is not None:
        cli = Path(explicit)
        if not (cli.is_file() and os.access(cli, os.X_OK)):
            raise SystemExit(f"error: CLI binary not executable: {cli}")
        return cli

    default_cli = root / "build" / "cli" / "karan"
    if default_cli.is_file() and os.access(default_cli, os.X_OK):
        return default_cli

    mojo = find_mojo(root)
    if mojo is None:
        raise SystemExit("error: neither build/cli/karan nor mojo executable was found")

    temp_cli = tmpdir / "karan_det_cli"
    cmd = [mojo, "build", "-I", str(root), str(root / "cli" / "karan_cli.mojo"), "-o", str(temp_cli)]
    print("[cli] build/cli/karan not found; building temporary binary:", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"error: failed to build temporary CLI binary (exit {proc.returncode})")
    return temp_cli


def run_mojo_suite(root: Path) -> int:
    env = os.environ.copy()
    if shutil.which("mojo") is None:
        pixi_bin = root / ".pixi" / "envs" / "default" / "bin"
        if pixi_bin.is_dir():
            current_path = env.get("PATH", "")
            env["PATH"] = f"{pixi_bin}:{current_path}"
    cmd = ["bash", "tests/run.sh", "test_determinism"]
    print("[mojo] running:", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=root, env=env)
    return proc.returncode


def print_diff_diagnostics(label: str, a_label: str, b_label: str, out_a: bytes, out_b: bytes) -> None:
    print(f"MISMATCH [{label}]: {a_label}={len(out_a)} bytes vs {b_label}={len(out_b)} bytes", file=sys.stderr)
    lines_a = out_a.decode("utf-8", errors="replace").splitlines(keepends=True)
    lines_b = out_b.decode("utf-8", errors="replace").splitlines(keepends=True)
    diff = list(difflib.unified_diff(lines_a, lines_b, fromfile=a_label, tofile=b_label, n=2))
    max_lines = 60
    for line in diff[:max_lines]:
        sys.stderr.write(line)
    if len(diff) > max_lines:
        print(f"... ({len(diff) - max_lines} more diff lines truncated)", file=sys.stderr)


def run_cli_checks(root: Path, cli_arg: str | None, threads_a: int, threads_b: int) -> int:
    cases: list[tuple[str, list[str]]] = [
        ("edit_global", ["--costs", "edit", "--mode", "global"]),
        ("affine_global", ["--costs", "affine:4,6,2", "--mode", "global"]),
        ("affine_infix", ["--costs", "affine:4,6,2", "--mode", "infix"]),
        ("affine_local2", ["--costs", "affine:4,6,2", "--mode", "local:2"]),
        ("two_piece_global", ["--costs", "two-piece:4,6,2,24,1", "--mode", "global"]),
        ("asym_del_global", ["--costs", "affine:4,5,2", "--deletions", "6,1", "--mode", "global"]),
    ]
    formats = ("tsv", "sam", "paf")
    strand_opts: list[tuple[str, list[str]]] = [("fwd", []), ("both", ["--both-strands"])]

    failures = 0
    checked = 0
    with tempfile.TemporaryDirectory(prefix="karan_det_") as td:
        tmpdir = Path(td)
        cli = resolve_cli(root, cli_arg, tmpdir)
        tsv = tmpdir / "pairs.tsv"
        pair_count = write_pairs_tsv(tsv)
        print(f"[cli] binary={cli} pairs={pair_count} threads={threads_a} vs {threads_b}")

        for case_name, cost_mode_args in cases:
            for fmt in formats:
                for strand_name, strand_args in strand_opts:
                    label = f"{case_name}:{fmt}:{strand_name}"
                    base_cmd = [str(cli), *cost_mode_args, *strand_args, "--format", fmt, "--pairs", str(tsv)]
                    proc_a = subprocess.run([*base_cmd, "--threads", str(threads_a)], cwd=root, capture_output=True)
                    proc_b = subprocess.run([*base_cmd, "--threads", str(threads_b)], cwd=root, capture_output=True)
                    checked += 1

                    if proc_a.returncode != 0 or proc_b.returncode != 0:
                        print(
                            f"ERROR    [{label}]: exit {threads_a}t={proc_a.returncode} "
                            f"{threads_b}t={proc_b.returncode}",
                            file=sys.stderr,
                        )
                        if proc_a.stderr:
                            sys.stderr.write(proc_a.stderr.decode("utf-8", errors="replace"))
                        if proc_b.stderr:
                            sys.stderr.write(proc_b.stderr.decode("utf-8", errors="replace"))
                        failures += 1
                        continue

                    if proc_a.stdout != proc_b.stdout:
                        print_diff_diagnostics(
                            label, f"threads={threads_a}", f"threads={threads_b}", proc_a.stdout, proc_b.stdout
                        )
                        failures += 1

    if failures:
        print(f"[cli] FAIL: {failures}/{checked} cases mismatched or errored", file=sys.stderr)
        return 1
    print(f"[cli] OK: {checked}/{checked} cases byte-identical across threads {threads_a} vs {threads_b}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify byte-for-byte determinism across Mojo tests and CLI.")
    parser.add_argument("--cli", default=None, help="Path to karan CLI binary (default: build/cli/karan).")
    parser.add_argument("--skip-mojo", action="store_true", help="Skip bash tests/run.sh test_determinism.")
    parser.add_argument("--skip-cli", action="store_true", help="Skip CLI stdout determinism checks.")
    parser.add_argument("--threads-a", type=int, default=1, help="First thread count (default: 1).")
    parser.add_argument("--threads-b", type=int, default=18, help="Second thread count (default: 18).")
    args = parser.parse_args()

    if args.threads_a < 1 or args.threads_b < 1:
        raise SystemExit("error: thread counts must be >= 1")

    root = repo_root()
    if not args.skip_mojo:
        rc = run_mojo_suite(root)
        if rc != 0:
            return rc

    if not args.skip_cli:
        rc = run_cli_checks(root, args.cli, args.threads_a, args.threads_b)
        if rc != 0:
            return rc

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
