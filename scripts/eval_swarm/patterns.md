# Karan Eval Swarm Verification Patterns

Every task on `scripts/eval_swarm/queue.json` must follow at least one canonical pattern below and pass `board.py verify <id>` with exit code 0 before review.

## 1. `oracle-parity`
- Compare outputs byte-for-byte against an independent ground truth:
  - Full dynamic programming matrix (`tests/oracle.mojo`, `tests/fuzz.mojo`).
  - WFA2-lib regression set (`pixi run test-wfa`).
  - minimap2 C/PAF parity (`pixi run test-ksw2`, `pixi run test-ksw-ties`, `pixi run test-long`, `pixi run fuzz-long`).
- Review bar: exact optimal cost/score and exact CIGAR under the specified `Ties` rule; zero relaxed tolerances.

## 2. `determinism-gate`
- Verify identical outputs across thread counts (`1`, `4`, `18`), execution paths (single vs `Aligner` vs byte-span vs batch vs Metal GPU when available), and CLI formats (`tsv`, `sam`, `paf`).
- Exemplars: `tests/test_determinism.mojo`, `scripts/eval/check_determinism.py`.
- Review bar: 0-byte diff across all runs; exits non-zero with line-level diagnostics on any drift.

## 3. `adversarial-redteam`
- Stress boundaries and refusal paths deliberately:
  - Degenerate sequence lengths (`0`, `1`, `2`, `63`, `64`, `65`, `127`, `128`, `129`, primes).
  - Extreme/asymmetric/two-piece costs, `mismatch > 2*(open + ext)`, `Int8.min`/`Int8.max` tables, 1-letter alphabets.
  - `0xFE`/`0xFF` sentinel bytes, invalid costs/modes/bands, negative `max_gap_wfa`, `max_memory` forced splits, Z-drop/end-bonus edges.
  - Bogus, reverse, overlapping, duplicate, and out-of-bounds seeds in `Aligner.align_seeded`.
  - C/C++/Python/CLI error codes and exceptions.
- Exemplars: `tests/test_redteam.mojo`, `tests/test_seeded.mojo`, `tests/test_c_api.cpp`.

## 4. `perf-memory-gate`
- Record repeatable M5 Pro timing (median of 3 runs) and peak RSS (`/usr/bin/time -l`) via `scripts/eval/bench_suite.py`.
- Every optimization wave must compare against `build/eval/baseline.json` and pass all parity/determinism checks.
- Review bar: keep only changes that improve latency or peak memory without regressing other workloads or breaking exactness.

## Universal Review Checklist
- [ ] Respects strict top-down module layering (`CLAUDE.md`, zero import cycles).
- [ ] Zero Mojo 1.3.0 compiler warnings on all targets (including `c/karan_c.mojo`, `python/_karan.mojo`, `cli/karan_cli.mojo`).
- [ ] Formatted with `pixi run format` (120 columns) and follows `.claude/skills/mojo-syntax`.
- [ ] Python scripts are stdlib-only and pass `python3 -I`.
- [ ] `scripts/eval_swarm/board.py verify <id>` exited 0.
