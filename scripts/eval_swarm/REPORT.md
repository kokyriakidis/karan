# Eval Swarm Report

Generated: 2026-12-25T20:46:13+00:00

## Summary

- **accepted**: 9

## Tasks

| ID | Status | Pattern | Owner | Verify | Title |
|---|---|---|---|---|---|
| wave2-seeded | accepted | adversarial-redteam | seeded-redteam-worker | pass | Fix seeded.mojo correctness bugs, decompose, add red-team tests |
| wave2-bindings | accepted | adversarial-redteam | bindings-worker | pass | Zero-warning C/Python/CLI bindings, zero-copy C hot path, decompose CLI |
| wave2-determinism | accepted | determinism-gate | determinism-worker | pass | Add 1t/4t/18t and CLI byte-for-byte determinism suite |
| wave3-gotoh | accepted | oracle-parity | gotoh-refactor-worker | pass | Decompose gotoh.linear_path into clean zero-diff helpers |
| wave3-api-lanes | accepted | oracle-parity | api-lanes-worker | pass | Decompose api.search and deduplicate lane stage boilerplate |
| wave4-scoring | accepted | perf-memory-gate | scoring-opt-worker | pass | Zero-copy ImmSpan in scoring/vector_score/gap_affine + tighter optimal_band |
| wave4-bitpar-seeded | accepted | perf-memory-gate | bitpar-seeded-worker | pass | Dynamic mid-round bound tightening in edit_search + SIMD prefix/suffix in seeded |
| wave4-lanes-pack | accepted | perf-memory-gate | lanes-pack-worker | pass | Direct-transpose interior fast path in lanes.side_by_side |
| wave3-sentinels | accepted | adversarial-redteam | sentinel-fix-worker | pass | Refuse 0xFE/0xFF sentinels on SIMD-lane distance and local-score fast paths |

### wave2-seeded: Fix seeded.mojo correctness bugs, decompose, add red-team tests
- Summary: Fixed all seeded.mojo correctness/contract bugs (penalties_of, refuse_sentinels, negative max_gap_wfa, restrictive band fallback, mismatch < D+I check, pre-DP _exact_match filtering, early _min_gap_cost pruning) and decomposed _chain_anchors into _collect_verified_anchors/_fenwick_chain/_merge_chain plus _align_infix_overhang. Expanded test_seeded.mojo (9/9 pass, 0 warnings, 1 Mb seeded global 2.759 ms) and added tests/test_redteam.mojo (7/7 pass, 0 warnings, incl. oracle parity & Metal GPU parity). Red-team probe uncovered real sentinel-check bypass bugs outside owned files: karan/batches.mojo:177 distances_in_lanes and karan/search.mojo:30 local_scores_by_lane do not reject 0xFE/0xFF (affects short distances() and search() global/local).
- Review (eval-reviewer, accepted): verify.ok=true (test_seeded 9/9, test_redteam 7/7, 0 warnings). Import changes strictly downward (std.bit, common, penalties). Zero deprecated Mojo syntax. Cleanly fixed seeded.mojo contract bugs and decomposed _chain_anchors; sentinel bypass finding resolved in wave3-sentinels.

### wave2-bindings: Zero-warning C/Python/CLI bindings, zero-copy C hot path, decompose CLI
- Summary: Eliminated all 62 Mojo 1.3.0 compiler warnings (build-c: 58->0, build-python: 2->0, build-cli: 2->0); replaced OptionalPointer with OptCInts/OptCSpace/OptCBytes (verified 8-byte ABI), .MAX/.MIN with .max/.min, and fixed refused_pairs AnyOrigin capture warnings. Added zero-copy _byte_span in c/karan_c.mojo for distance_code, align_into, karan_score, karan_local_scores, alignments_part, and SharedSearch.run, deduplicated scoring batch length checks/string collection, and fixed 3 null-pointer-with-length-0 abort bugs caught by new tests (ByteTexts.letters, refused_pairs, SharedSearch.run). Decomposed cli/karan_cli.mojo:run from 406 LOC to 82 LOC (CliConfig/_parse_args, PairInputs/_load_pairs, _reverse_complement_all, _print_sam_header, _format_pair_line, _emit_alignments) with 0-byte diff across tsv/sam/paf/distance/both-strands/help. Added null-ptr, non-UTF-8 zero-copy, invalid scoring matrix, and batch fallback tests in tests/test_c_api.cpp. All tests and board verify PASS.
- Review (eval-reviewer, accepted): verify.ok=true (test-c, test-python, test-cli pass, 0 warnings). Zero deprecated Mojo syntax (OptionalPointer and .MAX/.MIN eliminated). Zero-copy _byte_span hot path, null-ptr/len-0 guards, and CLI run() decomposition verified.

### wave2-determinism: Add 1t/4t/18t and CLI byte-for-byte determinism suite
- Summary: Added tests/test_determinism.mojo (8/8 tests passing, 0 compiler warnings, 10.4s runtime on Apple M5 Pro) and stdlib-only scripts/eval/check_determinism.py (passes python3 -I; 36/36 CLI cases across tsv/sam/paf, fwd/--both-strands, and 6 cost/mode combos byte-identical for 1t vs 18t on 37 pairs). Verified via board.py verify wave2-determinism (PASS).
- Review (eval-reviewer, accepted): verify.ok=true (test_determinism 8/8, check_determinism.py 36/36 CLI cases pass). scripts/eval/check_determinism.py passes python3 -I -m py_compile. Zero deprecated Mojo syntax.

### wave3-gotoh: Decompose gotoh.linear_path into clean zero-diff helpers
- Summary: Decomposed gotoh.linear_path (396->151 LOC) into _largest_first_indices, _split_frame, _split_single_parallel, _split_level_parallel, _solve_leaves_parallel; 0 warnings, byte-identical.
- Review (eval-reviewer, accepted): verify.ok=true (test_alignment, test_determinism pass, 0 warnings). Clean zero-diff decomposition of gotoh.linear_path with zero import changes and zero deprecated Mojo syntax.

### wave3-api-lanes: Decompose api.search and deduplicate lane stage boilerplate
- Summary: Decomposed api.search (235->47 LOC) into _score_references and _align_kept_hits; extracted _initial_stop, _clamp_band, _retry_buckets, _fill_retry_group in lanes.mojo; 0 warnings, byte-identical.
- Review (eval-reviewer, accepted): verify.ok=true (test_alignment, test_ksw2, test_ksw_ties, test_determinism pass, 0 warnings). Clean decomposition of api.search and deduplicated lane stage helpers; zero import changes, zero deprecated Mojo syntax.

### wave4-scoring: Zero-copy ImmSpan in scoring/vector_score/gap_affine + tighter optimal_band
- Summary: Changed wavefront_score, wavefront_align, reach_back, reached_from, vector_align, traced_band, BandSweep.__init__, BandWalk.through, BandWalk.finish, and certified_alignment to take ImmSpan[UInt8, _] and removed all 6 redundant List[UInt8] copies in scoring.mojo (host_score, global_on_host, local_by_span). Tightened vector_score.optimal_band by subtracting 4 * max(0, Int(gaps.extend) - Int(gaps.open)) from slack for the >=2 distinct gap runs any detour t >= 1 requires. Verified zero compiler warnings, test_alignment (106/106), test_redteam (7/7), test_determinism (8/8), fuzz 2000 (2000/2000 agree), and board verify exit 0. Note: bench_suite.py ran under concurrent host build load (peak_rss_mb 35.72 vs 36.00 baseline; scoring_global_3k_1t 1.117 vs 0.690, scoring_local_3k_1t 4.170 vs 2.862, scoring_linear_3k_1t 3.218 vs 2.866, scoring_linear_3k_18t 2.855 vs 2.968; unrelated batch_unit_dist_20k_1t was 0.38x baseline).
- Review (eval-reviewer, accepted): verify.ok=true (test_alignment 106/106, test_redteam 7/7, test_determinism 8/8, 0 warnings). Zero-copy ImmSpan API and tighter optimal_band verified; wave4 scoring_global_3k_1t 0.680 vs 0.690 ms (1.01x), local/linear 1t neutral (~+1.5%), peak_rss 35.84 vs 36.00 MB. Zero import changes, zero deprecated Mojo syntax.

### wave4-bitpar-seeded: Dynamic mid-round bound tightening in edit_search + SIMD prefix/suffix in seeded
- Summary: edit_search.mojo: dynamic mid-round bound tightening with tight=min(bound,best) for new_top and reach (<= tight preserves rightmost optimal ties); unit_infix_30k_4k_1t 0.642 ms vs 0.659 ms baseline (1.03x), fuzz 2000 pass. seeded.mojo: 4-way unrolled umax 16B sentinel scan (_refuse_sentinels: 0.677->0.020 ms, 33.9x) + 32B/16B/8B SIMD _exact_match (collect: 0.050->0.030 ms) + SIMD _common_prefix_len/_common_suffix_len with ctz/clz (gaps: 0.361->0.025 ms, 14.4x); seeded_global_1mb_1t 2.251 ms (wave3) / 1.412 ms (baseline) -> 1.109 ms (1.27x vs baseline, 2.03x vs wave3). All 4 test suites pass with zero warnings; exhaustive edge checks on lengths 0..80 (sentinels) and 0..72 (match/prefix/suffix) pass.
- Review (eval-reviewer, accepted): verify.ok=true (test_alignment 106/106, test_seeded 9/9, test_ksw_ties 8/8, test_redteam 7/7, 0 warnings). Mid-round bound tightening and SIMD sentinel/match/prefix-suffix verified in wave4: seeded_global_1mb_1t 1.412->1.120 ms (1.26x vs base, 2.01x vs wave3), unit_infix_30k_4k_1t 0.659->0.609 ms (1.08x). Only downward imports added (std.bit, FIRST_SENTINEL). Zero deprecated Mojo syntax.

### wave4-lanes-pack: Direct-transpose interior fast path in lanes.side_by_side
- Summary: Fused >= FIRST_SENTINEL detection into lanes.side_by_side (real bytes only, never padding) and added direct-transpose interior fast path for full forward unpadded groups (width>=8), caching per-lane source pointers and skipping staging completely when direct_end==stride. Added group_has_sentinel to LaneSpace/LocalSpace, guarded lane_stage (both passes, incl. located/framed_spans), lane_alignment_stage (both passes), and local_stage to skip sentinel lanes without settling/retrying/walking. Removed redundant unsettle_sentinels in batches.mojo and per-reference _holds_sentinel scan in search.mojo (reusing lanes.holds_sentinel for query). Formatted only owned files. Zero warnings. Passed test_alignment (106/106), test_ksw2 (10/10), test_ksw_ties (8/8), test_determinism (8/8), test_redteam (7/7), and board verify PASS. Bench vs baseline (rounds=3): batch_unit_dist_20k_1t 2.794-2.856 ms vs 3.079 ms (1.08-1.10x, recovered from 5.184 ms Wave 3); batch_unit_dist_20k_18t 2.211 ms (1.09x vs 2.420 ms) / 2.821 ms rerun (concurrent workers active on host); peak_rss 35.77-35.89 MB vs 36.00 MB.
- Review (eval-reviewer, accepted): verify.ok=true (test_alignment 106/106, test_ksw2 10/10, test_ksw_ties 8/8, test_determinism 8/8, 0 warnings). Direct-transpose interior fast path + fused sentinel detection verified in wave4: batch_unit_dist_20k_1t 3.079->2.753 ms (1.12x vs base, 1.88x vs wave3), batch_infix_aln_4k_18t 12.633->12.195 ms (1.04x). Sub-3ms 18t overhead remains (batch_unit_dist_20k_18t 2.747 vs 2.420 ms base). Zero deprecated Mojo syntax.

### wave3-sentinels: Refuse 0xFE/0xFF sentinels on SIMD-lane distance and local-score fast paths
- Summary: Guarded SIMD-lane fast paths against 0xFE/0xFF sentinels in karan/batches.mojo (unsettle_sentinels in capped_distances_texts and capped_alignments, preserving input-order UNKNOWN_SYMBOL errors) and karan/search.mojo (_holds_sentinel in local_scores_by_lane with zero import cycle). Hardened tests/test_redteam.mojo sentinel assertions across all APIs (distance, align, score, local_scores, distances short/affine/tail/max_cost/order/long, alignments short edit/affine/long, search global/local/tail, align_seeded short/long). With coordinator approval, updated tests/test_alignment.mojo:4361 (test_device_symbols_stay_in_their_tables) to assert GPU Myers == 298 (DP-verified; unit_distance only supports <=32 symbols) and assert host distances raises on 0xFE or 0xFF. Verified with board.py verify wave3-sentinels: PASS (0 warnings; test_redteam 7/7 passed, test_alignment 106/106 passed).
- Review (eval-reviewer, accepted): verify.ok=true (test_redteam 7/7, test_alignment 106/106, 0 warnings). Closed 0xFE/0xFF sentinel bypasses in batches.mojo and search.mojo with zero new import cycles (search->lanes already existed). Zero deprecated Mojo syntax.
