"""Tests and megabase benchmark for karan.Aligner.align_seeded (Mode.GLOBAL and Mode.INFIX)."""

from std.testing import TestSuite, assert_equal, assert_false, assert_true
from std.time import perf_counter_ns

from karan import Aligner, Band, Costs, ErrorKind, Mode, Seed, Ties, align
from karan.cigar import cigar_runs, run_letter, run_length
from karan.errors import AlignmentError
from karan.search_space import SearchSpace
from karan.seeded import (
    DEFAULT_MAX_GAP_WFA,
    _CHAIN_WINDOW,
    _SV_JUMP_PENALTY,
    _Anchor,
    _emit_seeded_body,
    _fenwick_chain,
    _local_cand,
    _merge_chain,
    _min_gap_cost,
)
from karan.wavefront import HISTORY_LIMIT


def _verify_cigar(
    reference: Span[UInt8, _],
    query: Span[UInt8, _],
    ref_start: Int,
    ref_end: Int,
    cigar: String,
    allow_m_only: Bool = False,
) raises:
    var parsed = cigar_runs(cigar)
    var r = ref_start
    var q = 0
    for i in range(len(parsed[0])):
        var op = parsed[0][i]
        var n = parsed[1][i]
        assert_true(n > 0)
        if allow_m_only:
            assert_true(op != UInt8(ord("=")) and op != UInt8(ord("X")), "expected M instead of =/X when eqx=False")
        if op == UInt8(ord("=")):
            for k in range(n):
                assert_equal(reference[r + k], query[q + k])
            r += n
            q += n
        elif op == UInt8(ord("X")) or op == UInt8(ord("M")):
            r += n
            q += n
        elif op == UInt8(ord("D")):
            r += n
        elif op == UInt8(ord("I")):
            q += n
        else:
            assert_true(False, "unexpected CIGAR op")
    assert_equal(r, ref_end)
    assert_equal(q, len(query))


def _runs_to_cigar(runs: List[UInt64]) -> String:
    var out = String()
    for r in runs:
        out += String(run_length(r), chr(Int(run_letter(r))))
    return out^


def _pseudo_dna(n: Int, seed: UInt64) -> List[UInt8]:
    var out = List[UInt8](capacity=n)
    var bases = "ACGT".as_bytes()
    var x = seed
    for _ in range(n):
        x = x * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        out.append(bases[Int((x >> 33) & 3)])
    return out^


def _other_base(b: UInt8) -> UInt8:
    if b == UInt8(ord("A")):
        return UInt8(ord("C"))
    return UInt8(ord("A"))


def test_megabase_global_with_large_svs() raises:
    """Aligns a 1.02 Mb allele vs 1.00 Mb reference containing SNPs, a 60 kb insertion, and a 40 kb deletion."""
    var n = 1_000_000
    var ref_seq = _pseudo_dna(n, 12345)
    # Build query: [0..300k) with 200 SNPs + 60kb insertion + [300k..700k) + skip [700k..740k) + [740k..1M)
    var ins = _pseudo_dna(60_000, 99999)
    var qry = List[UInt8](capacity=n + 20_000)
    var seeds = List[Seed]()
    # Segment 1: 0..300k with SNPs every 1500 bp
    for i in range(300_000):
        var b = ref_seq[i]
        if i % 1500 == 750:
            b = UInt8(ord("A")) if b != UInt8(ord("A")) else UInt8(ord("C"))
        qry.append(b)
    for i in range(0, 300_000 - 20, 200):
        if i % 1500 <= 730 or i % 1500 >= 751:
            seeds.append(Seed(i, i, 19, False, False))
    # 60 kb insertion at r=300k
    qry.extend(Span(ins))
    # Segment 2: 300k..700k
    var q_off2 = len(qry)
    for i in range(300_000, 700_000):
        qry.append(ref_seq[i])
    for i in range(300_000, 700_000 - 20, 200):
        seeds.append(Seed(i, q_off2 + (i - 300_000), 19, False, False))
    # 40 kb deletion [700k..740k), then segment 3: 740k..1M
    var q_off3 = len(qry)
    for i in range(740_000, n):
        qry.append(ref_seq[i])
    for i in range(740_000, n - 20, 200):
        seeds.append(Seed(i, q_off3 + (i - 740_000), 19, False, False))
    # Inject a few bogus/reverse/overlapping noise seeds to test robustness
    seeds.append(Seed(50_000, 900_000, 19, False, False))
    seeds.append(Seed(100_000, 100_000, 19, True, False))

    var aligner = Aligner(warm=False)
    var costs = Costs.two_piece(6, 6, 2, 24, 1)
    var t0 = perf_counter_ns()
    var opt = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), costs, Mode.GLOBAL)
    var ms = Float64(perf_counter_ns() - t0) * 1e-6
    assert_true(Bool(opt))
    var al = opt.take()
    print("1 Mb seeded global (60kb ins + 40kb del + 200 SNPs):", ms, "ms, cost =", al.cost)
    _verify_cigar(Span(ref_seq), Span(qry), al.reference_start, al.reference_end, al.cigar)
    assert_equal(al.reference_start, 0)
    assert_equal(al.reference_end, n)
    # 200 SNPs * 6 + (24 + 60000) + (24 + 40000) = 101248
    assert_equal(al.cost, 200 * 6 + (24 + 60_000) + (24 + 40_000))


def test_infix_read_with_large_sv_and_ends() raises:
    """Places a 20 kb read containing a 12 kb deletion and unseeded ends anywhere inside a 300 kb walk."""
    var ref_seq = _pseudo_dna(300_000, 54321)
    var start = 120_000
    var qry = List[UInt8](capacity=20_000)
    # 10 kb from [120k..130k), skip 12 kb [130k..142k), 10 kb from [142k..152k)
    for i in range(start, start + 10_000):
        qry.append(ref_seq[i])
    for i in range(start + 22_000, start + 32_000):
        qry.append(ref_seq[i])
    # Mutate 2 bases inside query (including near ends)
    qry[50] = UInt8(ord("A")) if qry[50] != UInt8(ord("A")) else UInt8(ord("T"))
    qry[19_950] = UInt8(ord("G")) if qry[19_950] != UInt8(ord("G")) else UInt8(ord("C"))

    # Give seeds only in interior [200..9800] and [10200..19800] so Mode.INFIX must extend both ends!
    var seeds = List[Seed]()
    for i in range(200, 9800, 150):
        seeds.append(Seed(start + i, i, 19, False, False))
    for i in range(200, 9800, 150):
        seeds.append(Seed(start + 22_000 + i, 10_000 + i, 19, False, False))

    var aligner = Aligner(warm=False)
    var opt = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), Costs.edit(), Mode.INFIX)
    assert_true(Bool(opt))
    var al = opt.take()
    _verify_cigar(Span(ref_seq), Span(qry), al.reference_start, al.reference_end, al.cigar)
    assert_equal(al.reference_start, start)
    assert_equal(al.reference_end, start + 32_000)
    assert_equal(al.cost, 12_000 + 2)

    # max_cost pruning rejects cleanly
    var pruned = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), Costs.edit(), Mode.INFIX, max_cost=2000)
    assert_false(Bool(pruned))


def _match_at(ref_seq: List[UInt8], query: List[UInt8], r: Int, q: Int, k: Int) -> Bool:
    for i in range(k):
        if ref_seq[r + i] != query[q + i]:
            return False
    return True


def test_infix_segdup_stray_repeat_and_exact_tail() raises:
    """Mode.INFIX with max_cost rejects distant stray repeat seeds, picks the better segdup copy,
    and extends a long unseeded exact tail cleanly."""
    var ref_len = 400_000
    var ref_seq = _pseudo_dna(ref_len, 999)
    # Copy a 20 kb segment from 50_000 to 300_000 and add 20 SNPs to copy A (50_000) so copy B (300_000) is exact.
    var read_len = 20_000
    var query = List[UInt8](capacity=read_len)
    for i in range(read_len):
        var b = ref_seq[50_000 + i]
        ref_seq[300_000 + i] = b
        query.append(b)
    for s in range(20):
        var p = 50_000 + 200 + s * 900
        ref_seq[p] = UInt8(ord("C")) if ref_seq[p] == UInt8(ord("A")) else UInt8(ord("A"))
    # Give seeds ONLY on the first 5 kb of the read at both copy A (with SNPs) and copy B (exact),
    # leaving the remaining 15 kb completely unseeded (testing exact tail extension!) PLUS stray seeds at 390_000.
    var seeds = List[Seed]()
    for q in range(0, 5000, 50):
        if _match_at(ref_seq, query, 50_000 + q, q, 19):
            seeds.append(Seed(50_000 + q, q, 19, False, False))
        seeds.append(Seed(300_000 + q, q, 19, False, False))
    # Inject a stray repeat seed 90 kb downstream for the last 500 bp of query.
    for i in range(500):
        ref_seq[390_000 + i] = query[read_len - 500 + i]
    for q in range(read_len - 500, read_len - 20, 20):
        seeds.append(Seed(390_000 + (q - (read_len - 500)), q, 19, False, False))

    var aln = Aligner()
    var opt = aln.align_seeded(Span(ref_seq), Span(query), Span(seeds), Costs.edit(), mode=Mode.INFIX, max_cost=2000)
    assert_true(Bool(opt))
    var al = opt.take()
    assert_equal(al.reference_start, 300_000)
    assert_equal(al.reference_end, 320_000)
    assert_equal(al.cost, 0)
    _verify_cigar(Span(ref_seq), Span(query), al.reference_start, al.reference_end, al.cigar)


def test_mismatch_dearer_than_del_plus_ins() raises:
    """When mismatch > D+I cost, 1-bp mismatch gaps delegate to exact sub-alignment and honor ties."""
    var n = 2048
    var ref_seq = _pseudo_dna(n, 7777)
    var qry = ref_seq.copy()
    qry[1000] = _other_base(qry[1000])
    # Anchor immediately before and after position 1000 so the gap is exactly mdr=1, mdq=1.
    var seeds = List[Seed]()
    seeds.append(Seed(0, 0, 1000, False, False))
    seeds.append(Seed(1001, 1001, n - 1001, False, False))

    var costs = Costs.affine(10, 1, 1)  # mismatch=10 > del(1)+ins(1) = 2+2 = 4
    var aligner = Aligner(warm=False)

    var opt_l = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), costs, Mode.GLOBAL, ties=Ties.LEFT)
    assert_true(Bool(opt_l))
    var al_l = opt_l.take()
    assert_equal(al_l.cost, 4)
    assert_equal(al_l.cigar, "1000=1D1I1047=")
    _verify_cigar(Span(ref_seq), Span(qry), al_l.reference_start, al_l.reference_end, al_l.cigar)

    var opt_r = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), costs, Mode.GLOBAL, ties=Ties.RIGHT)
    assert_true(Bool(opt_r))
    var al_r = opt_r.take()
    assert_equal(al_r.cost, 4)
    assert_equal(al_r.cigar, "1000=1I1D1047=")
    _verify_cigar(Span(ref_seq), Span(qry), al_r.reference_start, al_r.reference_end, al_r.cigar)

    # Tie case: mismatch == del(1) + ins(1) = 4; must delegate so exact Ties are honored.
    var tie_costs = Costs.affine(4, 1, 1)
    var opt_tie = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), tie_costs, Mode.GLOBAL, ties=Ties.LEFT)
    assert_true(Bool(opt_tie))
    var al_tie = opt_tie.take()
    var exact_tie = align(Span(ref_seq), Span(qry), tie_costs, Mode.GLOBAL, ties=Ties.LEFT)
    assert_equal(al_tie.cost, exact_tie.cost)
    assert_equal(al_tie.cigar, exact_tie.cigar)


def test_bogus_high_weight_seeds_cannot_hijack_chain() raises:
    """Bogus non-matching seeds must be rejected before DP so they cannot inflate dp[i] and hijack best_last."""
    var n = 4000
    var ref_seq = _pseudo_dna(n, 31415)
    var qry = ref_seq.copy()
    # One SNP at 2000 so there is a real mismatch gap.
    qry[2000] = _other_base(qry[2000])

    # Real seeds covering [0..1999] and [2001..3999] in small 20-bp anchors every 100 bp.
    var seeds = List[Seed]()
    for p in range(0, 1980, 100):
        seeds.append(Seed(p, p, 20, False, False))
    for p in range(2005, 3980, 100):
        seeds.append(Seed(p, p, 20, False, False))
    # Inject massive bogus seed (length 1500) that does NOT match bytes, sitting after the first real seed
    # and shifted slightly off-diagonal so it would hijack dp[i] and truncate the chain if unverified.
    seeds.append(Seed(200, 250, 1500, False, False))
    seeds.append(Seed(2200, 2201, 1600, False, False))

    var aligner = Aligner(warm=False)
    var costs = Costs.affine(4, 6, 2)
    # With small max_gap_wfa=32, a hijacked/truncated chain would emit giant D+I instead of exact cost 4.
    var opt = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), costs, Mode.GLOBAL, max_gap_wfa=32)
    assert_true(Bool(opt))
    var al = opt.take()
    assert_equal(al.cost, 4)
    assert_equal(al.cigar, "2000=1X1999=")
    _verify_cigar(Span(ref_seq), Span(qry), al.reference_start, al.reference_end, al.cigar)


def test_sentinel_refusal() raises:
    """0xFE and 0xFF bytes must raise ErrorKind.UNKNOWN_SYMBOL."""
    var n = 1500
    var ref_ok = _pseudo_dna(n, 42)
    var qry_ok = ref_ok.copy()
    var seeds = List[Seed]()
    seeds.append(Seed(0, 0, 500, False, False))
    var aligner = Aligner(warm=False)

    var bad_vals: List[UInt8] = [0xFE, 0xFF]
    for bv in bad_vals:
        var ref_bad = ref_ok.copy()
        ref_bad[700] = bv
        var caught_ref = False
        try:
            _ = aligner.align_seeded(Span(ref_bad), Span(qry_ok), Span(seeds), Costs.edit(), Mode.GLOBAL)
        except e:
            assert_equal(e.kind, ErrorKind.UNKNOWN_SYMBOL)
            caught_ref = True
        assert_true(caught_ref, "expected UNKNOWN_SYMBOL for sentinel in reference")

        var qry_bad = qry_ok.copy()
        qry_bad[900] = bv
        var caught_qry = False
        try:
            _ = aligner.align_seeded(Span(ref_ok), Span(qry_bad), Span(seeds), Costs.edit(), Mode.GLOBAL)
        except e:
            assert_equal(e.kind, ErrorKind.UNKNOWN_SYMBOL)
            caught_qry = True
        assert_true(caught_qry, "expected UNKNOWN_SYMBOL for sentinel in query")


def test_invalid_costs_and_args_refusal() raises:
    """Invalid costs, negative max_gap_wfa, and unsupported modes must raise proper AlignmentError."""
    var n = 1500
    var ref_seq = _pseudo_dna(n, 101)
    var qry = ref_seq.copy()
    var seeds = List[Seed]()
    seeds.append(Seed(0, 0, 500, False, False))
    var aligner = Aligner(warm=False)

    # Factory rejects zero mismatch.
    var caught_factory = False
    try:
        _ = Costs.affine(0, 1, 1)
    except e:
        assert_equal(e.kind, ErrorKind.INVALID_SCORING)
        caught_factory = True
    assert_true(caught_factory)

    # Directly constructed invalid Costs (zero mismatch / negative extension) rejected by align_seeded.
    var bad_zero = Costs(0, 1, 1, -1, 0)
    var caught_zero = False
    try:
        _ = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), bad_zero, Mode.GLOBAL)
    except e:
        assert_equal(e.kind, ErrorKind.INVALID_SCORING)
        caught_zero = True
    assert_true(caught_zero)

    var bad_neg = Costs(-2, 1, 1, -1, 0)
    var caught_neg = False
    try:
        _ = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), bad_neg, Mode.GLOBAL)
    except e:
        assert_equal(e.kind, ErrorKind.INVALID_SCORING)
        caught_neg = True
    assert_true(caught_neg)

    # Negative max_gap_wfa rejected.
    var caught_gap = False
    try:
        _ = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), Costs.edit(), Mode.GLOBAL, max_gap_wfa=-1)
    except e:
        assert_equal(e.kind, ErrorKind.INVALID_ARGUMENT)
        caught_gap = True
    assert_true(caught_gap)

    # Unsupported modes rejected.
    var bad_modes = List[Mode]()
    bad_modes.append(Mode.local(2))
    bad_modes.append(Mode.PREFIX)
    bad_modes.append(Mode.SUFFIX)
    bad_modes.append(Mode.extension(1))
    for bm in bad_modes:
        var caught_mode = False
        try:
            _ = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), Costs.edit(), bm)
        except e:
            assert_equal(e.kind, ErrorKind.INVALID_ARGUMENT)
            caught_mode = True
        assert_true(caught_mode)


def test_restrictive_band_is_honored() raises:
    """When band does not cover (rlen, qlen), align_seeded must fall back to exact aligned_within."""
    var n = 1500
    var ref_seq = _pseudo_dna(n, 2026)
    # Build query with a 10-bp deletion in the middle: target diagonal is +10.
    var qry = List[UInt8](capacity=n - 10)
    for i in range(700):
        qry.append(ref_seq[i])
    for i in range(710, n):
        qry.append(ref_seq[i])

    var seeds = List[Seed]()
    seeds.append(Seed(0, 0, 690, False, False))
    seeds.append(Seed(720, 710, 770, False, False))

    var aligner = Aligner(warm=False)
    # Band.around(4) excludes the target diagonal +10 -> aligned_within returns not_found() -> None.
    var opt_out = aligner.align_seeded(
        Span(ref_seq), Span(qry), Span(seeds), Costs.edit(), Mode.GLOBAL, band=Band.around(4)
    )
    assert_false(Bool(opt_out), "expected None when restrictive band excludes target diagonal")

    # Band.around(12) covers target diagonal +10 and allows the deletion; must match exact align().
    var band_ok = Band.around(12)
    var costs = Costs.affine(4, 6, 2)
    var opt = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), costs, Mode.GLOBAL, band=band_ok)
    assert_true(Bool(opt))
    var al = opt.take()
    var exact = align(Span(ref_seq), Span(qry), costs, Mode.GLOBAL, band=band_ok)
    assert_equal(al.cost, exact.cost)
    assert_equal(al.cigar, exact.cigar)


def test_runs_eqx_and_exact_max_cost_boundary() raises:
    """Checks runs=True vs runs=False equivalence, eqx=False (M ops), and exact max_cost pass/reject boundary."""
    var n = 2000
    var ref_seq = _pseudo_dna(n, 8888)
    var qry = List[UInt8](capacity=n + 5)
    for i in range(800):
        qry.append(ref_seq[i])
    # 5-bp insertion at 800
    var ins = "ACGTA".as_bytes()
    for b in ins:
        qry.append(b)
    for i in range(800, n):
        var b = ref_seq[i]
        if i == 1400:
            b = _other_base(b)
        qry.append(b)

    var seeds = List[Seed]()
    seeds.append(Seed(0, 0, 790, False, False))
    seeds.append(Seed(810, 815, 580, False, False))
    seeds.append(Seed(1410, 1415, 580, False, False))

    var costs = Costs.affine(4, 6, 2)  # 5-bp ins = 6+10 = 16, 1 SNP = 4 => total 20
    var aligner = Aligner(warm=False)

    var opt_str = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), costs, Mode.GLOBAL, runs=False, eqx=True)
    var opt_run = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), costs, Mode.GLOBAL, runs=True, eqx=True)
    assert_true(Bool(opt_str))
    assert_true(Bool(opt_run))
    var al_str = opt_str.take()
    var al_run = opt_run.take()
    assert_equal(al_str.cost, 20)
    assert_equal(al_run.cost, 20)
    assert_equal(al_run.cigar, "")
    assert_equal(_runs_to_cigar(al_run.runs), al_str.cigar)
    _verify_cigar(Span(ref_seq), Span(qry), al_str.reference_start, al_str.reference_end, al_str.cigar)

    # eqx=False must emit M rather than =/X.
    var opt_m = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), costs, Mode.GLOBAL, eqx=False)
    assert_true(Bool(opt_m))
    var al_m = opt_m.take()
    assert_equal(al_m.cost, 20)
    _verify_cigar(Span(ref_seq), Span(qry), al_m.reference_start, al_m.reference_end, al_m.cigar, allow_m_only=True)

    # Exact max_cost boundary: pass at cost (20), reject at cost - 1 (19).
    var opt_at = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), costs, Mode.GLOBAL, max_cost=20)
    assert_true(Bool(opt_at))
    assert_equal(opt_at.take().cost, 20)
    var opt_below = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), costs, Mode.GLOBAL, max_cost=19)
    assert_false(Bool(opt_below))

    # Early _min_gap_cost lower-bound pruning on gap with length diff 5 (min cost 16) when remaining budget < 16.
    var opt_prune = aligner.align_seeded(Span(ref_seq), Span(qry), Span(seeds), costs, Mode.GLOBAL, max_cost=15)
    assert_false(Bool(opt_prune))


def _assert_seeded_matches_fresh(
    mut aligner: Aligner,
    ref_seq: Span[UInt8, _],
    qry: Span[UInt8, _],
    seeds: Span[Seed, _],
    costs: Costs,
    mode: Mode,
    label: String,
) raises:
    var got = aligner.align_seeded(ref_seq, qry, seeds, costs, mode)
    var fresh = Aligner(warm=False)
    var want = fresh.align_seeded(ref_seq, qry, seeds, costs, mode)
    assert_equal(Bool(got), Bool(want), String(label, " presence"))
    if Bool(got):
        var ga = got.take()
        var wa = want.take()
        assert_equal(ga.cost, wa.cost, String(label, " cost"))
        assert_equal(ga.reference_start, wa.reference_start, String(label, " reference_start"))
        assert_equal(ga.reference_end, wa.reference_end, String(label, " reference_end"))
        assert_equal(ga.cigar, wa.cigar, String(label, " cigar"))
        _verify_cigar(ref_seq, qry, ga.reference_start, ga.reference_end, ga.cigar)


def test_seeded_space_reuse_torture() raises:
    """Tortures SeededSpace reuse on a single Aligner across SVs, exact, infix, empty seeds, errors, and unsorted duplicates.
    """
    var aligner = Aligner(warm=True)

    # 1. Large SV global (two-piece costs): 120 kb ref, 4 kb ins, 3 kb del, 40 SNPs.
    var n1 = 120_000
    var ref1 = _pseudo_dna(n1, 11111)
    var ins1 = _pseudo_dna(4_000, 22222)
    var qry1 = List[UInt8](capacity=n1 + 2_000)
    var seeds1 = List[Seed]()
    for i in range(40_000):
        var b = ref1[i]
        if i % 1_000 == 500:
            b = _other_base(b)
        qry1.append(b)
    for i in range(0, 40_000 - 20, 200):
        if i % 1_000 <= 480 or i % 1_000 >= 501:
            seeds1.append(Seed(i, i, 19, False, False))
    qry1.extend(Span(ins1))
    var q1_off2 = len(qry1)
    for i in range(40_000, 80_000):
        qry1.append(ref1[i])
    for i in range(40_000, 80_000 - 20, 200):
        seeds1.append(Seed(i, q1_off2 + (i - 40_000), 19, False, False))
    var q1_off3 = len(qry1)
    for i in range(83_000, n1):
        qry1.append(ref1[i])
    for i in range(83_000, n1 - 20, 200):
        seeds1.append(Seed(i, q1_off3 + (i - 83_000), 19, False, False))
    var costs_sv1 = Costs.two_piece(6, 6, 2, 24, 1)
    _assert_seeded_matches_fresh(
        aligner, Span(ref1), Span(qry1), Span(seeds1), costs_sv1, Mode.GLOBAL, "step1_sv_global"
    )

    # 2. Small exact match.
    var ref2 = _pseudo_dna(160, 33333)
    var qry2 = ref2.copy()
    var seeds2 = List[Seed]()
    seeds2.append(Seed(0, 0, 80, False, False))
    seeds2.append(Seed(80, 80, 80, False, False))
    _assert_seeded_matches_fresh(
        aligner, Span(ref2), Span(qry2), Span(seeds2), Costs.affine(4, 6, 2), Mode.GLOBAL, "step2_small_exact"
    )

    # 3. Mode.INFIX with 2 kb deletion, 2 SNPs, and unseeded ends.
    var ref3 = _pseudo_dna(40_000, 44444)
    var start3 = 15_000
    var qry3 = List[UInt8](capacity=6_000)
    for i in range(start3, start3 + 3_000):
        qry3.append(ref3[i])
    for i in range(start3 + 5_000, start3 + 8_000):
        qry3.append(ref3[i])
    qry3[40] = _other_base(qry3[40])
    qry3[5_960] = _other_base(qry3[5_960])
    var seeds3 = List[Seed]()
    for i in range(150, 2_850, 120):
        seeds3.append(Seed(start3 + i, i, 19, False, False))
    for i in range(150, 2_850, 120):
        seeds3.append(Seed(start3 + 5_000 + i, 3_000 + i, 19, False, False))
    _assert_seeded_matches_fresh(aligner, Span(ref3), Span(qry3), Span(seeds3), Costs.edit(), Mode.INFIX, "step3_infix")

    # 4. Empty seeds.
    var ref4 = _pseudo_dna(800, 55555)
    var qry4 = ref4.copy()
    qry4[400] = _other_base(qry4[400])
    var seeds4 = List[Seed]()
    _assert_seeded_matches_fresh(
        aligner, Span(ref4), Span(qry4), Span(seeds4), Costs.affine(4, 6, 2), Mode.GLOBAL, "step4_empty_seeds"
    )

    # 5. Error: 0xFF sentinel in reference and query.
    var ref5_bad = ref4.copy()
    ref5_bad[250] = 0xFF
    var seeds5 = List[Seed]()
    seeds5.append(Seed(0, 0, 100, False, False))
    var caught_ref = False
    try:
        _ = aligner.align_seeded(Span(ref5_bad), Span(qry4), Span(seeds5), Costs.edit(), Mode.GLOBAL)
    except e:
        assert_equal(e.kind, ErrorKind.UNKNOWN_SYMBOL)
        caught_ref = True
    assert_true(caught_ref, "expected UNKNOWN_SYMBOL for 0xFF in reference")

    var qry5_bad = qry4.copy()
    qry5_bad[500] = 0xFF
    var caught_qry = False
    try:
        _ = aligner.align_seeded(Span(ref4), Span(qry5_bad), Span(seeds5), Costs.edit(), Mode.GLOBAL)
    except e:
        assert_equal(e.kind, ErrorKind.UNKNOWN_SYMBOL)
        caught_qry = True
    assert_true(caught_qry, "expected UNKNOWN_SYMBOL for 0xFF in query")

    # 6. Unsorted + duplicate (r, q) seeds.
    var n6 = 4_000
    var ref6 = _pseudo_dna(n6, 66666)
    var qry6 = List[UInt8](capacity=n6 + 16)
    for i in range(1_200):
        qry6.append(ref6[i])
    var ins6 = _pseudo_dna(12, 66667)
    qry6.extend(Span(ins6))
    for i in range(1_200, 2_500):
        var b = ref6[i]
        if i == 1_900:
            b = _other_base(b)
        qry6.append(b)
    for i in range(2_510, n6):
        qry6.append(ref6[i])

    var sorted_seeds6 = List[Seed]()
    for i in range(0, 1_180, 100):
        sorted_seeds6.append(Seed(i, i, 25, False, False))
    for i in range(1_210, 1_870, 100):
        sorted_seeds6.append(Seed(i, i + 12, 25, False, False))
    for i in range(1_910, 2_470, 100):
        sorted_seeds6.append(Seed(i, i + 12, 25, False, False))
    for i in range(2_520, n6 - 30, 100):
        sorted_seeds6.append(Seed(i, i + 2, 25, False, False))

    var unsorted_dup_seeds6 = List[Seed]()
    for i in range(len(sorted_seeds6) - 1, -1, -1):
        var s = sorted_seeds6[i]
        unsorted_dup_seeds6.append(s)
        if i % 3 == 0:
            # Exact duplicate (r, q, span).
            unsorted_dup_seeds6.append(s)
        if i % 4 == 0:
            # Duplicate (r, q) with shorter span.
            unsorted_dup_seeds6.append(Seed(s.reference, s.query, 15, False, False))
    unsorted_dup_seeds6.append(Seed(200, 3_000, 19, False, False))
    unsorted_dup_seeds6.append(Seed(500, 500, 19, True, False))
    var costs6 = Costs.affine(4, 6, 2)
    _assert_seeded_matches_fresh(
        aligner, Span(ref6), Span(qry6), Span(unsorted_dup_seeds6), costs6, Mode.GLOBAL, "step6_unsorted_dup"
    )

    # 7. Pre-sorted unique seeds on the exact same sequences.
    _assert_seeded_matches_fresh(
        aligner, Span(ref6), Span(qry6), Span(sorted_seeds6), costs6, Mode.GLOBAL, "step7_sorted_unique"
    )

    # 8. Large SV global again (different sizes/positions/costs from step 1).
    var n8 = 100_000
    var ref8 = _pseudo_dna(n8, 77777)
    var ins8 = _pseudo_dna(5_000, 88888)
    var qry8 = List[UInt8](capacity=n8 + 4_000)
    var seeds8 = List[Seed]()
    for i in range(30_000):
        var b = ref8[i]
        if i % 1_000 == 250:
            b = _other_base(b)
        qry8.append(b)
    for i in range(0, 30_000 - 20, 200):
        if i % 1_000 <= 230 or i % 1_000 >= 251:
            seeds8.append(Seed(i, i, 19, False, False))
    var q8_off2 = len(qry8)
    for i in range(32_500, 70_000):
        qry8.append(ref8[i])
    for i in range(32_500, 70_000 - 20, 200):
        seeds8.append(Seed(i, q8_off2 + (i - 32_500), 19, False, False))
    qry8.extend(Span(ins8))
    var q8_off3 = len(qry8)
    for i in range(70_000, n8):
        qry8.append(ref8[i])
    for i in range(70_000, n8 - 20, 200):
        seeds8.append(Seed(i, q8_off3 + (i - 70_000), 19, False, False))
    _assert_seeded_matches_fresh(
        aligner, Span(ref8), Span(qry8), Span(seeds8), Costs.affine(5, 8, 2), Mode.GLOBAL, "step8_sv_global_again"
    )


def _naive_oracle_chain(
    anchors: List[_Anchor],
    costs: Costs,
    is_infix: Bool,
    max_cost: Int,
) -> Tuple[List[Int], List[Int], Int, Bool]:
    """Brute-force O(N^2) oracle matching `_fenwick_chain` semantics with zero Fenwick or ceiling skips.

    Returns `(dp, pred, best_last, had_internal_fenwick_tie)` where `had_internal_fenwick_tie` flags whether
    multiple strictly non-overlapping predecessors shared the exact maximum `dp[j]` when selected by the
    non-local step (since BIT query order can differ from `(r_end, j)` scan order on equal `dp[j]`).
    """
    var n = len(anchors)
    var dp = List[Int](length=n, fill=0)
    var pred = List[Int](length=n, fill=-1)
    var best_score = 0
    var best_last = -1
    var had_internal_tie = False

    for i in range(n):
        var ai = anchors[i]
        var best = ai.span
        var best_p = -1

        # Brute-force strictly non-overlapping scan (Fenwick-before-local tie-break order).
        var f_sc = 0
        var f_idx = -1
        var f_tie = False
        for j in range(i):
            var aj = anchors[j]
            var re = aj.r + aj.span
            var qe = aj.q + aj.span
            if re <= ai.r and qe <= ai.q and dp[j] > 0:
                if dp[j] > f_sc:
                    f_sc = dp[j]
                    f_idx = j
                    f_tie = False
                elif dp[j] == f_sc:
                    f_tie = True
                    var af = anchors[f_idx]
                    var f_re = af.r + af.span
                    if re < f_re:
                        f_idx = j

        var used_f = False
        if f_idx >= 0:
            var af = anchors[f_idx]
            var f_dr = ai.r - (af.r + af.span)
            var f_dq = ai.q - (af.q + af.span)
            if not (is_infix and max_cost >= 0 and _min_gap_cost(costs, f_dr, f_dq) > max_cost):
                var f_ddiff = abs(f_dr - f_dq)
                var f_pen = _SV_JUMP_PENALTY + (f_ddiff // 256 if is_infix else f_ddiff // 1024)
                var f_cand = f_sc + ai.span - f_pen
                if f_cand > best:
                    best = f_cand
                    best_p = f_idx
                    used_f = True

        # Local window scan (strict `>` preserves Fenwick-before-local tie-breaking).
        var diag_i = ai.r - ai.q
        var lo = max(0, i - _CHAIN_WINDOW)
        var local_won = False
        for j in range(i - 1, lo - 1, -1):
            var cand = _local_cand(anchors[j], ai, dp[j], diag_i, costs, is_infix, max_cost)
            if cand > best:
                best = cand
                best_p = j
                local_won = True

        if used_f and not local_won and f_tie:
            had_internal_tie = True

        dp[i] = best
        pred[i] = best_p
        if best > best_score:
            best_score = best
            best_last = i

    return (dp^, pred^, best_last, had_internal_tie)


def _assert_chain_matches_oracle(
    anchors: List[_Anchor],
    costs: Costs,
    is_infix: Bool,
    max_cost: Int,
    label: String,
    reference: Span[UInt8, _] = Span[UInt8, MutAnyOrigin](),
    query: Span[UInt8, _] = Span[UInt8, MutAnyOrigin](),
    check_cigar: Bool = False,
    require_no_internal_tie: Bool = True,
) raises:
    var space = SearchSpace()
    var got_last = _fenwick_chain(anchors, costs, is_infix, max_cost, space.seeded)
    var oracle = _naive_oracle_chain(anchors, costs, is_infix, max_cost)
    ref o_dp = oracle[0]
    ref o_pred = oracle[1]
    var o_last = oracle[2]
    var had_tie = oracle[3]

    var n = len(anchors)
    assert_equal(len(space.seeded.dp), n, String(label, " dp len"))
    assert_equal(len(space.seeded.pred), n, String(label, " pred len"))
    for i in range(n):
        assert_equal(space.seeded.dp[i], o_dp[i], String(label, " dp[", i, "]"))
    if require_no_internal_tie:
        assert_false(had_tie, String(label, " unexpected internal Fenwick score tie"))
    if not had_tie:
        for i in range(n):
            assert_equal(space.seeded.pred[i], o_pred[i], String(label, " pred[", i, "]"))
        assert_equal(got_last, o_last, String(label, " best_last"))

    if check_cigar:
        var got_chain = _merge_chain(anchors, space.seeded, got_last)
        var got_space = SearchSpace()
        var got_aln = _emit_seeded_body(
            got_space,
            reference,
            query,
            got_chain,
            costs,
            is_infix,
            DEFAULT_MAX_GAP_WFA,
            max_cost,
            Ties.KSW2,
            True,
            HISTORY_LIMIT,
            False,
        )
        var o_space = SearchSpace()
        o_space.seeded.pred = o_pred.copy()
        var o_chain = _merge_chain(anchors, o_space.seeded, o_last)
        var o_aln = _emit_seeded_body(
            o_space,
            reference,
            query,
            o_chain,
            costs,
            is_infix,
            DEFAULT_MAX_GAP_WFA,
            max_cost,
            Ties.KSW2,
            True,
            HISTORY_LIMIT,
            False,
        )
        assert_equal(Bool(got_aln), Bool(o_aln), String(label, " alignment presence"))
        if Bool(got_aln) and Bool(o_aln):
            var g = got_aln.value().copy()
            var o = o_aln.value().copy()
            assert_equal(g.cost, o.cost, String(label, " cigar cost"))
            assert_equal(g.reference_start, o.reference_start, String(label, " ref_start"))
            assert_equal(g.reference_end, o.reference_end, String(label, " ref_end"))
            assert_equal(g.query_start, o.query_start, String(label, " qry_start"))
            assert_equal(g.query_end, o.query_end, String(label, " qry_end"))
            assert_equal(g.cigar, o.cigar, String(label, " cigar"))
            _verify_cigar(reference, query, g.reference_start, g.reference_end, g.cigar)


def _copy_slice(mut dst: List[UInt8], dst_off: Int, src: Span[UInt8, _], src_off: Int, length: Int):
    for k in range(length):
        dst[dst_off + k] = src[src_off + k]


def _make_seqs_for_anchors(
    rlen: Int, qlen: Int, anchors: List[_Anchor], seed: UInt64
) -> Tuple[List[UInt8], List[UInt8]]:
    """Builds `(reference, query)` bytes where non-overlapping anchor slices are exact matches."""
    var ref_seq = _pseudo_dna(rlen, seed)
    var qry_seq = _pseudo_dna(qlen, seed ^ 0xA5A5A5A5)
    for a in anchors:
        _copy_slice(qry_seq, a.q, Span(ref_seq), a.r, a.span)
    return (ref_seq^, qry_seq^)


def test_fenwick_chain_matches_naive_oracle() raises:
    """Bit-for-bit oracle parity for `_fenwick_chain` covering collinear chains, overlapping minimizers,
    SV jumps with diagonal drift, exact `f_cand == cand1` ties (global and infix), `is_infix` + `max_cost`
    pruning, boundary `f_cand == ai.span`, and final CIGAR parity."""
    var edit = Costs.edit()
    var affine = Costs.affine(4, 6, 2)
    var two_piece = Costs.two_piece(4, 2, 2, 6, 1)

    # 1. Collinear chain spanning > 2 * _CHAIN_WINDOW anchors (tests both local window and Fenwick updates).
    var col_anchors = List[_Anchor]()
    for i in range(150):
        col_anchors.append(_Anchor(i * 10, i * 10, 8))
    var col_seqs = _make_seqs_for_anchors(1600, 1600, col_anchors, 1101)
    _assert_chain_matches_oracle(
        col_anchors, edit, False, -1, "collinear_global_edit", Span(col_seqs[0]), Span(col_seqs[1]), True
    )
    _assert_chain_matches_oracle(
        col_anchors, affine, True, -1, "collinear_infix_affine", Span(col_seqs[0]), Span(col_seqs[1]), True
    )
    _assert_chain_matches_oracle(
        col_anchors, two_piece, False, -1, "collinear_global_twopiece", Span(col_seqs[0]), Span(col_seqs[1]), True
    )

    # 2. Overlapping minimizers on same and nearby diagonals (tests overlap step trimming & _merge_chain).
    var ov_anchors = List[_Anchor]()
    for i in range(100):
        var r = i * 6
        var q = i * 6 + (i % 3) - 1
        if q < 0:
            q = 0
        ov_anchors.append(_Anchor(r, q, 19))
    var ov_rlen = 700
    var ov_ref = _pseudo_dna(ov_rlen, 1202)
    var ov_qry = ov_ref.copy()
    ov_qry[50] = _other_base(ov_qry[50])
    ov_qry[320] = _other_base(ov_qry[320])
    var ov_verified = List[_Anchor]()
    for a in ov_anchors:
        var ok = True
        for k in range(a.span):
            if ov_ref[a.r + k] != ov_qry[a.q + k]:
                ok = False
                break
        if ok:
            ov_verified.append(a)
    assert_true(len(ov_verified) > 20, "expected overlapping verified anchors")
    _assert_chain_matches_oracle(ov_verified, affine, False, -1, "overlapping_global", Span(ov_ref), Span(ov_qry), True)
    _assert_chain_matches_oracle(ov_verified, affine, True, -1, "overlapping_infix", Span(ov_ref), Span(ov_qry), True)

    # 3. SV jumps with diagonal drift beyond _CHAIN_WINDOW (both insertion and deletion jumps).
    var sv_anchors = List[_Anchor]()
    for i in range(20):
        sv_anchors.append(_Anchor(i * 25, i * 25, 20))
    # Off-diagonal distractors with q >= B[0].q (1100) so B[0] must jump back to A[19] via Fenwick.
    for i in range(_CHAIN_WINDOW + 10):
        sv_anchors.append(_Anchor(520 + i * 8, 1_150 + (i % 5) * 3, 2))
    for i in range(10):
        sv_anchors.append(_Anchor(2_600 + i * 30, 1_100 + i * 30, 20))
    for i in range(10):
        sv_anchors.append(_Anchor(3_000 + i * 30, 2_400 + i * 30, 20))
    var sv_seqs = _make_seqs_for_anchors(3_500, 3_000, sv_anchors, 1303)
    var sv_g_space = SearchSpace()
    var sv_g_last = _fenwick_chain(sv_anchors, affine, False, -1, sv_g_space.seeded)
    assert_true(sv_g_last == len(sv_anchors) - 1, "SV chain should reach final segment")
    var saw_sv_jump = False
    for i in range(len(sv_anchors)):
        var p = sv_g_space.seeded.pred[i]
        if p >= 0 and i - p > _CHAIN_WINDOW:
            saw_sv_jump = True
    assert_true(saw_sv_jump, "expected at least one Fenwick jump beyond _CHAIN_WINDOW")
    _assert_chain_matches_oracle(
        sv_anchors, affine, False, -1, "sv_drift_global", Span(sv_seqs[0]), Span(sv_seqs[1]), True
    )
    _assert_chain_matches_oracle(
        sv_anchors, affine, True, -1, "sv_drift_infix", Span(sv_seqs[0]), Span(sv_seqs[1]), True
    )

    # 4. Exact `f_cand == cand1` local-vs-Fenwick score tie (BOTH global and infix!).
    # Global:
    #   Anchor 0: (0, 0, 200)   -> dp[0] = 200
    #   Anchor 1: (200, 0, 145) -> aj.q >= ai.q rejects 0, dp[1] = 145
    #   Anchor 2: (350, 250, 80):
    #     Fenwick from 0: f_dr=150, f_dq=50, f_ddiff=100, f_pen=64 -> 200+80-64 = 216
    #     Local from 1:   dr=150, dq=250, ddiff=100, base_pen=9   -> 145+80-9  = 216
    var tie_global = List[_Anchor]()
    tie_global.append(_Anchor(0, 0, 200))
    tie_global.append(_Anchor(200, 0, 145))
    tie_global.append(_Anchor(350, 250, 80))
    var g_f_cand = 200 + 80 - (_SV_JUMP_PENALTY + abs(150 - 50) // 1024)
    var g_cand1 = _local_cand(tie_global[1], tie_global[2], 145, 350 - 250, edit, False, -1)
    assert_equal(g_f_cand, g_cand1, "global tie fixture must satisfy f_cand == cand1")
    assert_true(g_cand1 > tie_global[2].span, "global tie fixture must satisfy cand1 > ai.span")
    var tg_ref = _pseudo_dna(500, 1404)
    _copy_slice(tg_ref, 200, Span(tg_ref.copy()), 0, 145)
    var tg_qry = _pseudo_dna(400, 1405)
    _copy_slice(tg_qry, 0, Span(tg_ref), 0, 200)
    _copy_slice(tg_qry, 250, Span(tg_ref), 350, 80)
    var tg_space = SearchSpace()
    var tg_last = _fenwick_chain(tie_global, edit, False, -1, tg_space.seeded)
    assert_equal(tg_space.seeded.pred[2], 0, "global f_cand == cand1 must select Fenwick predecessor 0")
    assert_equal(tg_last, 2)
    _assert_chain_matches_oracle(tie_global, edit, False, -1, "tie_f_eq_cand1_global", Span(tg_ref), Span(tg_qry), True)

    # Infix (f_ddiff = 256 so infix penalty 64 + 256//256 = 65 differs from global 64):
    #   Anchor 0: (0, 0, 200)   -> dp[0] = 200
    #   Anchor 1: (200, 0, 141) -> dp[1] = 141
    #   Anchor 2: (506, 250, 80):
    #     Fenwick from 0: f_dr=306, f_dq=50, f_ddiff=256, f_pen=65 -> 200+80-65 = 215
    #     Local from 1:   dr=306, dq=250, ddiff=56, pen=6         -> 141+80-6  = 215
    var tie_infix = List[_Anchor]()
    tie_infix.append(_Anchor(0, 0, 200))
    tie_infix.append(_Anchor(200, 0, 141))
    tie_infix.append(_Anchor(506, 250, 80))
    var i_f_cand = 200 + 80 - (_SV_JUMP_PENALTY + abs(306 - 50) // 256)
    var i_cand1 = _local_cand(tie_infix[1], tie_infix[2], 141, 506 - 250, edit, True, -1)
    assert_equal(i_f_cand, i_cand1, "infix tie fixture must satisfy f_cand == cand1")
    assert_true(i_cand1 > tie_infix[2].span, "infix tie fixture must satisfy cand1 > ai.span")
    var ti_ref = _pseudo_dna(650, 1406)
    _copy_slice(ti_ref, 200, Span(ti_ref.copy()), 0, 141)
    var ti_qry = _pseudo_dna(400, 1407)
    _copy_slice(ti_qry, 0, Span(ti_ref), 0, 200)
    _copy_slice(ti_qry, 250, Span(ti_ref), 506, 80)
    var ti_space = SearchSpace()
    var ti_last = _fenwick_chain(tie_infix, edit, True, -1, ti_space.seeded)
    assert_equal(ti_space.seeded.pred[2], 0, "infix f_cand == cand1 must select Fenwick predecessor 0")
    assert_equal(ti_last, 2)
    _assert_chain_matches_oracle(tie_infix, edit, True, -1, "tie_f_eq_cand1_infix", Span(ti_ref), Span(ti_qry), True)

    # 5. Boundary `f_cand == ai.span` (both via `need_fenwick == False` skip AND via drift inside `_fenwick_query`).
    # Place `_CHAIN_WINDOW` off-diagonal distractors (with q > target.q) so anchor 0 is only reachable via Fenwick.
    var bnd_skip = List[_Anchor]()
    bnd_skip.append(_Anchor(0, 0, _SV_JUMP_PENALTY))
    for i in range(_CHAIN_WINDOW):
        bnd_skip.append(_Anchor(70 + i, 500 + i, 1))
    var bnd_target = len(bnd_skip)
    bnd_skip.append(_Anchor(200, 200, 50))
    var bnd_skip_seqs = _make_seqs_for_anchors(300, 600, bnd_skip, 1501)
    var bs_space = SearchSpace()
    _ = _fenwick_chain(bnd_skip, edit, False, -1, bs_space.seeded)
    assert_equal(bs_space.seeded.pred[bnd_target], -1, "f_cand == ai.span must NOT beat fresh anchor (-1)")
    assert_equal(bs_space.seeded.dp[bnd_target], 50)
    _assert_chain_matches_oracle(
        bnd_skip,
        edit,
        False,
        -1,
        "boundary_f_eq_span_skip",
        Span(bnd_skip_seqs[0]),
        Span(bnd_skip_seqs[1]),
        False,
    )

    # f_sc = _SV_JUMP_PENALTY + 1 -> f_cand == ai.span + 1 MUST beat -1.
    var bnd_plus1 = List[_Anchor]()
    bnd_plus1.append(_Anchor(0, 0, _SV_JUMP_PENALTY + 1))
    for i in range(_CHAIN_WINDOW):
        bnd_plus1.append(_Anchor(70 + i, 500 + i, 1))
    bnd_plus1.append(_Anchor(200, 200, 50))
    var bp_space = SearchSpace()
    _ = _fenwick_chain(bnd_plus1, edit, False, -1, bp_space.seeded)
    assert_equal(bp_space.seeded.pred[bnd_target], 0, "f_cand == ai.span + 1 must select Fenwick predecessor 0")
    assert_equal(bp_space.seeded.dp[bnd_target], 51)
    _assert_chain_matches_oracle(bnd_plus1, edit, False, -1, "boundary_f_eq_span_plus1")

    # Drift-reduced boundary: f_ub > ai.span (so _fenwick_query executes), drift drops f_cand to exact ai.span.
    # For anchor 0 (end r=65, q=65) -> target (456, 200, span=50): f_dr=391, f_dq=135, f_ddiff=256 -> f_pen=65.
    var bnd_drift = List[_Anchor]()
    bnd_drift.append(_Anchor(0, 0, _SV_JUMP_PENALTY + 1))
    for i in range(_CHAIN_WINDOW):
        bnd_drift.append(_Anchor(70 + i, 500 + i, 1))
    bnd_drift.append(_Anchor(456, 200, 50))
    var bd_space = SearchSpace()
    _ = _fenwick_chain(bnd_drift, edit, True, -1, bd_space.seeded)
    assert_equal(bd_space.seeded.pred[bnd_target], -1, "drift-reduced f_cand == ai.span must NOT beat -1")
    assert_equal(bd_space.seeded.dp[bnd_target], 50)
    _assert_chain_matches_oracle(bnd_drift, edit, True, -1, "boundary_f_eq_span_drift_infix")

    # 6. `is_infix` + `max_cost` pruning (compare pruned infix vs unpruned global on identical anchors).
    var prune_anchors = List[_Anchor]()
    prune_anchors.append(_Anchor(0, 0, 120))
    for i in range(_CHAIN_WINDOW + 4):
        prune_anchors.append(_Anchor(140 + i * 6, 140 + i * 6, 1))
    prune_anchors.append(_Anchor(1_100, 600, 40))
    var pr_seqs = _make_seqs_for_anchors(1_200, 700, prune_anchors, 1601)
    var pr_infix = SearchSpace()
    var pr_global = SearchSpace()
    var last_idx = len(prune_anchors) - 1
    _ = _fenwick_chain(prune_anchors, edit, True, 50, pr_infix.seeded)
    _ = _fenwick_chain(prune_anchors, edit, False, 50, pr_global.seeded)
    assert_equal(pr_infix.seeded.pred[last_idx], -1, "infix max_cost must prune high-drift Fenwick jump")
    assert_true(pr_global.seeded.pred[last_idx] >= 0, "global mode must NOT apply infix max_cost pruning")
    _assert_chain_matches_oracle(
        prune_anchors, edit, True, 50, "prune_infix_max50", Span(pr_seqs[0]), Span(pr_seqs[1]), False
    )
    _assert_chain_matches_oracle(
        prune_anchors, edit, False, 50, "prune_global_max50", Span(pr_seqs[0]), Span(pr_seqs[1]), True
    )
    _assert_chain_matches_oracle(prune_anchors, affine, True, 100, "prune_infix_affine_max100")
    _assert_chain_matches_oracle(prune_anchors, affine, True, 1200, "prune_infix_affine_max1200")

    # 7. Deterministic pseudo-random stress corpus across densities, overlaps, SV jumps, modes, costs, max_cost.
    var rng = UInt64(0xCAFEBABE12345678)
    var cost_list: List[Costs] = [edit, affine, two_piece]
    var max_costs: List[Int] = [-1, 20, 80, 300]
    for trial in range(24):
        rng = rng * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        var n_a = 1 + Int((rng >> 32) % 130)
        var raw = List[_Anchor](capacity=n_a)
        var r_cur = 0
        var q_cur = 0
        for _ in range(n_a):
            rng = rng * UInt64(6364136223846793005) + UInt64(1442695040888963407)
            var step_r = Int((rng >> 20) % 40)
            var step_q = Int((rng >> 28) % 40)
            var span_v = 1 + Int((rng >> 36) % 90)
            if (rng & 7) == 0:
                step_r += Int((rng >> 44) % 400)
            if (rng & 15) == 0:
                step_q += Int((rng >> 50) % 400)
            r_cur += step_r
            q_cur += step_q
            raw.append(_Anchor(r_cur, q_cur, span_v))
        var anchors = List[_Anchor](capacity=len(raw))
        for a in raw:
            if len(anchors) > 0 and anchors[len(anchors) - 1].r == a.r and anchors[len(anchors) - 1].q == a.q:
                if a.span > anchors[len(anchors) - 1].span:
                    anchors[len(anchors) - 1] = a
                continue
            anchors.append(a)
        var c = cost_list[trial % len(cost_list)]
        var is_inf = (trial & 1) == 1
        var mc = max_costs[trial % len(max_costs)]
        _assert_chain_matches_oracle(
            anchors,
            c,
            is_inf,
            mc,
            String("rand_trial_", trial),
            require_no_internal_tie=False,
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
