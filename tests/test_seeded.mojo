"""Tests and megabase benchmark for karan.Aligner.align_seeded (Mode.GLOBAL and Mode.INFIX)."""

from std.testing import TestSuite, assert_equal, assert_false, assert_true
from std.time import perf_counter_ns

from karan import Aligner, Band, Costs, ErrorKind, Mode, Seed, Ties, align
from karan.cigar import cigar_runs, run_letter, run_length
from karan.errors import AlignmentError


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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
