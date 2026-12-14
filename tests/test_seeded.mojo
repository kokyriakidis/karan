"""Tests and megabase benchmark for karan.Aligner.align_seeded (Mode.GLOBAL and Mode.INFIX)."""

from std.testing import TestSuite, assert_equal, assert_false, assert_true
from std.time import perf_counter_ns

from karan import Aligner, Costs, Mode, Seed, Ties
from karan.cigar import cigar_runs


def _verify_cigar(
    reference: Span[UInt8, _],
    query: Span[UInt8, _],
    ref_start: Int,
    ref_end: Int,
    cigar: String,
) raises:
    var parsed = cigar_runs(cigar)
    var r = ref_start
    var q = 0
    for i in range(len(parsed[0])):
        var op = parsed[0][i]
        var n = parsed[1][i]
        assert_true(n > 0)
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


def _pseudo_dna(n: Int, seed: UInt64) -> List[UInt8]:
    var out = List[UInt8](capacity=n)
    var bases = "ACGT".as_bytes()
    var x = seed
    for _ in range(n):
        x = x * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        out.append(bases[Int((x >> 33) & 3)])
    return out^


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
    # Mutate 5 bases inside query (including near ends)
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
