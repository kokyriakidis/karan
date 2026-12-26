"""Tests of `karan.ksw2` against minimap2 2.31's own `ksw_extd2_sse`.

`tests/data/ksw2_cases.txt` holds 600 cases (`tests/ksw2_oracle/gen.py 600 11 1,2,5,17,40,100,250`: random pairs
with homopolymers, short tandem repeats, substitutions, indels and wildcards, every flag the port takes, bands,
Z-drops, end bonuses, minimap2's ava-ont and asm5 scores), and `tests/data/ksw2_expected.txt` what the C gave for
each (`tests/ksw2_oracle/oracle.c`, built against minimap2's `ksw2_extd2_sse.c` and `kalloc.c`): every field of
`ksw_extz_t` and the CIGAR. The port must give them byte for byte with KSW2's sixteen-lane vectors, and with
sixty-four lanes wherever the band holds the whole matrix."""

from std.testing import assert_equal, assert_false, assert_true, TestSuite

from std.random import random_ui64, seed

from karan.ksw2 import (
    KSW_CIGAR_DEL,
    KSW_CIGAR_INS,
    KSW_CIGAR_MATCH,
    KSW_EZ_APPROX_DROP,
    KSW_EZ_APPROX_MAX,
    KSW_EZ_EXTZ_ONLY,
    KSW_EZ_GENERIC_SC,
    KSW_EZ_REV_CIGAR,
    KSW_EZ_RIGHT,
    KSW_EZ_SCORE_ONLY,
    KswBuffers,
    KswResult,
    ksw_extd2,
)
from karan.ksw2_lanes import LaneBuffers, ksw_lanes, scores_fit, touches_band
from std.sys import has_accelerator
from karan.ksw2_gpu import GpuSegment, collect, submit, GPU_MAX_BAND, LanesGpu, ksw_lanes_gpu


def _code(c: UInt8) -> UInt8:
    if c == UInt8(ord("A")):
        return 0
    if c == UInt8(ord("C")):
        return 1
    if c == UInt8(ord("G")):
        return 2
    if c == UInt8(ord("T")):
        return 3
    return 4


def _line[L: Int, W: Int = L](entry: String, mut buf: KswBuffers, mut ez: KswResult) raises -> String:
    """One case through the port, printed as the oracle prints it."""
    var f = entry.split(" ")
    var t = List[UInt8]()
    for c in String(f[11]).as_bytes():
        t.append(_code(c))
    var q = List[UInt8]()
    for c in String(f[12]).as_bytes():
        q.append(_code(c))
    var a = Int(f[8])
    var b = Int(f[9])
    var ambi = Int(f[10])
    var mat = List[Int8]()
    for i in range(5):
        for j in range(5):
            mat.append(Int8(-ambi) if i == 4 or j == 4 else (Int8(a) if i == j else Int8(-b)))
    ksw_extd2[L, W](
        Span(q),
        Span(t),
        5,
        Span(mat),
        Int(f[4]),
        Int(f[5]),
        Int(f[6]),
        Int(f[7]),
        Int(f[1]),
        Int(f[2]),
        Int(f[3]),
        Int(f[0]),
        buf,
        ez,
    )
    var out = String(ez.score, " ", ez.max, " ", ez.max_q, " ", ez.max_t, " ", ez.mqe, " ", ez.mqe_t, " ")
    out += String(ez.mte, " ", ez.mte_q, " ", Int(ez.zdropped), " ", Int(ez.reach_end), " ", len(ez.cigar), " ")
    var ops = "MIDN"
    for c in ez.cigar:
        out += String(Int(c >> 4))
        out += String(ops[byte=Int(c & 0xF)])
    return out


def _cases(name: String = "ksw2") raises -> Tuple[List[String], List[String]]:
    var cases = List[String]()
    for line in open(String("tests/data/", name, "_cases.txt"), "r").read().splitlines():
        if line.byte_length() > 0:
            cases.append(String(line))
    var expected = List[String]()
    for line in open(String("tests/data/", name, "_expected.txt"), "r").read().splitlines():
        if line.byte_length() > 0:
            expected.append(String(line))
    return (cases^, expected^)


def test_swapped_gap_pieces_match_ksw2() raises:
    """Gap pieces given with the cheaper second (`q2 + e2 < q + e`), which KSW2 swaps after it has set `qe` from
    the pieces as given: 120 such cases (`tests/data/ksw2_swapped_*`, from `gen.py 400 23` with the pieces swapped,
    run through the C oracle), byte for byte at every width."""
    var data = _cases("ksw2_swapped")
    var cases = data[0].copy()
    var expected = data[1].copy()
    assert_equal(len(cases), len(expected))
    var buf = KswBuffers()
    var ez = KswResult()
    for i in range(len(cases)):
        assert_equal(_line[16](cases[i], buf, ez), expected[i], String("case ", i, ": ", cases[i]))
        assert_equal(_line[16, 64](cases[i], buf, ez), expected[i], String("case ", i, " at 64: ", cases[i]))


def test_sixteen_lanes_match_ksw2() raises:
    var data = _cases()
    var cases = data[0].copy()
    var expected = data[1].copy()
    assert_equal(len(cases), 600)
    assert_equal(len(cases), len(expected))
    var buf = KswBuffers()
    var ez = KswResult()
    for i in range(len(cases)):
        assert_equal(_line[16](cases[i], buf, ez), expected[i], String("case ", i, ": ", cases[i]))


def test_sixteen_lane_results_at_any_width() raises:
    """KSW2's sixteen-lane results computed 32 or 64 cells an instruction: the same, banded or not."""
    var data = _cases()
    var cases = data[0].copy()
    var expected = data[1].copy()
    var buf = KswBuffers()
    var ez = KswResult()
    for i in range(len(cases)):
        assert_equal(_line[16, 32](cases[i], buf, ez), expected[i], String("case ", i, " at 32: ", cases[i]))
        assert_equal(_line[16, 64](cases[i], buf, ez), expected[i], String("case ", i, " at 64: ", cases[i]))


def test_wide_vectors_match_ksw2_unbanded() raises:
    """Past a band's edge the cells a vector holds depend on its width; with no band, every width agrees."""
    var data = _cases()
    var cases = data[0].copy()
    var expected = data[1].copy()
    var buf = KswBuffers()
    var ez = KswResult()
    var checked = 0
    for i in range(len(cases)):
        if String(cases[i].split(" ")[1]) != "-1":
            continue
        assert_equal(_line[32](cases[i], buf, ez), expected[i], String("case ", i))
        assert_equal(_line[64](cases[i], buf, ez), expected[i], String("case ", i))
        checked += 1
    assert_true(checked > 100)


def _draw(n: Int) -> Int:
    return Int(random_ui64(0, UInt64(n - 1)))


def _piece(n: Int, rate: Int) -> Tuple[List[UInt8], List[UInt8]]:
    """A target with homopolymers and short repeats, and a query from it at `rate` edits per thousand."""
    var t = List[UInt8]()
    while len(t) < n:
        var r = _draw(100)
        if r < 15:
            var c = UInt8(_draw(4))
            for _ in range(2 + _draw(8)):
                t.append(c)
        elif r < 22:
            var unit = List[UInt8]()
            for _ in range(2 + _draw(4)):
                unit.append(UInt8(_draw(4)))
            for _ in range(2 + _draw(5)):
                for u in unit:
                    t.append(u)
        else:
            t.append(UInt8(_draw(4)))
    var q = List[UInt8]()
    for c in t:
        var x = _draw(1000)
        if x < rate // 3:
            q.append(UInt8(_draw(4)))
        elif x < 2 * rate // 3:
            pass
        elif x < rate:
            q.append(c)
            q.append(UInt8(_draw(4)))
        else:
            q.append(c)
    if len(q) == 0:
        q.append(0)
    return (t^, q^)


def test_lane_bands_are_their_own() raises:
    """A batch of pairs each in its own band (`bands`) gives every pair the CIGAR it gets alone in that band:
    a pair's alignment does not depend on the pairs it is batched with."""
    seed(9)
    var lanes = LaneBuffers[32]()
    var alone = LaneBuffers[32]()
    var cigars = List[List[UInt32]]()
    var single = List[List[UInt32]]()
    for _ in range(16):
        var ts = List[List[UInt8]]()
        var qs = List[List[UInt8]]()
        for _ in range(32):
            var p = _piece(20 + _draw(600), [0, 20, 40, 80][_draw(4)])
            ts.append(p[0].copy())
            qs.append(p[1].copy())
        var tp = List[ImmPointer[UInt8, ImmUntrackedOrigin]]()
        var qp = List[ImmPointer[UInt8, ImmUntrackedOrigin]]()
        var tn = List[Int]()
        var qn = List[Int]()
        var bands = List[Int]()
        var w = 0
        for k in range(32):
            tp.append(ts[k].unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]())
            qp.append(qs[k].unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]())
            tn.append(len(ts[k]))
            qn.append(len(qs[k]))
            # Bands from tight to loose, some narrower than the pair's length difference.
            var band = max(1, abs(len(ts[k]) - len(qs[k])) + [-4, 0, 8, 32][_draw(4)])
            bands.append(band)
            w = max(w, band)
        ksw_lanes[32](tp, tn, qp, qn, 2, 4, 1, 4, 2, 24, 1, w, lanes, cigars, bands)
        for k in range(32):
            var one_t: List[ImmPointer[UInt8, ImmUntrackedOrigin]] = [tp[k]]
            var one_q: List[ImmPointer[UInt8, ImmUntrackedOrigin]] = [qp[k]]
            var one_tn: List[Int] = [tn[k]]
            var one_qn: List[Int] = [qn[k]]
            ksw_lanes[32](one_t, one_tn, one_q, one_qn, 2, 4, 1, 4, 2, 24, 1, bands[k], alone, single)
            assert_true(cigars[k] == single[0], String("pair ", k, " band ", bands[k], " of batch band ", w))
        _ = len(ts)
        _ = len(qs)


def test_gpu_matches_lanes() raises:
    """`ksw_lanes_gpu` gives every pair the CIGAR `ksw_lanes` gives it alone in its band: pieces of every length up to
    600 and bands from tight (narrower than the length difference) to loose, in one call of 512 pairs."""
    comptime if has_accelerator():
        seed(23)
        var gpu = LanesGpu()
        var alone = LaneBuffers[32]()
        var single = List[List[UInt32]]()
        var ts = List[List[UInt8]]()
        var qs = List[List[UInt8]]()
        var tp = List[ImmPointer[UInt8, ImmUntrackedOrigin]]()
        var qp = List[ImmPointer[UInt8, ImmUntrackedOrigin]]()
        var tn = List[Int]()
        var qn = List[Int]()
        var bands = List[Int]()
        for _ in range(512):
            var p = _piece(1 + _draw(600), [0, 20, 40, 80][_draw(4)])
            ts.append(p[0].copy())
            qs.append(p[1].copy())
        for k in range(512):
            tp.append(ts[k].unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]())
            qp.append(qs[k].unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]())
            tn.append(len(ts[k]))
            qn.append(len(qs[k]))
            var band = max(1, abs(len(ts[k]) - len(qs[k])) + [-4, 0, 8, 32][_draw(4)])
            bands.append(min(band, GPU_MAX_BAND // 2))
        var got = List[List[UInt32]]()
        var got32 = List[List[UInt32]]()
        ksw_lanes_gpu(gpu, Span(tp), Span(tn), Span(qp), Span(qn), Span(bands), 2, 4, 1, 4, 2, 24, 1, got32)
        # Room for few runs a pair, on fresh buffers: with two, most pairs walk back again straight into the compact
        # CIGARs and some find them full; with one, they fill at once and the rest are launched again.
        var tight = List[List[UInt32]]()
        var tighter = List[List[UInt32]]()
        var fresh = LanesGpu()
        fresh.run_room = 2
        ksw_lanes_gpu(fresh, Span(tp), Span(tn), Span(qp), Span(qn), Span(bands), 2, 4, 1, 4, 2, 24, 1, tight)
        var fresher = LanesGpu()
        fresher.run_room = 1
        ksw_lanes_gpu(fresher, Span(tp), Span(tn), Span(qp), Span(qn), Span(bands), 2, 4, 1, 4, 2, 24, 1, tighter)
        gpu.half = True
        ksw_lanes_gpu(gpu, Span(tp), Span(tn), Span(qp), Span(qn), Span(bands), 2, 4, 1, 4, 2, 24, 1, got)
        for k in range(512):
            assert_true(got32[k] == got[k], String("pair ", k, ": the fp16 and 32-bit kernels differ"))
            assert_true(got32[k] == tight[k], String("pair ", k, ": walked back again, its CIGAR differs"))
            assert_true(got32[k] == tighter[k], String("pair ", k, ": launched again with room, its CIGAR differs"))
            var one_t: List[ImmPointer[UInt8, ImmUntrackedOrigin]] = [tp[k]]
            var one_q: List[ImmPointer[UInt8, ImmUntrackedOrigin]] = [qp[k]]
            var one_tn: List[Int] = [tn[k]]
            var one_qn: List[Int] = [qn[k]]
            ksw_lanes[32](one_t, one_tn, one_q, one_qn, 2, 4, 1, 4, 2, 24, 1, bands[k], alone, single)
            assert_true(got[k] == single[0], String("pair ", k, " ", tn[k], " x ", qn[k], " band ", bands[k]))
        _ = len(ts)
        _ = len(qs)


def test_lanes_match_ksw2() raises:
    """`ksw_lanes` against `ksw_extd2` on 512 random pieces in batches of 32: identical with a band holding the
    whole matrix, and in a band of the batch's length difference plus 32 wherever the path stays clear of it."""
    seed(5)
    var mat = List[Int8]()
    for i in range(5):
        for j in range(5):
            mat.append(Int8(-1) if i == 4 or j == 4 else (Int8(2) if i == j else Int8(-4)))
    var single = KswBuffers()
    var ez = KswResult()
    var lanes = LaneBuffers[32]()
    var cigars = List[List[UInt32]]()
    var clear = 0
    for _ in range(16):
        var ts = List[List[UInt8]]()
        var qs = List[List[UInt8]]()
        for _ in range(32):
            var p = _piece(20 + _draw(600), [0, 20, 40, 80][_draw(4)])
            ts.append(p[0].copy())
            qs.append(p[1].copy())
        var tp = List[ImmPointer[UInt8, ImmUntrackedOrigin]]()
        var qp = List[ImmPointer[UInt8, ImmUntrackedOrigin]]()
        var tn = List[Int]()
        var qn = List[Int]()
        var widest = 0
        var w = 0
        for k in range(32):
            tp.append(ts[k].unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]())
            qp.append(qs[k].unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]())
            tn.append(len(ts[k]))
            qn.append(len(qs[k]))
            widest = max(widest, max(len(ts[k]), len(qs[k])))
            w = max(w, abs(len(ts[k]) - len(qs[k])) + 32)
        var want = List[List[UInt32]]()
        for k in range(32):
            ksw_extd2[64](
                Span(qs[k]), Span(ts[k]), 5, Span(mat), 4, 2, 24, 1, -1, -1, -1, KSW_EZ_APPROX_MAX, single, ez
            )
            want.append(ez.cigar.copy())
        ksw_lanes[32](tp, tn, qp, qn, 2, 4, 1, 4, 2, 24, 1, widest + 1, lanes, cigars)
        for k in range(32):
            if cigars[k] != want[k]:
                var a = String()
                for c in want[k]:
                    a += String(Int(c >> 4), "MIDN"[byte=Int(c & 0xF)])
                var b = String()
                for c in cigars[k]:
                    b += String(Int(c >> 4), "MIDN"[byte=Int(c & 0xF)])
                var tt = String()
                for c in ts[k]:
                    tt += "ACGTN"[byte=Int(c)]
                var qq = String()
                for c in qs[k]:
                    qq += "ACGTN"[byte=Int(c)]
                assert_true(False, String("unbanded piece ", k, " t ", tt, " q ", qq, " ksw2 ", a, " lanes ", b))
        ksw_lanes[32](tp, tn, qp, qn, 2, 4, 1, 4, 2, 24, 1, w, lanes, cigars)
        for k in range(32):
            if not touches_band(cigars[k], w, 8):
                clear += 1
                if cigars[k] != want[k]:
                    var a = String()
                    for c in want[k]:
                        a += String(Int(c >> 4), "MIDN"[byte=Int(c & 0xF)])
                    var b = String()
                    for c in cigars[k]:
                        b += String(Int(c >> 4), "MIDN"[byte=Int(c & 0xF)])
                    assert_true(
                        False,
                        String(
                            "banded piece ",
                            k,
                            " w ",
                            w,
                            " tlen ",
                            len(ts[k]),
                            " qlen ",
                            len(qs[k]),
                            " ksw2 ",
                            a,
                            " lanes ",
                            b,
                        ),
                    )
        # The kernel reads the letters through untracked pointers: keep them alive past it.
        _ = len(ts)
        _ = len(qs)
    assert_true(clear > 400)


def _codes(text: String) -> List[UInt8]:
    """Letters as KSW2's codes, `N` the wildcard 4."""
    var out = List[UInt8]()
    for c in text.as_bytes():
        var code = UInt8(4)
        if c == UInt8(ord("A")):
            code = 0
        elif c == UInt8(ord("C")):
            code = 1
        elif c == UInt8(ord("G")):
            code = 2
        elif c == UInt8(ord("T")):
            code = 3
        out.append(code)
    return out^


def test_lanes_wildcard_scored_zero() raises:
    """A wildcard scored zero scores `-e2` in KSW2, and so in the lanes: the pair that once aligned as `34M`."""
    var t = _codes("GCCCCCCCTTTAGGNAAAAAAAAAAAAAAAAAAA")
    var q = _codes("GCCCCCCCTTTGAGGNAAAAAAAAAAAAAAAAAA")
    var mat = List[Int8]()
    for i in range(5):
        for j in range(5):
            mat.append(Int8(0) if i == 4 or j == 4 else (Int8(2) if i == j else Int8(-4)))
    var single = KswBuffers()
    var ez = KswResult()
    ksw_extd2[64](Span(q), Span(t), 5, Span(mat), 4, 2, 24, 1, -1, -1, -1, KSW_EZ_APPROX_MAX, single, ez)
    var tp: List[ImmPointer[UInt8, ImmUntrackedOrigin]] = [
        t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
    ]
    var qp: List[ImmPointer[UInt8, ImmUntrackedOrigin]] = [
        q.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
    ]
    var tn: List[Int] = [len(t)]
    var qn: List[Int] = [len(q)]
    var lanes = LaneBuffers[32]()
    var cigars = List[List[UInt32]]()
    ksw_lanes[32](tp, tn, qp, qn, 2, 4, 0, 4, 2, 24, 1, len(t) + 1, lanes, cigars)
    assert_true(cigars[0] == ez.cigar)
    _ = len(t)
    _ = len(q)


def test_scores_fit() raises:
    """Sixteen bits hold a 6 kbp pair at minimap2's map-hifi scores in a narrow band, not at asm5's."""
    assert_true(scores_fit(6000, 6000, 32, 1, 4, 1, 6, 2, 26, 1))
    assert_false(scores_fit(5900, 5900, 8, 1, 19, 1, 39, 3, 81, 1))


def test_gpu_half_kernel_divergent_and_dropped_segments() raises:
    """`_half_kernel` with `-inf` sentinel matches CPU `ksw_lanes` on divergent stretches (no sentinel drift),
    falls back cleanly when penalties exceed fp16 exact integer range, and `submit` keeps copies safe even if
    the caller drops `segments` immediately."""
    # The kernel compiles only for a GPU target: guarded whole, as an early return still compiles the rest.
    comptime if has_accelerator():
        seed(99)
        var targets = List[List[UInt8]]()
        var queries = List[List[UInt8]]()
        var bands = List[Int]()
        for trial in range(40):
            var n = 200 + (trial % 5) * 180
            var m = n + (trial % 7) - 3
            var t = List[UInt8](capacity=n)
            var q = List[UInt8](capacity=m)
            for _ in range(n):
                t.append(UInt8(random_ui64(0, 3)))
            # High divergence so scores drop deeply negative across many re-centrings.
            for _ in range(m):
                q.append(UInt8(random_ui64(0, 3)))
            targets.append(t^)
            queries.append(q^)
            bands.append(32 + (trial % 4) * 24)
        var tp = List[ImmPointer[UInt8, ImmUntrackedOrigin]]()
        var qp = List[ImmPointer[UInt8, ImmUntrackedOrigin]]()
        var tn = List[Int]()
        var qn = List[Int]()
        for i in range(len(targets)):
            tp.append(targets[i].unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]())
            qp.append(queries[i].unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]())
            tn.append(len(targets[i]))
            qn.append(len(queries[i]))
        var gpu = LanesGpu()
        gpu.half = True
        # Submit from a temporary segments list and immediately drop it before collect().
        var tmp_segs = List[GpuSegment]()
        tmp_segs.append(GpuSegment())
        for i in range(len(targets)):
            tmp_segs[0].add(tp[i], tn[i], qp[i], qn[i], bands[i])
        submit(gpu, Span(tmp_segs), 2, 4, 1, 4, 2, 24, 1)
        tmp_segs.clear()
        var gpu_cigars = List[List[UInt32]]()
        collect(gpu, gpu_cigars)
        var cpu_buf = LaneBuffers[16]()
        var cpu_cigars = List[List[UInt32]]()
        for start in range(0, len(targets), 16):
            var stop = min(start + 16, len(targets))
            var max_w = 0
            var sub_tp = List[ImmPointer[UInt8, ImmUntrackedOrigin]]()
            var sub_qp = List[ImmPointer[UInt8, ImmUntrackedOrigin]]()
            var sub_tn = List[Int]()
            var sub_qn = List[Int]()
            var sub_w = List[Int]()
            for i in range(start, stop):
                sub_tp.append(tp[i])
                sub_qp.append(qp[i])
                sub_tn.append(tn[i])
                sub_qn.append(qn[i])
                sub_w.append(bands[i])
                max_w = max(max_w, bands[i])
            ksw_lanes[16](sub_tp, sub_tn, sub_qp, sub_qn, 2, 4, 1, 4, 2, 24, 1, max_w, cpu_buf, cpu_cigars, sub_w)
            for i in range(stop - start):
                assert_true(gpu_cigars[start + i] == cpu_cigars[i])
        # High-penalty batch exceeding fp16 exact integer range still matches CPU via automatic fallback.
        var hi_cigars = List[List[UInt32]]()
        var short_tp: List[ImmPointer[UInt8, ImmUntrackedOrigin]] = [tp[0]]
        var short_qp: List[ImmPointer[UInt8, ImmUntrackedOrigin]] = [qp[0]]
        var short_tn: List[Int] = [min(tn[0], 64)]
        var short_qn: List[Int] = [min(qn[0], 64)]
        var short_w: List[Int] = [64]
        ksw_lanes_gpu(
            gpu,
            Span(short_tp),
            Span(short_tn),
            Span(short_qp),
            Span(short_qn),
            Span(short_w),
            20,
            40,
            10,
            40,
            20,
            240,
            10,
            hi_cigars,
        )
        var hi_cpu = List[List[UInt32]]()
        ksw_lanes[16](short_tp, short_tn, short_qp, short_qn, 20, 40, 10, 40, 20, 240, 10, 64, cpu_buf, hi_cpu, short_w)
        assert_true(hi_cigars[0] == hi_cpu[0])
        _ = targets^
        _ = queries^


def _assert_same_ez(got: KswResult, want: KswResult, label: String) raises:
    assert_equal(got.score, want.score, String(label, " score"))
    assert_equal(got.max, want.max, String(label, " max"))
    assert_equal(got.max_q, want.max_q, String(label, " max_q"))
    assert_equal(got.max_t, want.max_t, String(label, " max_t"))
    assert_equal(got.mte, want.mte, String(label, " mte"))
    assert_equal(got.mte_q, want.mte_q, String(label, " mte_q"))
    assert_equal(got.mqe, want.mqe, String(label, " mqe"))
    assert_equal(got.mqe_t, want.mqe_t, String(label, " mqe_t"))
    assert_equal(got.zdropped, want.zdropped, String(label, " zdropped"))
    assert_equal(got.reach_end, want.reach_end, String(label, " reach_end"))
    assert_equal(len(got.cigar), len(want.cigar), String(label, " cigar_len"))
    for i in range(len(want.cigar)):
        assert_equal(got.cigar[i], want.cigar[i], String(label, " cigar[", i, "]"))


def _make_ksw_seq(length: Int, seed_val: UInt64, wildcard_every: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=length)
    var x = seed_val
    var i = 0
    while len(out) < length:
        x = x * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        if wildcard_every > 0 and i > 0 and i % wildcard_every == 0:
            out.append(UInt8(4))
        elif ((x >> 40) & 7) == 0:
            var c = UInt8((x >> 33) & 3)
            var run = 1 + Int((x >> 29) & 3)
            for _ in range(run):
                if len(out) < length:
                    out.append(c)
        else:
            out.append(UInt8((x >> 33) & 3))
        i += 1
    return out^


def _mutate_ksw_seq(src: Span[UInt8, _], seed_val: UInt64, wildcard_every: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=len(src) + 8)
    var x = seed_val
    for i in range(len(src)):
        x = x * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        if wildcard_every > 0 and i % wildcard_every == wildcard_every - 1:
            out.append(UInt8(4))
            continue
        var r = Int((x >> 40) & 15)
        if r == 0:
            continue
        elif r == 1:
            out.append(src[i])
            out.append(UInt8((x >> 33) & 3))
        elif r <= 4:
            out.append(UInt8((x >> 33) & 3))
        else:
            out.append(src[i])
    return out^


def test_ksw_extd2_width_parity_all_flags() raises:
    """Bit-for-bit parity of `ksw_extd2[16, 16]` vs `[16, 32]` vs `[16, 64]` across all flag combinations,
    zdrops, end bonuses, narrow/wide bands, empty/1-base sequences, wildcards (4), and swapped gap pieces."""
    # Build two 5x5 matrices: uniform (match=2, mismatch=-4, ambi=-1) and non-uniform generic.
    var mat_uni = List[Int8](capacity=25)
    for i in range(5):
        for j in range(5):
            if i == 4 or j == 4:
                mat_uni.append(Int8(-1))
            elif i == j:
                mat_uni.append(Int8(2))
            else:
                mat_uni.append(Int8(-4))
    var mat_gen: List[Int8] = [
        3,
        -2,
        -1,
        -4,
        -1,
        -2,
        4,
        -3,
        -1,
        -2,
        -1,
        -3,
        3,
        -2,
        -1,
        -4,
        -1,
        -2,
        5,
        -2,
        -1,
        -2,
        -1,
        -2,
        -1,
    ]

    # Build representative sequence pairs covering empty, 1-base, medium, wide, homopolymers, and wildcards (4).
    var qs = List[List[UInt8]]()
    var ts = List[List[UInt8]]()
    # 0: empty / empty
    qs.append(List[UInt8]())
    ts.append(List[UInt8]())
    # 1: empty / non-empty
    qs.append(List[UInt8]())
    ts.append(_make_ksw_seq(7, 101, 3))
    # 2: non-empty / empty
    qs.append(_make_ksw_seq(7, 102, 3))
    ts.append(List[UInt8]())
    # 3: 1-base match
    var one_a: List[UInt8] = [UInt8(0)]
    qs.append(one_a.copy())
    ts.append(one_a.copy())
    # 4: 1-base wildcard vs base
    var one_n: List[UInt8] = [UInt8(4)]
    qs.append(one_n.copy())
    ts.append(one_a.copy())
    # 5: 1-base vs multi-base with wildcard
    var one_c: List[UInt8] = [UInt8(1)]
    qs.append(one_c.copy())
    ts.append(_make_ksw_seq(19, 103, 5))
    # 6: medium with wildcards and repeats (19 x 23)
    var t6 = _make_ksw_seq(23, 104, 6)
    var q6 = _mutate_ksw_seq(Span(t6), 105, 7)
    qs.append(q6^)
    ts.append(t6^)
    # 7: crosses 32/64 lane boundaries with wildcards (53 x 49)
    var t7 = _make_ksw_seq(49, 106, 9)
    var q7 = _mutate_ksw_seq(Span(t7), 107, 11)
    qs.append(q7^)
    ts.append(t7^)
    # 8: wide multi-block pair with wildcards and homopolymers
    var t8 = _make_ksw_seq(137, 108, 13)
    var q8 = _mutate_ksw_seq(Span(t8), 109, 17)
    qs.append(q8^)
    ts.append(t8^)

    var score_flags: List[Int] = [0, KSW_EZ_SCORE_ONLY]
    var right_flags: List[Int] = [0, KSW_EZ_RIGHT]
    var approx_flags: List[Int] = [0, KSW_EZ_APPROX_MAX]
    var generic_flags: List[Int] = [0, KSW_EZ_GENERIC_SC]
    var extra_flags: List[Int] = [0, KSW_EZ_EXTZ_ONLY, KSW_EZ_APPROX_DROP, KSW_EZ_REV_CIGAR]
    var bands: List[Int] = [4, 24, -1]
    var zdrops: List[Int] = [-1, 15]
    var bonuses: List[Int] = [0, 7]

    var b16 = KswBuffers()
    var b32 = KswBuffers()
    var b64 = KswBuffers()
    var e16 = KswResult()
    var e32 = KswResult()
    var e64 = KswResult()
    var checked = 0

    # Full Cartesian product over all flags, bands, zdrops, end_bonuses on all sequence pairs.
    for p in range(len(qs)):
        for sf in score_flags:
            for rf in right_flags:
                for af in approx_flags:
                    for gf in generic_flags:
                        var mat_span = Span(mat_gen) if gf != 0 else Span(mat_uni)
                        for xf in extra_flags:
                            var flag = sf | rf | af | gf | xf
                            # For the largest pair, test a full flag grid on zdrop in {-1, 15} and bonus=7,
                            # plus narrow/wide bands on core flags to keep runtime snappy.
                            var is_big = p == 8
                            for w in bands:
                                if is_big and xf != 0 and w == 24:
                                    continue
                                for zd in zdrops:
                                    for eb in bonuses:
                                        if is_big and xf != 0 and eb == 0:
                                            continue
                                        var qgap = 4
                                        var egap = 2
                                        var q2gap = 24
                                        var e2gap = 1
                                        if (p + checked) % 5 == 0:
                                            # Also exercise swapped gap pieces (q2 + e2 < q + e).
                                            qgap = 6
                                            egap = 1
                                            q2gap = 2
                                            e2gap = 2
                                        ksw_extd2[16, 16](
                                            Span(qs[p]),
                                            Span(ts[p]),
                                            5,
                                            mat_span,
                                            qgap,
                                            egap,
                                            q2gap,
                                            e2gap,
                                            w,
                                            zd,
                                            eb,
                                            flag,
                                            b16,
                                            e16,
                                        )
                                        ksw_extd2[16, 32](
                                            Span(qs[p]),
                                            Span(ts[p]),
                                            5,
                                            mat_span,
                                            qgap,
                                            egap,
                                            q2gap,
                                            e2gap,
                                            w,
                                            zd,
                                            eb,
                                            flag,
                                            b32,
                                            e32,
                                        )
                                        ksw_extd2[16, 64](
                                            Span(qs[p]),
                                            Span(ts[p]),
                                            5,
                                            mat_span,
                                            qgap,
                                            egap,
                                            q2gap,
                                            e2gap,
                                            w,
                                            zd,
                                            eb,
                                            flag,
                                            b64,
                                            e64,
                                        )
                                        var lbl = String("p=", p, " f=", flag, " w=", w, " z=", zd, " eb=", eb)
                                        _assert_same_ez(e32, e16, String(lbl, " [16,32]"))
                                        _assert_same_ez(e64, e16, String(lbl, " [16,64]"))
                                        checked += 1

    assert_true(checked > 4000, String("expected extensive parity checks, got ", checked))


def _recompute_ksw_score(
    q: Span[UInt8, _],
    t: Span[UInt8, _],
    mat: Span[Int8, _],
    qgap: Int,
    egap: Int,
    q2gap: Int,
    e2gap: Int,
    cigar: List[UInt32],
    is_rev: Bool,
) raises -> Tuple[Int, Int, Int]:
    """Verifies CIGAR structural invariants (no zero-length ops, adjacent ops strictly differ)
    and returns `(score, consumed_q, consumed_t)`."""
    var n = len(cigar)
    var score = 0
    var qi = 0
    var ti = 0
    var prev_op = -1
    for step in range(n):
        var raw = cigar[n - 1 - step] if is_rev else cigar[step]
        var op = Int(raw & 0xF)
        var length = Int(raw >> 4)
        assert_true(length > 0, String("zero-length CIGAR op at step ", step))
        assert_true(op != prev_op, String("unmerged adjacent CIGAR op ", op, " at step ", step))
        assert_true(
            op == KSW_CIGAR_MATCH or op == KSW_CIGAR_INS or op == KSW_CIGAR_DEL,
            String("unexpected CIGAR op ", op),
        )
        prev_op = op
        if op == KSW_CIGAR_MATCH:
            for k in range(length):
                score += Int(mat[Int(t[ti + k]) * 5 + Int(q[qi + k])])
            qi += length
            ti += length
        elif op == KSW_CIGAR_INS:
            score -= min(qgap + length * egap, q2gap + length * e2gap)
            qi += length
        else:
            score -= min(qgap + length * egap, q2gap + length * e2gap)
            ti += length
    return (score, qi, ti)


def _check_ksw_backtrack_case(
    q: Span[UInt8, _],
    t: Span[UInt8, _],
    mat: Span[Int8, _],
    qgap: Int,
    egap: Int,
    q2gap: Int,
    e2gap: Int,
    flag: Int,
    mut b16: KswBuffers,
    mut b32: KswBuffers,
    mut b64: KswBuffers,
    mut e16: KswResult,
    mut e32: KswResult,
    mut e64: KswResult,
    mut escore: KswResult,
    label: String,
) raises:
    ksw_extd2[16, 16](q, t, 5, mat, qgap, egap, q2gap, e2gap, -1, -1, 0, flag, b16, e16)
    ksw_extd2[16, 32](q, t, 5, mat, qgap, egap, q2gap, e2gap, -1, -1, 0, flag, b32, e32)
    ksw_extd2[16, 64](q, t, 5, mat, qgap, egap, q2gap, e2gap, -1, -1, 0, flag, b64, e64)
    _assert_same_ez(e32, e16, String(label, " [16,32]"))
    _assert_same_ez(e64, e16, String(label, " [16,64]"))

    # SCORE_ONLY must match score/ext fields and produce an empty CIGAR.
    ksw_extd2[16, 64](q, t, 5, mat, qgap, egap, q2gap, e2gap, -1, -1, 0, flag | KSW_EZ_SCORE_ONLY, b64, escore)
    assert_equal(len(escore.cigar), 0, String(label, " SCORE_ONLY cigar must be empty"))
    assert_equal(escore.score, e16.score, String(label, " SCORE_ONLY score"))
    assert_equal(escore.max, e16.max, String(label, " SCORE_ONLY max"))
    assert_equal(escore.max_q, e16.max_q, String(label, " SCORE_ONLY max_q"))
    assert_equal(escore.max_t, e16.max_t, String(label, " SCORE_ONLY max_t"))
    assert_equal(escore.mqe, e16.mqe, String(label, " SCORE_ONLY mqe"))
    assert_equal(escore.mqe_t, e16.mqe_t, String(label, " SCORE_ONLY mqe_t"))
    assert_equal(escore.mte, e16.mte, String(label, " SCORE_ONLY mte"))
    assert_equal(escore.mte_q, e16.mte_q, String(label, " SCORE_ONLY mte_q"))
    assert_equal(escore.zdropped, e16.zdropped, String(label, " SCORE_ONLY zdropped"))
    assert_equal(escore.reach_end, e16.reach_end, String(label, " SCORE_ONLY reach_end"))

    var is_rev = (flag & KSW_EZ_REV_CIGAR) != 0
    if len(q) == 0 or len(t) == 0:
        assert_equal(len(e16.cigar), 0, String(label, " empty-side cigar"))
        return

    var recomputed = _recompute_ksw_score(q, t, mat, qgap, egap, q2gap, e2gap, e16.cigar, is_rev)
    assert_equal(recomputed[1], len(q), String(label, " consumed query length"))
    assert_equal(recomputed[2], len(t), String(label, " consumed target length"))
    # Minimap2 computes `qe = q_in + e_in` before swapping pieces and subtracts `qe` at H[0],
    # shifting scores by `-(q_in + e_in - (q2_in + e2_in))` when piece 1 has a larger first step.
    var qe_shift = max((qgap + egap) - (q2gap + e2gap), 0)
    assert_equal(recomputed[0] - qe_shift, e16.score, String(label, " recomputed score != ez.score"))


def test_ksw_extd2_backtrack_edge_cases() raises:
    """Torture tests the register-accumulated `_backtrack` across empty sequences, single bases,
    alternating M/I/D, long homopolymer/match runs, trailing deletions/insertions,
    `KSW_EZ_REV_CIGAR`, `KSW_EZ_RIGHT`, and `KSW_EZ_SCORE_ONLY` with exact CIGAR merging and
    score recomputation."""
    var mat = List[Int8](capacity=25)
    for i in range(5):
        for j in range(5):
            if i == 4 or j == 4:
                mat.append(Int8(-1))
            elif i == j:
                mat.append(Int8(2))
            else:
                mat.append(Int8(-4))
    var mat_span = Span(mat)

    var qs = List[List[UInt8]]()
    var ts = List[List[UInt8]]()
    var names = List[String]()

    # 1. Empty query and/or empty target.
    qs.append(List[UInt8]())
    ts.append(List[UInt8]())
    names.append("empty_empty")

    for ln in [1, 7, 17, 40]:
        var seq = List[UInt8](capacity=ln)
        for i in range(ln):
            seq.append(UInt8(i % 4))
        qs.append(List[UInt8]())
        ts.append(seq.copy())
        names.append(String("empty_q_len", ln))
        qs.append(seq.copy())
        ts.append(List[UInt8]())
        names.append(String("empty_t_len", ln))

    # 2. Single-base match, mismatch, wildcard.
    qs.append([UInt8(0)])
    ts.append([UInt8(0)])
    names.append("single_match")
    qs.append([UInt8(0)])
    ts.append([UInt8(2)])
    names.append("single_mismatch")
    qs.append([UInt8(4)])
    ts.append([UInt8(1)])
    names.append("single_wildcard")

    # 3. Alternating M/I/D patterns (multiple explicit state switches).
    var alt_t: List[UInt8] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
    var alt_q: List[UInt8] = [0, 3, 1, 2, 3, 1, 2, 3, 2, 0, 1, 3, 0, 1, 2, 0, 3]
    qs.append(alt_q^)
    ts.append(alt_t^)
    names.append("alternating_mid_short")

    # Constructed M-I-M-D-M-I-D pattern with strong anchors.
    var alt2_q = List[UInt8]()
    var alt2_t = List[UInt8]()
    for rep in range(5):
        # 4M
        for k in range(4):
            var b = UInt8((rep + k) % 4)
            alt2_q.append(b)
            alt2_t.append(b)
        # 2I (query only)
        alt2_q.append(UInt8(rep % 4))
        alt2_q.append(UInt8((rep + 1) % 4))
        # 3M
        for k in range(3):
            var b = UInt8((rep + k + 2) % 4)
            alt2_q.append(b)
            alt2_t.append(b)
        # 2D (target only)
        alt2_t.append(UInt8((rep + 2) % 4))
        alt2_t.append(UInt8((rep + 3) % 4))
    qs.append(alt2_q^)
    ts.append(alt2_t^)
    names.append("alternating_mid_blocks")

    # 4. Long homopolymer & long exact match runs (register-accumulated cur_len).
    for ln in [64, 150, 300]:
        var homo = List[UInt8](length=ln, fill=UInt8(0))
        qs.append(homo.copy())
        ts.append(homo^)
        names.append(String("long_homo_", ln))

        var match_seq = List[UInt8](capacity=ln)
        for i in range(ln):
            match_seq.append(UInt8((i * 3 + (i // 7)) % 4))
        qs.append(match_seq.copy())
        ts.append(match_seq^)
        names.append(String("long_match_", ln))

    # 5. Trailing deletions (both leading in fwd / trailing in traceback AND trailing in fwd).
    var core = List[UInt8](capacity=40)
    for i in range(40):
        core.append(UInt8((i * 3 + 1) % 4))
    var t_lead_del = List[UInt8]()
    for i in range(18):
        t_lead_del.append(UInt8((i + 2) % 4))
    for i in range(len(core)):
        t_lead_del.append(core[i])
    qs.append(core.copy())
    ts.append(t_lead_del^)
    names.append("leading_del_trailing_tb")

    var t_trail_del = core.copy()
    for i in range(18):
        t_trail_del.append(UInt8((i + 1) % 4))
    qs.append(core.copy())
    ts.append(t_trail_del^)
    names.append("trailing_del")

    # Both leading and trailing deletions with an internal insertion.
    var t_both_del = List[UInt8]()
    for i in range(12):
        t_both_del.append(UInt8(i % 4))
    for i in range(20):
        t_both_del.append(core[i])
    for i in range(20, 40):
        t_both_del.append(core[i])
    for i in range(12):
        t_both_del.append(UInt8((i + 3) % 4))
    var q_mid_ins = List[UInt8]()
    for i in range(20):
        q_mid_ins.append(core[i])
    q_mid_ins.append(UInt8(0))
    q_mid_ins.append(UInt8(0))
    q_mid_ins.append(UInt8(0))
    for i in range(20, 40):
        q_mid_ins.append(core[i])
    qs.append(q_mid_ins^)
    ts.append(t_both_del^)
    names.append("both_ends_del_mid_ins")

    # 6. Trailing insertions (both leading in fwd / trailing in traceback AND trailing in fwd).
    var q_lead_ins = List[UInt8]()
    for i in range(18):
        q_lead_ins.append(UInt8((i + 2) % 4))
    for i in range(len(core)):
        q_lead_ins.append(core[i])
    qs.append(q_lead_ins^)
    ts.append(core.copy())
    names.append("leading_ins_trailing_tb")

    var q_trail_ins = core.copy()
    for i in range(18):
        q_trail_ins.append(UInt8((i + 1) % 4))
    qs.append(q_trail_ins^)
    ts.append(core.copy())
    names.append("trailing_ins")

    # 7. Pure long gap runs with single anchor mismatches/matches (forces i>=0 or j>=0 tail merge).
    var homo_a10 = List[UInt8](length=10, fill=UInt8(0))
    var homo_a50 = List[UInt8](length=50, fill=UInt8(0))
    qs.append(homo_a10.copy())
    ts.append(homo_a50.copy())
    names.append("homo_del_tail")
    qs.append(homo_a50^)
    ts.append(homo_a10^)
    names.append("homo_ins_tail")

    var b16 = KswBuffers()
    var b32 = KswBuffers()
    var b64 = KswBuffers()
    var e16 = KswResult()
    var e32 = KswResult()
    var e64 = KswResult()
    var escore = KswResult()
    var erev = KswResult()

    var flags = [0, KSW_EZ_RIGHT, KSW_EZ_REV_CIGAR, KSW_EZ_RIGHT | KSW_EZ_REV_CIGAR]
    var gap_configs = [
        (4, 2, 4, 2),
        (4, 2, 24, 1),
        (24, 1, 4, 2),
    ]

    var checked = 0
    for c_idx in range(len(gap_configs)):
        var gc = gap_configs[c_idx]
        for p in range(len(qs)):
            for f in flags:
                var lbl = String(names[p], " c=", c_idx, " f=", f)
                _check_ksw_backtrack_case(
                    Span(qs[p]),
                    Span(ts[p]),
                    mat_span,
                    gc[0],
                    gc[1],
                    gc[2],
                    gc[3],
                    f,
                    b16,
                    b32,
                    b64,
                    e16,
                    e32,
                    e64,
                    escore,
                    lbl,
                )
                # Explicit REV_CIGAR reversal parity check against forward CIGAR.
                if (f & KSW_EZ_REV_CIGAR) == 0:
                    ksw_extd2[16, 16](
                        Span(qs[p]),
                        Span(ts[p]),
                        5,
                        mat_span,
                        gc[0],
                        gc[1],
                        gc[2],
                        gc[3],
                        -1,
                        -1,
                        0,
                        f | KSW_EZ_REV_CIGAR,
                        b16,
                        erev,
                    )
                    assert_equal(erev.score, e16.score, String(lbl, " REV_CIGAR score"))
                    assert_equal(len(erev.cigar), len(e16.cigar), String(lbl, " REV_CIGAR len"))
                    for k in range(len(e16.cigar)):
                        assert_equal(
                            erev.cigar[k],
                            e16.cigar[len(e16.cigar) - 1 - k],
                            String(lbl, " REV_CIGAR[", k, "]"),
                        )
                checked += 1

    # Also verify a banded EXTZ_ONLY case with right/rev/score_only keeps CIGAR invariants.
    var ext_q = List[UInt8](capacity=60)
    var ext_t = List[UInt8](capacity=60)
    for i in range(60):
        ext_t.append(UInt8((i * 3) % 4))
        if i < 35:
            ext_q.append(UInt8((i * 3) % 4))
        else:
            ext_q.append(UInt8(((i * 3) + 2) % 4))
    for f in flags:
        var ef = f | KSW_EZ_EXTZ_ONLY
        ksw_extd2[16, 16](Span(ext_q), Span(ext_t), 5, mat_span, 4, 2, 24, 1, 20, 40, 0, ef, b16, e16)
        ksw_extd2[16, 64](Span(ext_q), Span(ext_t), 5, mat_span, 4, 2, 24, 1, 20, 40, 0, ef, b64, e64)
        _assert_same_ez(e64, e16, String("extz_only f=", f))
        ksw_extd2[16, 64](
            Span(ext_q), Span(ext_t), 5, mat_span, 4, 2, 24, 1, 20, 40, 0, ef | KSW_EZ_SCORE_ONLY, b64, escore
        )
        assert_equal(len(escore.cigar), 0, "extz SCORE_ONLY empty cigar")
        assert_equal(escore.max, e16.max, "extz SCORE_ONLY max")
        assert_equal(escore.zdropped, e16.zdropped, "extz SCORE_ONLY zdropped")
        var r = _recompute_ksw_score(
            Span(ext_q), Span(ext_t), mat_span, 4, 2, 24, 1, e16.cigar, (f & KSW_EZ_REV_CIGAR) != 0
        )
        assert_equal(r[0], e16.max, String("extz recomputed score == max f=", f))
        checked += 1

    assert_true(checked > 250, String("expected >250 backtrack checks, got ", checked))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
