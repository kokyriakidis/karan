# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the
# MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Tests of `karan.ksw2` against minimap2 2.31's own `ksw_extd2_sse`.

`tests/data/ksw2_cases.txt` holds 600 cases (`tests/ksw2_oracle/gen.py 600 11 1,2,5,17,40,100,250`: random pairs
with homopolymers, short tandem repeats, substitutions, indels and wildcards, every flag the port takes, bands,
Z-drops, end bonuses, minimap2's ava-ont and asm5 scores), and `tests/data/ksw2_expected.txt` what the C gave for
each (`tests/ksw2_oracle/oracle.c`, built against minimap2's `ksw2_extd2_sse.c` and `kalloc.c`): every field of
`ksw_extz_t` and the CIGAR. The port must give them byte for byte with KSW2's sixteen-lane vectors, and with
sixty-four lanes wherever the band holds the whole matrix."""

from std.testing import assert_equal, assert_false, assert_true, TestSuite

from std.random import random_ui64, seed

from karan.ksw2 import KSW_EZ_APPROX_MAX, KswBuffers, KswResult, ksw_extd2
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
