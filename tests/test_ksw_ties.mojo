"""Tests of `karan.ksw_ties`: KSW2's rule for equal alignments over karan's costs.

Over minimap2's scores turned to costs (a substitution `2 (a + b)`, a gap `2 q + (2 e + a) k`), the alignment it
writes must be `ksw_extd2`'s, itself minimap2's C byte for byte (see `test_ksw2.mojo`), whatever path guides it."""

from std.random import random_ui64, seed
from std.testing import assert_equal, assert_true, TestSuite

from karan import Aligner, Alignment, Band, Costs, ErrorKind, Mode, Ties, align, alignments
from karan.cigar import run_length, run_letter, runs_of, text_of
from karan.common import FIRST_SENTINEL, SECOND_SENTINEL
from karan.engines import spelled_alignments_in_lanes
from karan.errors import AlignmentError
from karan import distance
from karan.lanes import (
    LaneCosts,
    StringTexts,
    TABLE_ENTRIES,
    lane_alignments,
    lane_distances,
    lane_free_alignments,
    lane_spelled_alignments,
    lane_spelled_free_alignments,
)
from karan.wavefront import KEPT_BYTES
from karan.ksw2 import KswBuffers, KswResult, ksw_extd2
from karan.ksw_ties import TieBuffers, ksw_cigar


def _draw(n: Int) -> Int:
    return Int(random_ui64(0, UInt64(n - 1)))


def _piece(n: Int, rate: Int) -> Tuple[List[UInt8], List[UInt8]]:
    """A target with homopolymers and short repeats over ACGT, and a query from it at `rate` edits per thousand."""
    var t = List[UInt8]()
    var letters = "ACGT".as_bytes()
    while len(t) < n:
        var r = _draw(100)
        if r < 15:
            var c = letters[_draw(4)]
            for _ in range(2 + _draw(8)):
                t.append(c)
        elif r < 22:
            var unit = List[UInt8]()
            for _ in range(2 + _draw(4)):
                unit.append(letters[_draw(4)])
            for _ in range(2 + _draw(5)):
                for u in unit:
                    t.append(u)
        else:
            t.append(letters[_draw(4)])
    var q = List[UInt8]()
    for c in t:
        var x = _draw(1000)
        if x < rate // 3:
            q.append(letters[_draw(4)])
        elif x < 2 * rate // 3:
            pass
        elif x < rate:
            q.append(c)
            q.append(letters[_draw(4)])
        else:
            q.append(c)
    if len(q) == 0:
        q.append(letters[0])
    return (t^, q^)


def _text(runs: List[UInt64]) -> String:
    var s = String()
    for r in runs:
        s += String(run_length(r))
        s += chr(Int(run_letter(r)))
    return s


def _codes(s: List[UInt8]) -> List[UInt8]:
    var out = List[UInt8]()
    for c in s:
        out.append(
            UInt8(0) if c
            == UInt8(ord("A")) else (
                UInt8(1) if c == UInt8(ord("C")) else (UInt8(2) if c == UInt8(ord("G")) else UInt8(3))
            )
        )
    return out^


def _ksw2(t: List[UInt8], q: List[UInt8], mut buf: KswBuffers, mut ez: KswResult) -> String:
    """`ksw_extd2`'s global alignment under minimap2's ava-ont scores, its `M` runs spelled `=` and `X`."""
    var mat = List[Int8]()
    for i in range(5):
        for j in range(5):
            mat.append(Int8(-1) if i == 4 or j == 4 else (Int8(2) if i == j else Int8(-4)))
    var tc = _codes(t)
    var qc = _codes(q)
    ksw_extd2[64](Span(qc), Span(tc), 5, Span(mat), 4, 2, 24, 1, -1, -1, -1, 0, buf, ez)
    var runs = List[UInt64]()
    var i = 0
    var j = 0
    for c in ez.cigar:
        var op = Int(c & 0xF)
        var n = Int(c >> 4)
        if op == 1:
            runs.append((UInt64(n) << 8) | UInt64(ord("I")))
            j += n
        elif op == 2:
            runs.append((UInt64(n) << 8) | UInt64(ord("D")))
            i += n
        else:
            for k in range(n):
                var letter = UInt64(ord("=")) if t[i + k] == q[j + k] else UInt64(ord("X"))
                if len(runs) > 0 and (runs[len(runs) - 1] & 0xFF) == letter:
                    runs[len(runs) - 1] += UInt64(1) << 8
                else:
                    runs.append((UInt64(1) << 8) | letter)
            i += n
            j += n
    return _text(runs)


def test_minimap2_scores_give_ksw2s_alignment() raises:
    """Over minimap2's ava-ont scores as costs, guided by karan's own alignment: 600 random pairs, every one
    as KSW2 writes it."""
    seed(17)
    var costs = Costs.two_piece(12, 8, 6, 48, 4)
    var buf = TieBuffers()
    var kb = KswBuffers()
    var ez = KswResult()
    for k in range(600):
        var p = _piece(1 + _draw(500), [0, 20, 40, 80, 200][_draw(5)])
        var t = p[0].copy()
        var q = p[1].copy()
        var guide = align(String(unsafe_from_utf8=t), String(unsafe_from_utf8=q), costs, Mode.GLOBAL)
        var g = runs_of(guide.cigar)
        var got = _text(ksw_cigar(Span(t), Span(q), costs, Span(g), buf))
        assert_equal(got, _ksw2(t, q, kb, ez), String("pair ", k))


def test_rule_under_unit_costs() raises:
    """KSW2's rule under the edit distance: gaps as early as the cost allows, substitutions as late."""
    var buf = TieBuffers()
    var t = "GCTACAGTG".as_bytes()
    var q = "GCTGAGTG".as_bytes()
    # Guided by the substitution-first alignment karan's LEFT rule writes.
    var g = runs_of("3=1X1D4=")
    assert_equal(_text(ksw_cigar(t, q, Costs.edit(), Span(g), buf)), "3=1D1X4=")
    var t2 = "ACGTTTACG".as_bytes()
    var q2 = "ACGTTTTACG".as_bytes()
    var g2 = runs_of("6=1I3=")
    assert_equal(_text(ksw_cigar(t2, q2, Costs.edit(), Span(g2), buf)), "3=1I6=")


def test_api_ties_ksw2() raises:
    """`align` with `Ties.KSW2`: the same cost as `LEFT`, KSW2's CIGAR, in a global, an infix and an extension."""
    var left = align("GCTACAGTG", "GCTGAGTG", Costs.edit(), Mode.GLOBAL, ties=Ties.LEFT)
    var ksw = align("GCTACAGTG", "GCTGAGTG", Costs.edit(), Mode.GLOBAL, ties=Ties.KSW2)
    assert_equal(left.cigar, "3=1X1D4=")
    assert_equal(ksw.cigar, "3=1D1X4=")
    assert_equal(ksw.cost, left.cost)
    var infix = align("TTTTGCTACAGTGTTTT", "GCTGAGTG", Costs.edit(), Mode.INFIX, ties=Ties.KSW2)
    assert_equal(infix.cigar, "3=1D1X4=")
    assert_equal(infix.reference_start, 4)
    var costs = Costs.two_piece(4, 4, 2, 24, 1)
    var ext = align("GCTACAGTGACGTTGCA", "GCTGAGTGACGTTGCA", costs, Mode.extension(2), ties=Ties.KSW2)
    var ext_left = align("GCTACAGTGACGTTGCA", "GCTGAGTGACGTTGCA", costs, Mode.extension(2), ties=Ties.LEFT)
    assert_equal(ext.score, ext_left.score)
    assert_equal(ext.cigar, "3=1D1X12=")


def test_edit_engine_walks_ksw2() raises:
    """At unit costs the edit engine walks KSW2's rule itself, through its fronts or about a band's path: the
    whole matrix's alignment, globally and in an infix's span, as text and as runs, for 900 pairs from identical
    to unrelated, short to 1.5 kbp."""
    seed(53)
    var buf = TieBuffers()
    var aligner = Aligner()
    var letters = "ACGT".as_bytes()
    for k in range(900):
        var t: List[UInt8]
        var q: List[UInt8]
        if k % 9 == 8:
            # Unrelated: the searches give up and a band settles it.
            t = List[UInt8]()
            q = List[UInt8]()
            for _ in range(200 + _draw(1300)):
                t.append(letters[_draw(4)])
            for _ in range(200 + _draw(1300)):
                q.append(letters[_draw(4)])
        else:
            var p = _piece(1 + _draw(1500), [0, 5, 20, 60, 150, 300, 450][_draw(7)])
            t = p[0].copy()
            q = p[1].copy()
        var got = align(String(unsafe_from_utf8=t), String(unsafe_from_utf8=q), Costs.edit(), Mode.GLOBAL)
        var g = runs_of(got.cigar)
        var whole = _text(ksw_cigar(Span(t), Span(q), Costs.edit(), Span(g), buf, by_rows=True))
        assert_equal(got.cigar, whole, String("pair ", k))
        var as_runs = aligner.align(Span(t), Span(q), Costs.edit(), Mode.GLOBAL, runs=True)
        assert_equal(_text(as_runs.runs), whole, String("runs, pair ", k))
        if k % 5 == 0 and len(q) > 0:
            var host = List[UInt8]()
            for _ in range(_draw(50)):
                host.append(letters[_draw(4)])
            for c in t:
                host.append(c)
            for _ in range(_draw(50)):
                host.append(letters[_draw(4)])
            var infix = align(String(unsafe_from_utf8=host), String(unsafe_from_utf8=q), Costs.edit(), Mode.INFIX)
            var span = Span(host)[infix.reference_start : infix.reference_end]
            var gi = runs_of(infix.cigar)
            var wi = _text(ksw_cigar(span, Span(q), Costs.edit(), Span(gi), buf, by_rows=True))
            assert_equal(infix.cigar, wi, String("infix, pair ", k))


def test_wavefront_walks_ksw2() raises:
    """At gap-affine costs the wavefront walks KSW2's rule itself through its kept fronts, one search alone or
    two grown on: the whole matrix's alignment, for 600 pairs to 900 bp at affine, two-piece and linear costs,
    deletions priced apart too; and under a memory cap far below its fronts and the cells to write again, the
    same cost by another rule."""
    seed(61)
    var models = List[Costs]()
    models.append(Costs.affine(4, 6, 2))
    models.append(Costs.two_piece(4, 4, 2, 24, 1))
    models.append(Costs.two_piece(12, 8, 6, 48, 4))
    models.append(Costs.linear(3, 2))
    models.append(Costs.affine(4, 6, 2).with_deletions(5, 1))
    models.append(Costs.two_piece(4, 4, 2, 24, 1).with_deletions(3, 3, 20, 1))
    var buf = TieBuffers()
    for k in range(600):
        var p = _piece(1 + _draw(900), [0, 10, 40, 100, 200, 350][_draw(6)])
        var tb = p[0].copy()
        var qb = p[1].copy()
        var t = String(unsafe_from_utf8=tb)
        var q = String(unsafe_from_utf8=qb)
        var costs = models[k % len(models)]
        var got = align(t, q, costs, Mode.GLOBAL)
        var g = runs_of(got.cigar)
        var whole = _text(ksw_cigar(Span(tb), Span(qb), costs, Span(g), buf, by_rows=True))
        assert_equal(got.cigar, whole, String("pair ", k, " model ", k % len(models)))
        if k % 10 == 0:
            # Split for a cap far below its fronts, and too small for the cells written again: the same cost,
            # by another rule, as `max_memory` allows.
            var split = align(t, q, costs, Mode.GLOBAL, max_memory=4096)
            assert_equal(split.cost, got.cost, String("split cost, pair ", k))


def test_bounded_sweep_gives_the_whole_matrixs_alignment() raises:
    """Swept only where an alignment no costlier than the guide can pass, KSW2's rule gives the alignment every
    cell gives: 1,500 random pairs with repeats, from identical to unrelated, at unit, linear, affine and
    two-piece costs, deletions priced apart too, guided by either of karan's other rules or, a looser bound, by
    the guide's gaps placed apart."""
    seed(29)
    var models = List[Costs]()
    models.append(Costs.edit())
    models.append(Costs.linear(3, 2))
    models.append(Costs.affine(4, 6, 2))
    models.append(Costs.two_piece(4, 4, 2, 24, 1))
    models.append(Costs.two_piece(12, 8, 6, 48, 4))
    models.append(Costs.affine(4, 6, 2).with_deletions(5, 1))
    var buf = TieBuffers()
    for k in range(1500):
        var p = _piece(1 + _draw(700), [0, 20, 60, 150, 300, 450, 700][_draw(7)])
        var t = p[0].copy()
        var q = p[1].copy()
        var costs = models[k % len(models)]
        var guide = align(
            String(unsafe_from_utf8=t),
            String(unsafe_from_utf8=q),
            costs,
            Mode.GLOBAL,
            ties=Ties.RIGHT if k % 2 == 0 else Ties.LEFT,
        )
        var g = runs_of(guide.cigar)
        if k % 7 == 6:
            # A costlier guide: every reference letter deleted, then every query letter inserted.
            g = List[UInt64]()
            if len(t) > 0:
                g.append((UInt64(len(t)) << 8) | UInt64(ord("D")))
            if len(q) > 0:
                g.append((UInt64(len(q)) << 8) | UInt64(ord("I")))
        var bounded = _text(ksw_cigar(Span(t), Span(q), costs, Span(g), buf))
        var whole = _text(ksw_cigar(Span(t), Span(q), costs, Span(g), buf, by_rows=True))
        assert_equal(bounded, whole, String("pair ", k, " costs model ", k % len(models)))


def test_gaps_along_the_edges() raises:
    """Alignments whose least cost runs one gap along the matrix's first row or column, then on into it, or ends
    in one: the bound counts the letters left at an extension alone, so none is cut; at every cost model."""
    var models = List[Costs]()
    models.append(Costs.edit())
    models.append(Costs.linear(3, 2))
    models.append(Costs.affine(4, 6, 2))
    models.append(Costs.two_piece(4, 4, 2, 24, 1))
    models.append(Costs.two_piece(12, 8, 6, 48, 4))
    models.append(Costs.affine(4, 6, 2).with_deletions(5, 1))
    var pairs = [
        ("A", "CCCCCA"),
        ("CCCCCA", "A"),
        ("ACGT", "TTTTTTTTTTTTTTTTACGT"),
        ("TTTTTTTTTTTTTTTTACGT", "ACGT"),
        ("ACGTTTTTTTTTTTTTTTTT", "ACG"),
        ("ACG", "ACGTTTTTTTTTTTTTTTTT"),
        ("GATTACAGATTACA", "CCCCCCCCCCCCCCCCCCCCCCCCGATTACAGATTACAGGGGGGGGGGGGGGGGGGGG"),
    ]
    var buf = TieBuffers()
    for p in pairs:
        var t = List[UInt8](p[0].as_bytes())
        var q = List[UInt8](p[1].as_bytes())
        for mi in range(len(models)):
            var costs = models[mi]
            var g = runs_of(align(p[0], p[1], costs, Mode.GLOBAL, ties=Ties.LEFT).cigar)
            var bounded = _text(ksw_cigar(Span(t), Span(q), costs, Span(g), buf))
            var whole = _text(ksw_cigar(Span(t), Span(q), costs, Span(g), buf, by_rows=True))
            assert_equal(bounded, whole, String(p[0], " ", p[1], " model ", mi))


def test_anti_diagonals_match_rows() raises:
    """Inside a caller's diagonals the bounded sweep by anti-diagonal and the row sweep of every cell write the
    same CIGAR: 1,500 random pairs at every cost model, the diagonals narrow, wide or none, guided by either other
    rule; diagonals no alignment fits give the guide back from both."""
    seed(41)
    var models = List[Costs]()
    models.append(Costs.edit())
    models.append(Costs.linear(3, 2))
    models.append(Costs.affine(4, 6, 2))
    models.append(Costs.two_piece(4, 4, 2, 24, 1))
    models.append(Costs.two_piece(12, 8, 6, 48, 4))
    models.append(Costs.affine(4, 6, 2).with_deletions(5, 1))
    var buf = TieBuffers()
    for k in range(1500):
        var p = _piece(1 + _draw(700), [0, 20, 60, 150, 300][_draw(5)])
        var t = p[0].copy()
        var q = p[1].copy()
        var costs = models[k % len(models)]
        var low = -(1 << 40)
        var high = 1 << 40
        var reach = [-1, 3, 10, 40][k % 4]
        var shift = len(t) - len(q)
        if reach >= 0:
            low = min(0, shift) - reach
            high = max(0, shift) + reach
        var guide = align(
            String(unsafe_from_utf8=t),
            String(unsafe_from_utf8=q),
            costs,
            Mode.GLOBAL,
            band=Band(low, high) if reach >= 0 else Band(),
            ties=Ties.RIGHT if k % 2 == 0 else Ties.LEFT,
        )
        var g = runs_of(guide.cigar)
        var rows = _text(ksw_cigar(Span(t), Span(q), costs, Span(g), buf, low, high, by_rows=True))
        var diagonals = _text(ksw_cigar(Span(t), Span(q), costs, Span(g), buf, low, high))
        assert_equal(diagonals, rows, String("pair ", k, " model ", k % len(models), " reach ", reach))


def _assert_same_ksw_alignment(got: Alignment, want: Alignment, label: String) raises:
    assert_equal(got.cost, want.cost, String(label, " cost"))
    assert_equal(got.reference_start, want.reference_start, String(label, " reference_start"))
    assert_equal(got.reference_end, want.reference_end, String(label, " reference_end"))
    assert_equal(got.query_start, want.query_start, String(label, " query_start"))
    assert_equal(got.query_end, want.query_end, String(label, " query_end"))
    assert_equal(got.cigar, want.cigar, String(label, " cigar"))


def _make_mismatch_pair(length: Int, mismatches: Int) -> Tuple[String, String]:
    """Equal-length ACGT pair whose unique cheapest alignment has exactly `mismatches` substitutions."""
    var r = List[UInt8](capacity=length)
    var q = List[UInt8](capacity=length)
    var tail = "GT".as_bytes()
    for i in range(length):
        if i < mismatches:
            r.append(UInt8(ord("A")))
            q.append(UInt8(ord("C")))
        else:
            var b = tail[(i - mismatches) % 2]
            r.append(b)
            q.append(b)
    return (String(unsafe_from_utf8=r), String(unsafe_from_utf8=q))


def _build_ksw2_batch_corpus() -> Tuple[List[String], List[String]]:
    """220+ diverse pairs: empty, 1-bp, homopolymers, tandem repeats, saturation-adjacent, and random."""
    var refs = List[String]()
    var qs = List[String]()

    # Empty and 1-bp edge cases.
    var edges = [
        ("", ""),
        ("A", ""),
        ("", "C"),
        ("A", "A"),
        ("A", "C"),
        ("AC", "A"),
        ("A", "AC"),
        ("ACG", ""),
        ("", "ACG"),
        ("G", "GGGGG"),
        ("GGGGG", "G"),
        ("T", "AAAAATAAAAA"),
        ("AAAAATAAAAA", "T"),
    ]
    for e in edges:
        refs.append(String(e[0]))
        qs.append(String(e[1]))

    # Homopolymers (equal, unequal, single-base edits at start/middle/end).
    var h_lens = [3, 8, 15, 29, 30, 64, 65, 90]
    for i in range(len(h_lens)):
        var n = h_lens[i]
        refs.append("A" * n)
        qs.append("A" * (n + (i % 5) - 2 if n > 2 else n))
        var m = List[UInt8](("C" * n).as_bytes())
        if i % 3 == 0:
            m[0] = UInt8(ord("G"))
        elif i % 3 == 1:
            m[n // 2] = UInt8(ord("G"))
        else:
            m[n - 1] = UInt8(ord("G"))
        refs.append("C" * n)
        qs.append(String(unsafe_from_utf8=m))

    # Tandem repeats (shifted, inserted/deleted unit, mutated unit).
    var units = ["AC", "ACG", "CGTA", "AATGC", "TTAGGG"]
    for u_idx in range(len(units)):
        var u = units[u_idx]
        for reps in [2, 4, 7, 12]:
            var base = u * reps
            refs.append(base)
            qs.append(u * (reps + 1))
            refs.append(u * (reps + 1))
            qs.append(base)
            refs.append(String(u[byte=1:], base))
            qs.append(base)
            var mut_b = List[UInt8](base.as_bytes())
            mut_b[len(mut_b) // 2] = UInt8(ord("T")) if mut_b[len(mut_b) // 2] != UInt8(ord("T")) else UInt8(ord("A"))
            refs.append(base)
            qs.append(String(unsafe_from_utf8=mut_b))

    # Exact mismatch counts spanning KSW2 uint8 saturation neighborhoods.
    var sat_mm = [60, 61, 62, 63, 64, 228, 229, 230, 231, 232, 247, 248, 249, 250, 255, 256, 260]
    for mm in sat_mm:
        var p = _make_mismatch_pair(mm + 16, mm)
        refs.append(p[0])
        qs.append(p[1])

    # Random repeat/homopolymer-rich DNA pairs across lengths 1..420 and error rates 0..35%.
    seed(2026)
    var rates = [0, 15, 40, 80, 150, 250, 350]
    while len(refs) < 224:
        var p = _piece(1 + _draw(420), rates[len(refs) % len(rates)])
        var t = p[0].copy()
        var q = p[1].copy()
        if len(refs) % 9 == 0 and len(t) > 16:
            # Pad reference for INFIX / ends_free overhang coverage.
            var host = String("TTTTTT", String(unsafe_from_utf8=t), "GGGGGG")
            refs.append(host)
            qs.append(String(unsafe_from_utf8=q))
        else:
            refs.append(String(unsafe_from_utf8=t))
            qs.append(String(unsafe_from_utf8=q))

    return (refs^, qs^)


def test_batched_ksw2_parity_torture() raises:
    """Batched `alignments(..., ties=Ties.KSW2)` matches single-pair `align(..., ties=Ties.KSW2)`
    exactly across 224 diverse pairs, 1-piece/2-piece (normal & swapped)/asymmetric costs,
    GLOBAL/INFIX/ends_free modes, and `eqx=True/False`."""
    var corpus = _build_ksw2_batch_corpus()
    ref refs = corpus[0]
    ref qs = corpus[1]
    assert_true(len(refs) >= 220, "expected 220+ torture pairs")

    var models = List[Costs]()
    var model_names = List[String]()
    models.append(Costs.edit())
    model_names.append("edit")
    models.append(Costs.affine(4, 6, 2))
    model_names.append("affine_4_6_2")
    models.append(Costs.affine(1, 6, 2))
    model_names.append("affine_1_6_2")
    models.append(Costs.two_piece(4, 4, 2, 24, 1))
    model_names.append("two_piece_norm")
    models.append(Costs.two_piece(4, 24, 1, 4, 2))
    model_names.append("two_piece_swap")
    models.append(Costs.two_piece(12, 8, 6, 48, 4))
    model_names.append("ava_ont_norm")
    models.append(Costs.two_piece(12, 48, 4, 8, 6))
    model_names.append("ava_ont_swap")
    models.append(Costs.affine(4, 6, 2).with_deletions(3, 1))
    model_names.append("asym_del_cheap")
    models.append(Costs.affine(4, 3, 1).with_deletions(9, 2))
    model_names.append("asym_del_dear")
    models.append(Costs.two_piece(4, 20, 1, 4, 2).with_deletions(3, 3, 18, 1))
    model_names.append("two_piece_asym_swap")

    var modes = List[Mode]()
    var mode_names = List[String]()
    modes.append(Mode.GLOBAL)
    mode_names.append("GLOBAL")
    modes.append(Mode.INFIX)
    mode_names.append("INFIX")
    modes.append(Mode.ends_free(reference_start=8, reference_end=8))
    mode_names.append("ends_free_ref")
    modes.append(Mode.ends_free(reference_start=12, query_end=12))
    mode_names.append("ends_free_overlap")

    var checked = 0
    for c_idx in range(len(models)):
        var costs = models[c_idx]
        for m_idx in range(len(modes)):
            var mode = modes[m_idx]
            for eqx_flag in [True, False]:
                var batch = alignments(refs, qs, costs, mode, ties=Ties.KSW2, eqx=eqx_flag, threads=1)
                assert_equal(len(batch), len(refs))
                for i in range(len(refs)):
                    var single = align(refs[i], qs[i], costs, mode, ties=Ties.KSW2, eqx=eqx_flag)
                    _assert_same_ksw_alignment(
                        batch[i],
                        single,
                        String(model_names[c_idx], " ", mode_names[m_idx], " eqx=", eqx_flag, " pair=", i),
                    )
                    checked += 1
    assert_true(checked > 10_000, "expected >10k exact parity checks")


def test_batched_ksw2_saturation_boundaries() raises:
    """Exact KSW2 uint8 saturation guard boundary checks: `cost + max_open_only == 254`,
    `== 255`, `== 256`, `> 255`, plus `max_open_only >= 254` in mixed 70-pair batches (full 64-lane
    group + tail group) for GLOBAL, INFIX, and ends_free."""
    var configs = List[Tuple[Costs, Int, String]]()
    # (costs, max_open_only, name)
    configs.append((Costs.affine(1, 6, 2), 6, "aff_1_6_2"))
    configs.append((Costs.two_piece(1, 24, 1, 4, 2), 24, "tp_swap_1_24_1_4_2"))
    configs.append((Costs.affine(1, 6, 2).with_deletions(24, 1), 24, "asym_1_6_2_del24"))
    configs.append((Costs.linear(1, 2), 0, "lin_1_2"))
    configs.append((Costs.affine(1, 254, 1), 254, "open_254"))
    configs.append((Costs.affine(1, 255, 1), 255, "open_255"))

    var modes = List[Mode]()
    modes.append(Mode.GLOBAL)
    modes.append(Mode.INFIX)
    modes.append(Mode.ends_free(reference_start=6, reference_end=6))

    for cfg in configs:
        var costs = cfg[0]
        var max_open = cfg[1]
        var name = cfg[2]
        var refs = List[String]()
        var qs = List[String]()
        var target_sums = [252, 253, 254, 255, 256, 258, 270]
        var saw_254 = False
        var saw_255 = False
        var saw_gt_255 = False
        for k in range(72):
            var s = target_sums[k % len(target_sums)]
            var mm = s - max_open
            if mm < 0:
                mm = k % 12
            if mm + max_open == 254:
                saw_254 = True
            elif mm + max_open == 255:
                saw_255 = True
            elif mm + max_open > 255:
                saw_gt_255 = True
            var p = _make_mismatch_pair(mm + 12, mm)
            if k % 5 == 0:
                refs.append(String("TTTTTT", p[0], "GGGGGG"))
                qs.append(p[1])
            else:
                refs.append(p[0])
                qs.append(p[1])
        if max_open < 254:
            assert_true(saw_254 and saw_255 and saw_gt_255, String(name, " must hit 254, 255, and >255"))

        for m_idx in range(len(modes)):
            var mode = modes[m_idx]
            for eqx_flag in [True, False]:
                var batch = alignments(refs, qs, costs, mode, ties=Ties.KSW2, eqx=eqx_flag, threads=1)
                for i in range(len(refs)):
                    var single = align(refs[i], qs[i], costs, mode, ties=Ties.KSW2, eqx=eqx_flag)
                    _assert_same_ksw_alignment(
                        batch[i],
                        single,
                        String("sat ", name, " m=", m_idx, " eqx=", eqx_flag, " pair=", i),
                    )
                if m_idx == 0 and eqx_flag and max_open < 254:
                    # Confirm exact costs for mismatch-only GLOBAL pairs (indices 1..4 avoid overhang padding).
                    var c254 = align(refs[2], qs[2], costs, Mode.GLOBAL, ties=Ties.KSW2).cost
                    var c255 = align(refs[3], qs[3], costs, Mode.GLOBAL, ties=Ties.KSW2).cost
                    var c256 = align(refs[4], qs[4], costs, Mode.GLOBAL, ties=Ties.KSW2).cost
                    assert_equal(c254 + max_open, 254, String(name, " cost+open==254"))
                    assert_equal(c255 + max_open, 255, String(name, " cost+open==255"))
                    assert_equal(c256 + max_open, 256, String(name, " cost+open==256"))


def _assert_same_full_alignment(got: Alignment, want: Alignment, label: String) raises:
    assert_equal(got.cost, want.cost, String(label, " cost"))
    assert_equal(got.score, want.score, String(label, " score"))
    assert_equal(got.reference_start, want.reference_start, String(label, " reference_start"))
    assert_equal(got.reference_end, want.reference_end, String(label, " reference_end"))
    assert_equal(got.query_start, want.query_start, String(label, " query_start"))
    assert_equal(got.query_end, want.query_end, String(label, " query_end"))
    assert_equal(got.cigar, want.cigar, String(label, " cigar"))


def _make_sso_gap_pair(long_runs: Int, total_runs: Int) -> Tuple[String, String]:
    """Builds a pair whose optimal affine(4, 6, 2) CIGAR has `total_runs` match blocks separated by 1D gaps,
    with `long_runs` of those match blocks length 10 (3 bytes) and the rest length 5 (2 bytes)."""
    var r = List[UInt8]()
    var q = List[UInt8]()
    var alphabet = "ACGT".as_bytes()
    var step = 0
    for block in range(total_runs):
        var run_len = 10 if block < long_runs else 5
        for _ in range(run_len):
            var b = alphabet[(step * 3 + block) % 4]
            r.append(b)
            q.append(b)
            step += 1
        if block + 1 < total_runs:
            # Put a base different from its neighbors so the deletion position is unambiguous.
            var prev = r[len(r) - 1]
            var del_b = UInt8(ord("A")) if prev != UInt8(ord("A")) else UInt8(ord("C"))
            r.append(del_b)
            # Ensure next block does not start with del_b.
            step += 1
    return (text_of(Span(r)), text_of(Span(q)))


def _make_sso_mm_pair(pairs_count: Int, long_tail: Bool) -> Tuple[String, String]:
    """Alternating 1X/1= mismatch-match runs with an optional 10= tail to span odd/even CIGAR lengths."""
    var r = List[UInt8]()
    var q = List[UInt8]()
    for _ in range(pairs_count):
        r.append(UInt8(ord("A")))
        q.append(UInt8(ord("C")))
        r.append(UInt8(ord("G")))
        q.append(UInt8(ord("G")))
    var tail_len = 9 if long_tail else 1
    for j in range(tail_len):
        var b = UInt8(ord("T")) if (j % 2 == 0) else UInt8(ord("G"))
        r.append(b)
        q.append(b)
    return (text_of(Span(r)), text_of(Span(q)))


def _build_fused_spelling_torture_batch() -> Tuple[List[String], List[String]]:
    """Mixed >64-pair batch: empty, SSO 20..28B boundary (both eqx=True/False), valid non-UTF-8 bytes,
    byte-saturation boundary (254/255/256/>255), and random/repeat DNA."""
    var refs = List[String]()
    var qs = List[String]()

    # Empty and tiny edge cases.
    var edges = [
        ("", ""),
        ("", "ACGT"),
        ("ACGT", ""),
        ("A", "A"),
        ("A", "C"),
        ("AC", "A"),
        ("A", "AC"),
    ]
    for e in edges:
        refs.append(String(e[0]))
        qs.append(String(e[1]))

    # Mojo 23-byte SSO boundary pairs for eqx=True (alternating 1X1=) and eqx=False (5M/10M + 1D).
    for k in range(4, 9):
        for long_tail in [False, True]:
            var p = _make_sso_mm_pair(k, long_tail)
            refs.append(p[0])
            qs.append(p[1])
    for long_runs in range(6):
        var p = _make_sso_gap_pair(long_runs, 6)
        refs.append(p[0])
        qs.append(p[1])
    for long_runs in range(5):
        var p = _make_sso_gap_pair(long_runs, 5)
        refs.append(p[0])
        qs.append(p[1])

    # Valid non-UTF-8, non-sentinel bytes (0x80, 0xB5, 0xC3, 0xFD).
    var raw_r1: List[UInt8] = [0x80, 0x41, 0xB5, 0x43, 0xC3, 0x47, 0xFD, 0x54, 0x80, 0xB5, 0x41]
    var raw_q1: List[UInt8] = [0x80, 0x43, 0xB5, 0x43, 0xFD, 0x47, 0xFD, 0x54, 0x80, 0xB5, 0x41]
    var raw_r2: List[UInt8] = [0xC3, 0xFD, 0x80, 0xB5, 0xC3, 0xFD, 0x80, 0xB5]
    var raw_q2: List[UInt8] = [0xC3, 0x80, 0xB5, 0xC3, 0xFD, 0x80, 0xB5]
    refs.append(text_of(Span(raw_r1)))
    qs.append(text_of(Span(raw_q1)))
    refs.append(text_of(Span(raw_r2)))
    qs.append(text_of(Span(raw_q2)))

    # Byte-saturation boundary for Costs.affine(4, 6, 2): max_open = 6 => mm = 62 -> 254, 63 -> 258, etc.
    for mm in [61, 62, 63, 64, 68]:
        var sp = _make_mismatch_pair(mm + 8, mm)
        refs.append(sp[0])
        qs.append(sp[1])

    # Fill past 64 lanes (target ~96 pairs = 1 full SIMD wave + 32-lane tail).
    seed(0xC0FFEE12)
    while len(refs) < 96:
        var t_len = 16 + _draw(48)
        var rate = 30 + _draw(180)
        var pair = _piece(t_len, rate)
        if len(refs) % 7 == 0:
            var r_pad = List[UInt8]()
            for b in "TTTAA".as_bytes():
                r_pad.append(b)
            for b in pair[0]:
                r_pad.append(b)
            for b in "GGCC".as_bytes():
                r_pad.append(b)
            refs.append(text_of(Span(r_pad)))
            qs.append(text_of(Span(pair[1])))
        else:
            refs.append(text_of(Span(pair[0])))
            qs.append(text_of(Span(pair[1])))
    return (refs^, qs^)


def test_fused_spelled_lanes_mixed_torture() raises:
    """Fused zero-alloc lane CIGAR spelling matches single-pair `align` byte-for-byte across modes,
    ties, eqx, threads, 1-piece/2-piece costs, empty inputs, byte saturation, non-UTF-8 bytes, and
    the full Mojo 23-byte SSO boundary (lengths 21..26+)."""
    var corpus = _build_fused_spelling_torture_batch()
    var refs = corpus[0].copy()
    var qs = corpus[1].copy()
    assert_true(len(refs) > 64, "batch must exceed one 64-lane SIMD wave")

    var models = List[Costs]()
    var model_names = List[String]()
    models.append(Costs.affine(4, 6, 2))
    model_names.append("aff_1p")
    models.append(Costs.two_piece(4, 6, 2, 12, 1))
    model_names.append("tp_2p")

    var modes = List[Mode]()
    var mode_names = List[String]()
    modes.append(Mode.GLOBAL)
    mode_names.append("global")
    modes.append(Mode.INFIX)
    mode_names.append("infix")
    modes.append(Mode.ends_free(reference_start=8, reference_end=6, query_start=4, query_end=5))
    mode_names.append("ends_free")

    var tie_rules = [Ties.LEFT, Ties.RIGHT, Ties.KSW2]
    var tie_names = ["left", "right", "ksw2"]
    var threads_list = [1, 4, 18]

    for c_idx in range(len(models)):
        var costs = models[c_idx]
        for m_idx in range(len(modes)):
            var mode = modes[m_idx]
            for t_idx in range(len(tie_rules)):
                var ties = tie_rules[t_idx]
                for eqx_flag in [True, False]:
                    var singles = List[Alignment](capacity=len(refs))
                    var seen_sso = List[Bool](length=7, fill=False)
                    for i in range(len(refs)):
                        var s = align(refs[i], qs[i], costs, mode, ties=ties, eqx=eqx_flag)
                        var clen = s.cigar.byte_length()
                        if clen >= 21 and clen <= 27:
                            seen_sso[clen - 21] = True
                        singles.append(s^)
                    if c_idx == 0 and m_idx == 0 and t_idx == 0:
                        for off in range(6):
                            assert_true(
                                seen_sso[off],
                                String("SSO boundary missing cigar len=", 21 + off, " eqx=", eqx_flag),
                            )
                    for th in threads_list:
                        var batch = alignments(refs, qs, costs, mode, ties=ties, eqx=eqx_flag, threads=th)
                        assert_equal(len(batch), len(refs))
                        for i in range(len(refs)):
                            _assert_same_full_alignment(
                                batch[i],
                                singles[i],
                                String(
                                    "fused ",
                                    model_names[c_idx],
                                    " ",
                                    mode_names[m_idx],
                                    " ",
                                    tie_names[t_idx],
                                    " eqx=",
                                    eqx_flag,
                                    " th=",
                                    th,
                                    " i=",
                                    i,
                                ),
                            )


def test_fused_spelled_lanes_caps_band_budget_and_sentinels() raises:
    """Tortures capped `max_cost`, narrow `Band` refusal, tight `max_memory` split fallback, and
    0xFE/0xFF sentinel handling in both public `alignments` and direct `spelled_alignments_in_lanes`."""
    var corpus = _build_fused_spelling_torture_batch()
    var refs = corpus[0].copy()
    var qs = corpus[1].copy()
    var costs = Costs.affine(4, 6, 2)
    var tie_rules = [Ties.LEFT, Ties.RIGHT, Ties.KSW2]
    var modes = [
        Mode.GLOBAL,
        Mode.INFIX,
        Mode.ends_free(reference_start=6, reference_end=6, query_start=4, query_end=4),
    ]

    # 1. Capped max_cost (below, equal to, and above optimal) + narrow Band refusal.
    var narrow = Band(-2, 2)
    var opt_costs = List[Int](capacity=len(refs))
    for i in range(len(refs)):
        opt_costs.append(align(refs[i], qs[i], costs, Mode.GLOBAL, ties=Ties.KSW2).cost)
    var cap = 24
    for ties in tie_rules:
        for eqx_flag in [True, False]:
            for th in [1, 4, 18]:
                var capped = alignments(
                    refs, qs, costs, Mode.GLOBAL, max_cost=cap, band=narrow, ties=ties, eqx=eqx_flag, threads=th
                )
                assert_equal(len(capped), len(refs))
                for i in range(len(refs)):
                    var single_ok = True
                    var want = Alignment(0, 0, String(), 0, 0, 0, 0)
                    try:
                        want = align(refs[i], qs[i], costs, Mode.GLOBAL, band=narrow, ties=ties, eqx=eqx_flag)
                    except:
                        single_ok = False
                    var expect_some = single_ok and want.cost <= cap
                    assert_true(
                        Bool(capped[i]) == expect_some,
                        String("cap/band presence ties th=", th, " eqx=", eqx_flag, " i=", i),
                    )
                    if expect_some:
                        _assert_same_full_alignment(
                            capped[i].value(), want, String("cap/band th=", th, " eqx=", eqx_flag, " i=", i)
                        )
    # Exact max_cost == opt_cost (admitted) vs opt_cost - 1 (refused) for an SSO pair.
    var sso_p = _make_sso_gap_pair(3, 6)
    var sso_opt = align(sso_p[0], sso_p[1], costs, Mode.GLOBAL, ties=Ties.KSW2)
    var sso_refs = List[String]()
    var sso_qs = List[String]()
    for _ in range(70):
        sso_refs.append(sso_p[0])
        sso_qs.append(sso_p[1])
    var at_opt = alignments(sso_refs, sso_qs, costs, Mode.GLOBAL, max_cost=sso_opt.cost, ties=Ties.KSW2, threads=4)
    var below_opt = alignments(
        sso_refs, sso_qs, costs, Mode.GLOBAL, max_cost=sso_opt.cost - 1, ties=Ties.KSW2, threads=4
    )
    assert_true(Bool(at_opt[0]) and Bool(at_opt[69]), "max_cost == opt must settle")
    _assert_same_full_alignment(at_opt[69].value(), sso_opt, "at_opt tail")
    assert_true(not below_opt[0] and not below_opt[69], "max_cost < opt must return None")

    # Uncapped batch with narrow band must raise when any pair falls outside.
    var raised_band = False
    try:
        _ = alignments(refs, qs, costs, Mode.GLOBAL, band=narrow, ties=Ties.KSW2, threads=4)
    except e:
        raised_band = True
    assert_true(raised_band, "uncapped alignments must raise on pair outside narrow band")

    # 2. Tight max_memory forcing _fits_unsplit_budget fallback on longer pairs while short pairs stay in lanes.
    var small_mem = 512 * KEPT_BYTES
    for ties in tie_rules:
        for eqx_flag in [True, False]:
            var split_batch = alignments(
                refs, qs, costs, Mode.GLOBAL, ties=ties, eqx=eqx_flag, threads=4, max_memory=small_mem
            )
            for i in range(len(refs)):
                var want = align(refs[i], qs[i], costs, Mode.GLOBAL, ties=ties, eqx=eqx_flag, max_memory=small_mem)
                _assert_same_full_alignment(split_batch[i], want, String("budget_split eqx=", eqx_flag, " i=", i))

    # 3. 0xFE / 0xFF sentinel bytes using karan.cigar.text_of (ASSERT=all safe).
    var s_refs = List[String](capacity=72)
    var s_qs = List[String](capacity=72)
    var is_sent = List[Bool](length=72, fill=False)
    var clean_base_r = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"
    var clean_base_q = "ACGTACGTACGTCCGTACGTACGTACGTACGTCCGTACGT"
    for i in range(72):
        if i == 0 or i == 5 or i == 33 or i == 63 or i == 65 or i == 71:
            var sent = FIRST_SENTINEL if (i % 2 == 0) else SECOND_SENTINEL
            var bad = List[UInt8]()
            if i == 0 or i == 65:
                bad.append(sent)
                for b in clean_base_r.as_bytes():
                    bad.append(b)
            elif i == 5 or i == 71:
                for b in clean_base_r.as_bytes():
                    bad.append(b)
                bad.append(sent)
            else:
                for b in clean_base_r.as_bytes():
                    bad.append(b)
                bad[len(bad) // 2] = sent
            if i == 5 or i == 33 or i == 71:
                s_refs.append(String(clean_base_r))
                s_qs.append(text_of(Span(bad)))
            else:
                s_refs.append(text_of(Span(bad)))
                s_qs.append(String(clean_base_q))
            is_sent[i] = True
        else:
            var pair_idx = i % len(refs)
            s_refs.append(refs[pair_idx])
            s_qs.append(qs[pair_idx])

    # Public API must reject the mixed batch cleanly with ErrorKind.UNKNOWN_SYMBOL.
    var saw_unknown = False
    var err_kind = ErrorKind.INVALID_ARGUMENT
    try:
        _ = alignments(s_refs, s_qs, costs, Mode.GLOBAL, ties=Ties.KSW2, threads=4)
    except e:
        saw_unknown = True
        err_kind = e.kind
    assert_true(
        saw_unknown and err_kind == ErrorKind.UNKNOWN_SYMBOL, "alignments must raise UNKNOWN_SYMBOL on sentinel"
    )

    # Direct fused lane call must leave every sentinel unsettled and settle every clean pair identically.
    var r_texts = StringTexts.of(s_refs)
    var q_texts = StringTexts.of(s_qs)
    for m_idx in range(len(modes)):
        var mode = modes[m_idx]
        for ties in tie_rules:
            for eqx_flag in [True, False]:
                var out = List[Optional[Alignment]](capacity=len(s_refs))
                for _ in range(len(s_refs)):
                    out.append(None)
                var settled = List[Bool](length=len(s_refs), fill=False)
                var n_settled = spelled_alignments_in_lanes(
                    len(s_refs),
                    r_texts,
                    q_texts,
                    costs,
                    mode,
                    Band(),
                    Int.max,
                    ties,
                    eqx_flag,
                    4,
                    65536,
                    out.unsafe_ptr(),
                    settled.unsafe_ptr(),
                )
                var counted = 0
                for i in range(len(s_refs)):
                    if is_sent[i]:
                        assert_true(not settled[i], String("sentinel must stay unsettled m=", m_idx, " i=", i))
                        assert_true(not out[i], String("sentinel output must stay None m=", m_idx, " i=", i))
                    elif settled[i]:
                        counted += 1
                        var want = align(s_refs[i], s_qs[i], costs, mode, ties=ties, eqx=eqx_flag)
                        _assert_same_full_alignment(
                            out[i].value(), want, String("direct sentinel wave m=", m_idx, " i=", i)
                        )
                assert_equal(n_settled, counted, "settled count must match clean settled entries")
                assert_true(counted >= 60, "most clean pairs in mixed sentinel wave must settle in lanes")


def _scale_costs(base: Costs, factor: Int) raises -> Costs:
    if base.pieces() == 2:
        return Costs(
            base.mismatch * factor,
            base.opening * factor,
            base.extension * factor,
            base.opening2 * factor,
            base.extension2 * factor,
        ).with_deletions(
            base.deletion_opening * factor,
            base.deletion_extension * factor,
            base.deletion_opening2 * factor,
            base.deletion_extension2 * factor,
        )
    return Costs(
        base.mismatch * factor,
        base.opening * factor,
        base.extension * factor,
        base.opening2,
        base.extension2,
    ).with_deletions(base.deletion_opening * factor, base.deletion_extension * factor)


def _assert_moves_equal(a: List[UInt8], b: List[UInt8], label: String) raises:
    assert_equal(len(a), len(b), String(label, " moves len"))
    for i in range(len(a)):
        assert_equal(Int(a[i]), Int(b[i]), String(label, " moves[", i, "]"))


def _assert_lane_costs_eq(got: LaneCosts, want: LaneCosts, label: String) raises:
    assert_equal(got.mismatch, want.mismatch, String(label, " mismatch"))
    assert_equal(got.deletion_opening, want.deletion_opening, String(label, " del_o"))
    assert_equal(got.deletion_extension, want.deletion_extension, String(label, " del_e"))
    assert_equal(got.insertion_opening, want.insertion_opening, String(label, " ins_o"))
    assert_equal(got.insertion_extension, want.insertion_extension, String(label, " ins_e"))
    assert_equal(got.pieces, want.pieces, String(label, " pieces"))
    assert_equal(got.deletion_opening2, want.deletion_opening2, String(label, " del_o2"))
    assert_equal(got.deletion_extension2, want.deletion_extension2, String(label, " del_e2"))
    assert_equal(got.insertion_opening2, want.insertion_opening2, String(label, " ins_o2"))
    assert_equal(got.insertion_extension2, want.insertion_extension2, String(label, " ins_e2"))
    assert_equal(got.letters, want.letters, String(label, " letters"))
    for i in range(TABLE_ENTRIES):
        assert_equal(Int(got.table[i]), Int(want.table[i]), String(label, " table[", i, "]"))


def test_lane_costs_gcd_scale_and_scaled_edge_cases() raises:
    """Tests `LaneCosts.gcd_scale()` and `scaled()` across 1p/2p, dirty piece-2 ignored on 1p,
    zeros, all-zero, tabled metadata, negative active fields, and `Int.max // 32768` boundary."""
    var empty_tbl = SIMD[DType.uint8, TABLE_ENTRIES](0)

    # 1-piece normal scales.
    for g in [1, 2, 3, 4, 6]:
        var c = LaneCosts.one_piece(2 * g, 6 * g, 2 * g, 4 * g, 2 * g)
        assert_equal(c.gcd_scale(), 2 * g, String("1p g=", g))
        var sc = c.scaled(c.gcd_scale())
        _assert_lane_costs_eq(sc, LaneCosts.one_piece(1, 3, 1, 2, 1), String("1p scaled g=", g))

    # 2-piece symmetric & asymmetric.
    var c2_sym = LaneCosts(6, 12, 6, 12, 6, 2, 36, 3, 36, 3, 0, empty_tbl)
    assert_equal(c2_sym.gcd_scale(), 3, "2p sym gcd")
    _assert_lane_costs_eq(c2_sym.scaled(3), LaneCosts(2, 4, 2, 4, 2, 2, 12, 1, 12, 1, 0, empty_tbl), "2p sym scaled")

    var c2_asym = LaneCosts(6, 12, 6, 18, 6, 2, 30, 6, 48, 12, 0, empty_tbl)
    assert_equal(c2_asym.gcd_scale(), 6, "2p asym gcd")
    _assert_lane_costs_eq(c2_asym.scaled(6), LaneCosts(1, 2, 1, 3, 1, 2, 5, 1, 8, 2, 0, empty_tbl), "2p asym scaled")

    # Dirty piece-2 fields (negative and coprime) must be ignored by gcd_scale() on 1p and preserved verbatim.
    var dirty_1p = LaneCosts(8, 12, 4, 16, 4, 1, -7, 5, -13, 11, 0, empty_tbl)
    assert_equal(dirty_1p.gcd_scale(), 4, "dirty piece-2 ignored on 1p")
    _assert_lane_costs_eq(
        dirty_1p.scaled(4), LaneCosts(2, 3, 1, 4, 1, 1, -7, 5, -13, 11, 0, empty_tbl), "dirty piece-2 preserved on 1p"
    )

    # Zeros in subset of active fields vs all-zero active fields.
    assert_equal(LaneCosts.one_piece(0, 0, 6, 0, 12).gcd_scale(), 6, "linear with zero mismatch")
    assert_equal(LaneCosts.one_piece(4, 0, 0, 0, 0).gcd_scale(), 4, "mismatch only")
    assert_equal(LaneCosts.one_piece(0, 0, 0, 0, 0).gcd_scale(), 1, "all-zero 1p")
    assert_equal(LaneCosts(0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, empty_tbl).gcd_scale(), 1, "all-zero 2p")
    assert_equal(LaneCosts(0, 0, 0, 0, 0, 2, 0, 6, 0, 9, 0, empty_tbl).gcd_scale(), 3, "only piece-2 nonzero")

    # Tabled costs must return gcd_scale() == 1 and scaled() preserves letters & table.
    var tbl = SIMD[DType.uint8, TABLE_ENTRIES](0)
    tbl[1] = 4
    tbl[4] = 4
    tbl[10] = 6
    var tabled = LaneCosts.one_piece(4, 6, 2, 6, 2).tabled(4, tbl)
    assert_equal(tabled.gcd_scale(), 1, "tabled returns 1")
    _assert_lane_costs_eq(
        tabled.scaled(2), LaneCosts(tabled.mismatch // 2, 3, 1, 3, 1, 1, 0, 0, 0, 0, 4, tbl), "tabled scaled metadata"
    )

    # Any negative active field returns 1 (1p and 2p).
    assert_equal(LaneCosts.one_piece(-4, 6, 2, 6, 2).gcd_scale(), 1, "neg mismatch")
    assert_equal(LaneCosts.one_piece(4, -6, 2, 6, 2).gcd_scale(), 1, "neg del_o")
    assert_equal(LaneCosts.one_piece(4, 6, -2, 6, 2).gcd_scale(), 1, "neg del_e")
    assert_equal(LaneCosts.one_piece(4, 6, 2, -6, 2).gcd_scale(), 1, "neg ins_o")
    assert_equal(LaneCosts.one_piece(4, 6, 2, 6, -2).gcd_scale(), 1, "neg ins_e")
    assert_equal(LaneCosts(4, 6, 2, 6, 2, 2, -4, 2, 6, 2, 0, empty_tbl).gcd_scale(), 1, "neg del_o2")
    assert_equal(LaneCosts(4, 6, 2, 6, 2, 2, 4, -2, 6, 2, 0, empty_tbl).gcd_scale(), 1, "neg del_e2")
    assert_equal(LaneCosts(4, 6, 2, 6, 2, 2, 4, 2, -6, 2, 0, empty_tbl).gcd_scale(), 1, "neg ins_o2")
    assert_equal(LaneCosts(4, 6, 2, 6, 2, 2, 4, 2, 6, -2, 0, empty_tbl).gcd_scale(), 1, "neg ins_e2")

    # Exact Int.max // 32768 boundary.
    var max_safe = Int.max // 32768
    var safe_c = LaneCosts.one_piece(max_safe, max_safe, max_safe, max_safe, max_safe)
    assert_equal(safe_c.gcd_scale(), max_safe, "exact Int.max // 32768 must be allowed")
    var unsafe_c = LaneCosts.one_piece(max_safe + 1, max_safe + 1, max_safe + 1, max_safe + 1, max_safe + 1)
    assert_equal(unsafe_c.gcd_scale(), 1, "Int.max // 32768 + 1 must fall back to 1")


def _build_gcd_torture_pairs() -> Tuple[List[String], List[String]]:
    """72 diverse pairs (full 64-lane group + tail) covering identical, empty, homopolymers,
    short repeats, mismatches, indels, and flanked INFIX/ends_free targets."""
    seed(9042026)
    var refs = List[String](capacity=72)
    var qs = List[String](capacity=72)
    # Include identical pair (cost 0) and empty pairs early.
    refs.append("ACGTACGTACGT")
    qs.append("ACGTACGTACGT")
    refs.append("")
    qs.append("")
    refs.append("ACGTAC")
    qs.append("")
    refs.append("")
    qs.append("TGCA")
    var p_sso = _make_sso_gap_pair(2, 4)
    refs.append(p_sso[0])
    qs.append(p_sso[1])
    var p_mm = _make_mismatch_pair(18, 5)
    refs.append(p_mm[0])
    qs.append(p_mm[1])
    while len(refs) < 72:
        var idx = len(refs)
        var t_len = 14 + (idx % 28)
        var piece = _piece(t_len, 80 + (idx % 5) * 40)
        var tb = piece[0].copy()
        var qb = piece[1].copy()
        if idx % 3 == 0:
            var host = String("TTTTT", text_of(Span(tb)), "GGGGG")
            refs.append(host)
            qs.append(text_of(Span(qb)))
        elif idx % 7 == 0:
            refs.append(text_of(Span(tb)))
            qs.append(String("CCC", text_of(Span(qb)), "AAA"))
        else:
            refs.append(text_of(Span(tb)))
            qs.append(text_of(Span(qb)))
    return (refs^, qs^)


def test_lane_costs_gcd_parity_all_five_entry_points() raises:
    """Verifies exact GCD scaling parity across `scale = 1, 2, 3, 4, 6`, 1p & 2p sym/asym,
    `GLOBAL`/`INFIX`/`ends_free` x `LEFT`/`RIGHT`/`KSW2` x `eqx=True/False` on ALL 5 lane entry points:
    `lane_distances`, `lane_alignments`, `lane_free_alignments`, `lane_spelled_alignments`,
    `lane_spelled_free_alignments`."""
    var corpus = _build_gcd_torture_pairs()
    var refs = corpus[0].copy()
    var qs = corpus[1].copy()
    var n = len(refs)
    var r_texts = StringTexts.of(refs)
    var q_texts = StringTexts.of(qs)

    var base_models = List[Costs]()
    base_models.append(Costs.affine(2, 3, 1))  # 1p affine
    base_models.append(Costs.affine(2, 3, 1).with_deletions(5, 2))  # 1p asym
    base_models.append(Costs.two_piece(2, 3, 1, 9, 1))  # 2p sym (piece 2 cheaper first step? 10 vs 4)
    base_models.append(Costs.two_piece(1, 10, 1, 2, 2).with_deletions(3, 2, 8, 1))  # 2p asym swapped order

    var scales = [1, 2, 3, 4, 6]
    var free_modes = [
        Mode.INFIX,
        Mode.ends_free(reference_start=5, reference_end=5, query_start=4, query_end=4),
    ]
    var tie_rules = [Ties.LEFT, Ties.RIGHT, Ties.KSW2]
    var big_budget = 4 * 1024 * 1024
    var big_limit = 65536

    for m_idx in range(len(base_models)):
        var base = base_models[m_idx]
        var base_lc = LaneCosts.of(base, Mode.GLOBAL, free_ends=True).value()

        # Baseline (scale = 1) outputs for cross-scale parity checks.
        var base_dist_g = List[Optional[Int]](length=n, fill=None)
        var base_dist_g_s = List[Bool](length=n, fill=False)
        _ = lane_distances(
            n, r_texts, q_texts, base_lc, Band(), Int.max, 2, base_dist_g.unsafe_ptr(), base_dist_g_s.unsafe_ptr()
        )

        for scale in scales:
            var scaled_c = _scale_costs(base, scale)
            var lc = LaneCosts.of(scaled_c, Mode.GLOBAL, free_ends=True).value()
            var g = lc.gcd_scale()
            assert_true(
                g >= scale and g % scale == 0, String("expected gcd divisible by scale m=", m_idx, " s=", scale)
            )

            # 1. lane_distances (GLOBAL, INFIX, ends_free).
            var d_modes = [Mode.GLOBAL, free_modes[0], free_modes[1]]
            for dm_idx in range(len(d_modes)):
                var dm = d_modes[dm_idx]
                var d_out = List[Optional[Int]](length=n, fill=None)
                var d_set = List[Bool](length=n, fill=False)
                var n_d = lane_distances(
                    n, r_texts, q_texts, lc, Band(), Int.max, 2, d_out.unsafe_ptr(), d_set.unsafe_ptr(), dm
                )
                var counted = 0
                for i in range(n):
                    if d_set[i]:
                        counted += 1
                        var want = distance(refs[i], qs[i], scaled_c, dm)
                        assert_equal(
                            d_out[i].value(),
                            want,
                            String("lane_distances m=", m_idx, " dm=", dm_idx, " s=", scale, " i=", i),
                        )
                        if dm_idx == 0 and base_dist_g_s[i]:
                            assert_equal(
                                d_out[i].value(),
                                base_dist_g[i].value() * scale,
                                String("lane_distances scale parity i=", i),
                            )
                assert_equal(n_d, counted, "lane_distances return count")
                assert_true(counted >= 64, "lane_distances must settle most pairs")

            # 2 & 4. Global alignment entry points across Ties.LEFT / RIGHT / KSW2.
            for t_idx in range(len(tie_rules)):
                var ties = tie_rules[t_idx]
                var is_left = ties == Ties.LEFT
                var is_right = ties == Ties.RIGHT
                var is_ksw = ties == Ties.KSW2

                # 2. lane_alignments (GLOBAL).
                var a_costs = List[Optional[Int]](length=n, fill=None)
                var a_moves = List[List[UInt8]](capacity=n)
                for _ in range(n):
                    a_moves.append(List[UInt8]())
                var a_set = List[Bool](length=n, fill=False)
                var n_a = lane_alignments(
                    n,
                    r_texts,
                    q_texts,
                    lc,
                    Band(),
                    Int.max,
                    is_left,
                    2,
                    big_budget,
                    a_costs.unsafe_ptr(),
                    a_moves.unsafe_ptr(),
                    a_set.unsafe_ptr(),
                    is_ksw,
                )
                var a_counted = 0
                for i in range(n):
                    if a_set[i]:
                        a_counted += 1
                        var want = align(refs[i], qs[i], scaled_c, Mode.GLOBAL, ties=ties)
                        assert_equal(
                            a_costs[i].value(),
                            want.cost,
                            String("lane_alignments m=", m_idx, " t=", t_idx, " s=", scale, " i=", i),
                        )
                assert_equal(n_a, a_counted, "lane_alignments return count")
                assert_true(a_counted >= 55, "lane_alignments must settle clean pairs")

                # Compare moves against scale=1 lane_alignments.
                var b_costs = List[Optional[Int]](length=n, fill=None)
                var b_moves = List[List[UInt8]](capacity=n)
                for _ in range(n):
                    b_moves.append(List[UInt8]())
                var b_set = List[Bool](length=n, fill=False)
                _ = lane_alignments(
                    n,
                    r_texts,
                    q_texts,
                    base_lc,
                    Band(),
                    Int.max,
                    is_left,
                    2,
                    big_budget,
                    b_costs.unsafe_ptr(),
                    b_moves.unsafe_ptr(),
                    b_set.unsafe_ptr(),
                    is_ksw,
                )
                for i in range(n):
                    assert_equal(
                        a_set[i], b_set[i], String("lane_alignments settled parity m=", m_idx, " s=", scale, " i=", i)
                    )
                    if a_set[i]:
                        assert_equal(a_costs[i].value(), b_costs[i].value() * scale, "lane_alignments cost parity")
                        _assert_moves_equal(
                            a_moves[i], b_moves[i], String("lane_alignments moves m=", m_idx, " s=", scale, " i=", i)
                        )

                # 4. lane_spelled_alignments (GLOBAL x eqx=True/False).
                for eqx_flag in [True, False]:
                    var sp_out = List[Optional[Alignment]](capacity=n)
                    for _ in range(n):
                        sp_out.append(None)
                    var sp_set = List[Bool](length=n, fill=False)
                    var n_sp = lane_spelled_alignments(
                        n,
                        r_texts,
                        q_texts,
                        lc,
                        Band(),
                        Int.max,
                        is_left,
                        2,
                        big_budget,
                        scale,
                        big_limit,
                        eqx_flag,
                        sp_out.unsafe_ptr(),
                        sp_set.unsafe_ptr(),
                        is_ksw,
                    )
                    var sp_counted = 0
                    for i in range(n):
                        if sp_set[i]:
                            sp_counted += 1
                            var want = align(refs[i], qs[i], scaled_c, Mode.GLOBAL, ties=ties, eqx=eqx_flag)
                            _assert_same_full_alignment(
                                sp_out[i].value(),
                                want,
                                String(
                                    "lane_spelled m=", m_idx, " t=", t_idx, " s=", scale, " eqx=", eqx_flag, " i=", i
                                ),
                            )
                    assert_equal(n_sp, sp_counted, "lane_spelled return count")
                    assert_true(sp_counted >= 55, "lane_spelled must settle clean pairs")

                # 3 & 5. Free-end entry points (INFIX and ends_free).
                for fm_idx in range(len(free_modes)):
                    var fm = free_modes[fm_idx]
                    # 3. lane_free_alignments.
                    var fa_costs = List[Optional[Int]](length=n, fill=None)
                    var fa_moves = List[List[UInt8]](capacity=n)
                    for _ in range(n):
                        fa_moves.append(List[UInt8]())
                    var fa_spans = List[Int](length=4 * n, fill=0)
                    var fa_set = List[Bool](length=n, fill=False)
                    lane_free_alignments(
                        n,
                        r_texts,
                        q_texts,
                        lc,
                        fm,
                        Int.max,
                        is_right,
                        2,
                        big_budget,
                        fa_costs.unsafe_ptr(),
                        fa_moves.unsafe_ptr(),
                        fa_spans.unsafe_ptr(),
                        fa_set.unsafe_ptr(),
                        is_ksw,
                    )
                    var fb_costs = List[Optional[Int]](length=n, fill=None)
                    var fb_moves = List[List[UInt8]](capacity=n)
                    for _ in range(n):
                        fb_moves.append(List[UInt8]())
                    var fb_spans = List[Int](length=4 * n, fill=0)
                    var fb_set = List[Bool](length=n, fill=False)
                    lane_free_alignments(
                        n,
                        r_texts,
                        q_texts,
                        base_lc,
                        fm,
                        Int.max,
                        is_right,
                        2,
                        big_budget,
                        fb_costs.unsafe_ptr(),
                        fb_moves.unsafe_ptr(),
                        fb_spans.unsafe_ptr(),
                        fb_set.unsafe_ptr(),
                        is_ksw,
                    )
                    var fa_counted = 0
                    for i in range(n):
                        assert_equal(fa_set[i], fb_set[i], "lane_free settled parity")
                        if fa_set[i]:
                            fa_counted += 1
                            assert_equal(
                                fa_costs[i].value(),
                                fb_costs[i].value() * scale,
                                String("lane_free cost parity m=", m_idx, " fm=", fm_idx, " s=", scale, " i=", i),
                            )
                            for s_off in range(4):
                                assert_equal(
                                    fa_spans[i * 4 + s_off],
                                    fb_spans[i * 4 + s_off],
                                    String("lane_free span parity i=", i, " off=", s_off),
                                )
                            _assert_moves_equal(fa_moves[i], fb_moves[i], String("lane_free moves i=", i))
                            var want = align(refs[i], qs[i], scaled_c, fm, ties=ties)
                            assert_equal(fa_costs[i].value(), want.cost, "lane_free vs scalar cost")
                    assert_true(fa_counted >= 50, "lane_free must settle clean pairs")

                    # 5. lane_spelled_free_alignments (x eqx=True/False).
                    for eqx_flag in [True, False]:
                        var sf_out = List[Optional[Alignment]](capacity=n)
                        for _ in range(n):
                            sf_out.append(None)
                        var sf_set = List[Bool](length=n, fill=False)
                        var n_sf = lane_spelled_free_alignments(
                            n,
                            r_texts,
                            q_texts,
                            lc,
                            fm,
                            Int.max,
                            is_right,
                            2,
                            big_budget,
                            scale,
                            big_limit,
                            eqx_flag,
                            sf_out.unsafe_ptr(),
                            sf_set.unsafe_ptr(),
                            is_ksw,
                        )
                        var sf_counted = 0
                        for i in range(n):
                            if sf_set[i]:
                                sf_counted += 1
                                var want = align(refs[i], qs[i], scaled_c, fm, ties=ties, eqx=eqx_flag)
                                _assert_same_full_alignment(
                                    sf_out[i].value(),
                                    want,
                                    String(
                                        "lane_spelled_free m=",
                                        m_idx,
                                        " fm=",
                                        fm_idx,
                                        " t=",
                                        t_idx,
                                        " s=",
                                        scale,
                                        " eqx=",
                                        eqx_flag,
                                        " i=",
                                        i,
                                    ),
                                )
                        assert_equal(n_sf, sf_counted, "lane_spelled_free return count")
                        assert_true(sf_counted >= 50, "lane_spelled_free must settle clean pairs")


def test_lane_costs_gcd_caps_presettled_saturation_and_sentinels() raises:
    """Tortures odd/even `max_cost` caps (`opt-1`, `opt`, `opt+1`, `0`, `-1`), W30-A pre-settled
    protection across ALL 5 lane entry points, non-KSW2 `254*g..256*g` and KSW2 `246*g..250*g`
    saturation boundaries, `0xFE`/`0xFF` sentinels via `text_of`, and exact tight `max_memory`
    split budgets with `out_scale > 1`."""
    var base = Costs.affine(2, 3, 1)
    # Flanked interior mismatches (12M + 4X + 12M) so GLOBAL and INFIX both have exact opt = 8 * scale.
    var p_nonzero = ("ACGTACGTACGTAAAAGTACGTACGTAC", "ACGTACGTACGTCCCCGTACGTACGTAC")
    var p_zero = ("ACGTACGTACGT", "ACGTACGTACGT")  # opt = 0
    var refs = List[String]()
    var qs = List[String]()
    # 0: pre-settled Some(98765) / Alignment(777)
    # 1: pre-settled None
    # 2: zero-cost identical
    # 3..69: nonzero mismatch pairs (opt = 8 * scale)
    refs.append(p_nonzero[0])
    qs.append(p_nonzero[1])
    refs.append(p_nonzero[0])
    qs.append(p_nonzero[1])
    refs.append(p_zero[0])
    qs.append(p_zero[1])
    for _ in range(67):
        refs.append(p_nonzero[0])
        qs.append(p_nonzero[1])
    var n = len(refs)
    var r_texts = StringTexts.of(refs)
    var q_texts = StringTexts.of(qs)
    var sentinel_aln = Alignment(777, -777, "3=", 1, 4, 2, 5)
    var big_budget = 4 * 1024 * 1024
    var big_limit = 65536

    # 1. Odd/even max_cost caps AND pre-settled protection (W30-A regression) across all 5 entry points.
    for scale in [1, 2, 3, 4, 6]:
        var c = _scale_costs(base, scale)
        var lc = LaneCosts.of(c, Mode.GLOBAL, free_ends=True).value()
        var opt = 8 * scale
        assert_equal(distance(p_nonzero[0], p_nonzero[1], c, Mode.GLOBAL), opt, "p_nonzero global opt")
        assert_equal(distance(p_nonzero[0], p_nonzero[1], c, Mode.INFIX), opt, "p_nonzero infix opt")
        var caps = [opt - 1, opt, opt + 1, 0, -1]
        for cap in caps:
            # 1a. lane_distances
            var d_out = List[Optional[Int]](length=n, fill=None)
            d_out[0] = Optional(98765)
            d_out[1] = None
            var d_set = List[Bool](length=n, fill=False)
            d_set[0] = True
            d_set[1] = True
            var n_d = lane_distances(
                n, r_texts, q_texts, lc, Band(), cap, 2, d_out.unsafe_ptr(), d_set.unsafe_ptr(), Mode.GLOBAL
            )
            assert_true(d_set[0] and d_set[1], "lane_distances pre-settled flags")
            assert_equal(d_out[0].value(), 98765, "lane_distances must not clobber/unscale pre-settled Some")
            assert_true(not d_out[1], "lane_distances must preserve pre-settled None")
            if d_set[2]:
                assert_equal(Bool(d_out[2]), 0 <= cap, String("lane_distances zero cap=", cap, " s=", scale))
            if d_set[3]:
                if opt <= cap:
                    assert_equal(d_out[3].value(), opt, String("lane_distances opt cap=", cap, " s=", scale))
                else:
                    assert_true(not d_out[3], String("lane_distances reject cap=", cap, " s=", scale))
            assert_equal(n_d, n - 2, "lane_distances newly settled count excludes pre-settled")

            # 1b. lane_alignments
            var a_out = List[Optional[Int]](length=n, fill=None)
            a_out[0] = Optional(98765)
            var a_moves = List[List[UInt8]](capacity=n)
            for _ in range(n):
                a_moves.append(List[UInt8]())
            a_moves[0].append(UInt8(7))
            var a_set = List[Bool](length=n, fill=False)
            a_set[0] = True
            a_set[1] = True
            var n_a = lane_alignments(
                n,
                r_texts,
                q_texts,
                lc,
                Band(),
                cap,
                True,
                2,
                big_budget,
                a_out.unsafe_ptr(),
                a_moves.unsafe_ptr(),
                a_set.unsafe_ptr(),
                False,
            )
            assert_equal(a_out[0].value(), 98765, "lane_alignments pre-settled Some intact")
            assert_equal(len(a_moves[0]), 1, "lane_alignments pre-settled moves len")
            assert_equal(Int(a_moves[0][0]), 7, "lane_alignments pre-settled moves byte")
            assert_true(not a_out[1], "lane_alignments pre-settled None intact")
            if a_set[2]:
                assert_equal(Bool(a_out[2]), 0 <= cap, String("lane_alignments zero cap=", cap, " s=", scale))
            if a_set[3]:
                assert_equal(Bool(a_out[3]), opt <= cap, String("lane_alignments opt cap=", cap, " s=", scale))
                if opt <= cap:
                    assert_equal(a_out[3].value(), opt, "lane_alignments opt cost")
            assert_true(n_a <= n - 2, "lane_alignments count excludes pre-settled")

            # 1c. lane_free_alignments (W30-A regression check!)
            var fa_out = List[Optional[Int]](length=n, fill=None)
            fa_out[0] = Optional(98765)
            var fa_moves = List[List[UInt8]](capacity=n)
            for _ in range(n):
                fa_moves.append(List[UInt8]())
            fa_moves[0].append(UInt8(9))
            var fa_spans = List[Int](length=4 * n, fill=0)
            fa_spans[0] = 11
            fa_spans[1] = 22
            fa_spans[2] = 33
            fa_spans[3] = 44
            var fa_set = List[Bool](length=n, fill=False)
            fa_set[0] = True
            fa_set[1] = True
            lane_free_alignments(
                n,
                r_texts,
                q_texts,
                lc,
                Mode.INFIX,
                cap,
                False,
                2,
                big_budget,
                fa_out.unsafe_ptr(),
                fa_moves.unsafe_ptr(),
                fa_spans.unsafe_ptr(),
                fa_set.unsafe_ptr(),
                False,
            )
            assert_true(fa_set[0] and fa_set[1], "lane_free pre-settled flags")
            assert_equal(fa_out[0].value(), 98765, String("W30-A lane_free clobbered Some cap=", cap, " s=", scale))
            assert_true(not fa_out[1], "lane_free pre-settled None intact")
            assert_equal(len(fa_moves[0]), 1, "lane_free pre-settled moves len")
            assert_equal(Int(fa_moves[0][0]), 9, "lane_free pre-settled moves byte")
            assert_equal(fa_spans[0], 11, "lane_free pre-settled span[0]")
            assert_equal(fa_spans[3], 44, "lane_free pre-settled span[3]")
            if fa_set[2]:
                assert_equal(Bool(fa_out[2]), 0 <= cap, String("lane_free zero cap=", cap, " s=", scale))
            if fa_set[3]:
                assert_equal(Bool(fa_out[3]), opt <= cap, String("lane_free opt cap=", cap, " s=", scale))
                if opt <= cap:
                    assert_equal(fa_out[3].value(), opt, "lane_free opt cost")

            # 1d. lane_spelled_alignments
            var sp_out = List[Optional[Alignment]](capacity=n)
            for _ in range(n):
                sp_out.append(None)
            sp_out[0] = Optional(sentinel_aln.copy())
            var sp_set = List[Bool](length=n, fill=False)
            sp_set[0] = True
            sp_set[1] = True
            var n_sp = lane_spelled_alignments(
                n,
                r_texts,
                q_texts,
                lc,
                Band(),
                cap,
                True,
                2,
                big_budget,
                scale,
                big_limit,
                True,
                sp_out.unsafe_ptr(),
                sp_set.unsafe_ptr(),
                False,
            )
            _assert_same_full_alignment(sp_out[0].value(), sentinel_aln, "lane_spelled pre-settled Some intact")
            assert_true(not sp_out[1], "lane_spelled pre-settled None intact")
            if sp_set[2]:
                assert_equal(Bool(sp_out[2]), 0 <= cap, String("lane_spelled zero cap=", cap, " s=", scale))
            if sp_set[3]:
                assert_equal(Bool(sp_out[3]), opt <= cap, String("lane_spelled opt cap=", cap, " s=", scale))
                if opt <= cap:
                    assert_equal(sp_out[3].value().cost, opt, "lane_spelled opt cost")
            assert_true(n_sp <= n - 2, "lane_spelled count excludes pre-settled")

            # 1e. lane_spelled_free_alignments (W30-A regression check!)
            var sf_out = List[Optional[Alignment]](capacity=n)
            for _ in range(n):
                sf_out.append(None)
            sf_out[0] = Optional(sentinel_aln.copy())
            var sf_set = List[Bool](length=n, fill=False)
            sf_set[0] = True
            sf_set[1] = True
            var n_sf = lane_spelled_free_alignments(
                n,
                r_texts,
                q_texts,
                lc,
                Mode.INFIX,
                cap,
                False,
                2,
                big_budget,
                scale,
                big_limit,
                True,
                sf_out.unsafe_ptr(),
                sf_set.unsafe_ptr(),
                False,
            )
            _assert_same_full_alignment(
                sf_out[0].value(),
                sentinel_aln,
                String("W30-A lane_spelled_free clobbered Some cap=", cap, " s=", scale),
            )
            assert_true(not sf_out[1], "lane_spelled_free pre-settled None intact")
            if sf_set[2]:
                assert_equal(Bool(sf_out[2]), 0 <= cap, String("lane_spelled_free zero cap=", cap, " s=", scale))
            if sf_set[3]:
                assert_equal(Bool(sf_out[3]), opt <= cap, String("lane_spelled_free opt cap=", cap, " s=", scale))
                if opt <= cap:
                    assert_equal(sf_out[3].value().cost, opt, "lane_spelled_free opt cost")
            assert_true(n_sf <= n - 2, "lane_spelled_free count excludes pre-settled")

    _ = len(refs)
    _ = len(qs)

    # 2. Saturation boundaries: non-KSW2 254*g..256*g and KSW2 246*g..250*g (with open = 6*g).
    var nk_refs = List[String]()
    var nk_qs = List[String]()
    for k in range(72):
        var mm = 254 + (k % 3)  # 254, 255, 256
        var p = _make_mismatch_pair(mm + 8, mm)
        nk_refs.append(p[0])
        nk_qs.append(p[1])
    var nk_rt = StringTexts.of(nk_refs)
    var nk_qt = StringTexts.of(nk_qs)
    for g in [1, 2, 3, 4]:
        var c = Costs.affine(1 * g, 1 * g, 1 * g)
        var lc = LaneCosts.of(c, Mode.GLOBAL, free_ends=True).value()
        var sp_out = List[Optional[Alignment]](capacity=72)
        for _ in range(72):
            sp_out.append(None)
        var sp_set = List[Bool](length=72, fill=False)
        _ = lane_spelled_alignments(
            72,
            nk_rt,
            nk_qt,
            lc,
            Band(),
            Int.max,
            True,
            2,
            big_budget,
            g,
            big_limit,
            False,
            sp_out.unsafe_ptr(),
            sp_set.unsafe_ptr(),
            False,
        )
        for i in range(3):
            var want = align(nk_refs[i], nk_qs[i], c, Mode.GLOBAL, ties=Ties.LEFT)
            if sp_set[i]:
                _assert_same_full_alignment(sp_out[i].value(), want, String("non-KSW2 sat g=", g, " mm=", 254 + i))
        var pub = alignments(nk_refs, nk_qs, c, Mode.GLOBAL, ties=Ties.LEFT, threads=2)
        for i in range(3):
            var want = align(nk_refs[i], nk_qs[i], c, Mode.GLOBAL, ties=Ties.LEFT)
            _assert_same_full_alignment(pub[i], want, String("non-KSW2 pub sat g=", g, " mm=", 254 + i))

    var ks_refs = List[String]()
    var ks_qs = List[String]()
    for k in range(72):
        var mm = 246 + (k % 5)  # 246, 247, 248, 249, 250 (+ open 6 -> 252..256)
        var p = _make_mismatch_pair(mm + 8, mm)
        ks_refs.append(p[0])
        ks_qs.append(p[1])
    var ks_rt = StringTexts.of(ks_refs)
    var ks_qt = StringTexts.of(ks_qs)
    for g in [1, 2, 3, 4]:
        var c = Costs.affine(1 * g, 6 * g, 2 * g)
        var lc = LaneCosts.of(c, Mode.GLOBAL, free_ends=True).value()
        var sp_out = List[Optional[Alignment]](capacity=72)
        for _ in range(72):
            sp_out.append(None)
        var sp_set = List[Bool](length=72, fill=False)
        _ = lane_spelled_alignments(
            72,
            ks_rt,
            ks_qt,
            lc,
            Band(),
            Int.max,
            False,
            2,
            big_budget,
            g,
            big_limit,
            False,
            sp_out.unsafe_ptr(),
            sp_set.unsafe_ptr(),
            True,
        )
        for i in range(5):
            var want = align(ks_refs[i], ks_qs[i], c, Mode.GLOBAL, ties=Ties.KSW2)
            if sp_set[i]:
                _assert_same_full_alignment(sp_out[i].value(), want, String("KSW2 sat g=", g, " mm=", 246 + i))
        var pub = alignments(ks_refs, ks_qs, c, Mode.GLOBAL, ties=Ties.KSW2, threads=2)
        for i in range(5):
            var want = align(ks_refs[i], ks_qs[i], c, Mode.GLOBAL, ties=Ties.KSW2)
            _assert_same_full_alignment(pub[i], want, String("KSW2 pub sat g=", g, " mm=", 246 + i))

    _ = len(nk_refs)
    _ = len(nk_qs)
    _ = len(ks_refs)
    _ = len(ks_qs)

    # 3. 0xFE / 0xFF sentinels via text_of (ASSERT=all safe) across all 5 entry points with g = 2, 6.
    var s_refs = List[String](capacity=70)
    var s_qs = List[String](capacity=70)
    var is_sent = List[Bool](length=70, fill=False)
    for i in range(70):
        if i % 9 == 0:
            is_sent[i] = True
            var br = List[UInt8]()
            br.append(UInt8(ord("A")))
            br.append(FIRST_SENTINEL if (i % 18 == 0) else SECOND_SENTINEL)
            br.append(UInt8(ord("C")))
            s_refs.append(text_of(Span(br)))
            s_qs.append("ACC")
        else:
            s_refs.append(p_nonzero[0])
            s_qs.append(p_nonzero[1])
    var s_rt = StringTexts.of(s_refs)
    var s_qt = StringTexts.of(s_qs)
    for g in [2, 6]:
        var c = _scale_costs(base, g)
        var lc = LaneCosts.of(c, Mode.GLOBAL, free_ends=True).value()

        var sd_out = List[Optional[Int]](length=70, fill=None)
        var sd_set = List[Bool](length=70, fill=False)
        _ = lane_distances(70, s_rt, s_qt, lc, Band(), Int.max, 2, sd_out.unsafe_ptr(), sd_set.unsafe_ptr())
        var sa_out = List[Optional[Int]](length=70, fill=None)
        var sa_moves = List[List[UInt8]](capacity=70)
        for _ in range(70):
            sa_moves.append(List[UInt8]())
        var sa_set = List[Bool](length=70, fill=False)
        _ = lane_alignments(
            70,
            s_rt,
            s_qt,
            lc,
            Band(),
            Int.max,
            True,
            2,
            big_budget,
            sa_out.unsafe_ptr(),
            sa_moves.unsafe_ptr(),
            sa_set.unsafe_ptr(),
            False,
        )
        var sfa_out = List[Optional[Int]](length=70, fill=None)
        var sfa_moves = List[List[UInt8]](capacity=70)
        for _ in range(70):
            sfa_moves.append(List[UInt8]())
        var sfa_spans = List[Int](length=280, fill=0)
        var sfa_set = List[Bool](length=70, fill=False)
        lane_free_alignments(
            70,
            s_rt,
            s_qt,
            lc,
            Mode.INFIX,
            Int.max,
            False,
            2,
            big_budget,
            sfa_out.unsafe_ptr(),
            sfa_moves.unsafe_ptr(),
            sfa_spans.unsafe_ptr(),
            sfa_set.unsafe_ptr(),
            False,
        )
        var ssp_out = List[Optional[Alignment]](capacity=70)
        for _ in range(70):
            ssp_out.append(None)
        var ssp_set = List[Bool](length=70, fill=False)
        _ = lane_spelled_alignments(
            70,
            s_rt,
            s_qt,
            lc,
            Band(),
            Int.max,
            True,
            2,
            big_budget,
            g,
            big_limit,
            True,
            ssp_out.unsafe_ptr(),
            ssp_set.unsafe_ptr(),
            False,
        )
        var ssf_out = List[Optional[Alignment]](capacity=70)
        for _ in range(70):
            ssf_out.append(None)
        var ssf_set = List[Bool](length=70, fill=False)
        _ = lane_spelled_free_alignments(
            70,
            s_rt,
            s_qt,
            lc,
            Mode.INFIX,
            Int.max,
            False,
            2,
            big_budget,
            g,
            big_limit,
            True,
            ssf_out.unsafe_ptr(),
            ssf_set.unsafe_ptr(),
            False,
        )
        for i in range(70):
            if is_sent[i]:
                assert_true(not sd_set[i] and not sd_out[i], "sentinel lane_distances")
                assert_true(not sa_set[i] and not sa_out[i], "sentinel lane_alignments")
                assert_true(not sfa_set[i] and not sfa_out[i], "sentinel lane_free_alignments")
                assert_true(not ssp_set[i] and not ssp_out[i], "sentinel lane_spelled_alignments")
                assert_true(not ssf_set[i] and not ssf_out[i], "sentinel lane_spelled_free_alignments")
            else:
                if sd_set[i]:
                    assert_equal(sd_out[i].value(), 8 * g, "clean sentinel batch lane_distances")
                if sa_set[i]:
                    assert_equal(sa_out[i].value(), 8 * g, "clean sentinel batch lane_alignments")
                if sfa_set[i]:
                    assert_equal(sfa_out[i].value(), 8 * g, "clean sentinel batch lane_free_alignments")
                if ssp_set[i]:
                    assert_equal(ssp_out[i].value().cost, 8 * g, "clean sentinel batch lane_spelled_alignments")
                if ssf_set[i]:
                    assert_equal(ssf_out[i].value().cost, 8 * g, "clean sentinel batch lane_spelled_free_alignments")

    _ = len(s_refs)
    _ = len(s_qs)

    # 4. Exact tight max_memory split budgets with out_scale > 1 (`limit = need - 1` vs `limit = need`).
    var b_refs = List[String]()
    var b_qs = List[String]()
    for _ in range(70):
        b_refs.append(p_nonzero[0])
        b_qs.append(p_nonzero[1])
    var b_rt = StringTexts.of(b_refs)
    var b_qt = StringTexts.of(b_qs)
    var rlen = p_nonzero[0].byte_length()
    var qlen = p_nonzero[1].byte_length()
    for g in [2, 3, 6]:
        var c = _scale_costs(base, g)
        var lc = LaneCosts.of(c, Mode.GLOBAL, free_ends=True).value()
        var opt = 8 * g
        for wf_scale in [1, g]:
            var units = opt // wf_scale
            var need = 2 * (units + 1) * (rlen + qlen + 1)
            # Tight - 1: must NOT settle in unsplit lane path.
            var under_out = List[Optional[Alignment]](capacity=70)
            for _ in range(70):
                under_out.append(None)
            var under_set = List[Bool](length=70, fill=False)
            var n_under = lane_spelled_alignments(
                70,
                b_rt,
                b_qt,
                lc,
                Band(),
                Int.max,
                True,
                2,
                big_budget,
                wf_scale,
                need - 1,
                True,
                under_out.unsafe_ptr(),
                under_set.unsafe_ptr(),
                False,
            )
            assert_equal(n_under, 0, String("budget need-1 must leave unsettled g=", g, " wf_scale=", wf_scale))
            assert_true(not under_set[0] and not under_set[69], "budget need-1 flags false")

            # Exact need: must settle every pair with exact unscaled Alignment.
            var exact_out = List[Optional[Alignment]](capacity=70)
            for _ in range(70):
                exact_out.append(None)
            var exact_set = List[Bool](length=70, fill=False)
            var n_exact = lane_spelled_alignments(
                70,
                b_rt,
                b_qt,
                lc,
                Band(),
                Int.max,
                True,
                2,
                big_budget,
                wf_scale,
                need,
                True,
                exact_out.unsafe_ptr(),
                exact_set.unsafe_ptr(),
                False,
            )
            assert_equal(n_exact, 70, String("budget exact need must settle all g=", g, " wf_scale=", wf_scale))
            var want = align(p_nonzero[0], p_nonzero[1], c, Mode.GLOBAL, ties=Ties.LEFT, eqx=True)
            _assert_same_full_alignment(exact_out[0].value(), want, "budget exact[0]")
            _assert_same_full_alignment(exact_out[69].value(), want, "budget exact[69]")

            # Same exact boundary check for lane_spelled_free_alignments.
            var f_under_out = List[Optional[Alignment]](capacity=70)
            for _ in range(70):
                f_under_out.append(None)
            var f_under_set = List[Bool](length=70, fill=False)
            var nf_under = lane_spelled_free_alignments(
                70,
                b_rt,
                b_qt,
                lc,
                Mode.INFIX,
                Int.max,
                False,
                2,
                big_budget,
                wf_scale,
                need - 1,
                True,
                f_under_out.unsafe_ptr(),
                f_under_set.unsafe_ptr(),
                False,
            )
            assert_equal(nf_under, 0, String("free budget need-1 g=", g, " wf_scale=", wf_scale))

            var f_exact_out = List[Optional[Alignment]](capacity=70)
            for _ in range(70):
                f_exact_out.append(None)
            var f_exact_set = List[Bool](length=70, fill=False)
            var nf_exact = lane_spelled_free_alignments(
                70,
                b_rt,
                b_qt,
                lc,
                Mode.INFIX,
                Int.max,
                False,
                2,
                big_budget,
                wf_scale,
                need,
                True,
                f_exact_out.unsafe_ptr(),
                f_exact_set.unsafe_ptr(),
                False,
            )
            assert_equal(nf_exact, 70, String("free budget exact need g=", g, " wf_scale=", wf_scale))
            var fwant = align(p_nonzero[0], p_nonzero[1], c, Mode.INFIX, ties=Ties.LEFT, eqx=True)
            _assert_same_full_alignment(f_exact_out[0].value(), fwant, "free budget exact[0]")
            _assert_same_full_alignment(f_exact_out[69].value(), fwant, "free budget exact[69]")
    _ = len(b_refs)
    _ = len(b_qs)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
