"""Tests of `karan.ksw_ties`: KSW2's rule for equal alignments over karan's costs.

Over minimap2's scores turned to costs (a substitution `2 (a + b)`, a gap `2 q + (2 e + a) k`), the alignment it
writes must be `ksw_extd2`'s, itself minimap2's C byte for byte (see `test_ksw2.mojo`), whatever path guides it."""

from std.random import random_ui64, seed
from std.testing import assert_equal, assert_true, TestSuite

from karan import Aligner, Alignment, Band, Costs, Mode, Ties, align, alignments
from karan.cigar import run_length, run_letter, runs_of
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
