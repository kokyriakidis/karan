"""Adversarial boundary, contract, sentinel, tie-breaking, non-UTF-8, and GPU/CPU parity tests for karan."""

from std.testing import TestSuite, assert_equal, assert_true

from karan.cigar import text_of
from karan import (
    Aligner,
    Alignment,
    Band,
    Costs,
    ErrorKind,
    Mode,
    Placement,
    Scoring,
    Seed,
    Ties,
    align,
    alignments,
    distance,
    distances,
    local_scores,
    score,
    scores,
    search,
)
from karan.cigar import cigar_runs
from karan.errors import AlignmentError
from oracle import ENDS, Model, check_alignment, optimum, priced, rule_span


def _pseudo_dna(n: Int, seed: UInt64) -> List[UInt8]:
    var out = List[UInt8](capacity=n)
    var bases = "ACGT".as_bytes()
    var x = seed
    for _ in range(n):
        x = x * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        out.append(bases[Int((x >> 33) & 3)])
    return out^


def _pseudo_dna_str(n: Int, seed: UInt64) -> String:
    return String(unsafe_from_utf8=_pseudo_dna(n, seed))


def _mutated_bytes(src: List[UInt8], seed: UInt64, sub_pct: Int = 15, indel_pct: Int = 8) -> List[UInt8]:
    var out = List[UInt8](capacity=len(src) + 16)
    var bases = "ACGT".as_bytes()
    var x = seed
    for i in range(len(src)):
        x = x * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        var r = Int((x >> 33) % 100)
        if r < indel_pct // 2:
            continue
        if r < indel_pct:
            out.append(bases[Int((x >> 40) & 3)])
            out.append(src[i])
        elif r < indel_pct + sub_pct:
            var b = bases[Int((x >> 40) & 3)]
            if b == src[i]:
                b = bases[Int(((x >> 40) + 1) & 3)]
            out.append(b)
        else:
            out.append(src[i])
    return out^


def _model_for_costs(costs: Costs, mode: Mode, rlen: Int, qlen: Int) -> Model:
    var del_pieces = List[Tuple[Int, Int]]()
    del_pieces.append((costs.deletion_opening, costs.deletion_extension))
    if costs.deletion_opening2 >= 0:
        del_pieces.append((costs.deletion_opening2, costs.deletion_extension2))
    var ins_pieces = List[Tuple[Int, Int]]()
    ins_pieces.append((costs.opening, costs.extension))
    if costs.opening2 >= 0:
        ins_pieces.append((costs.opening2, costs.extension2))
    var rs = rlen if (mode.kind == Mode.ENDS and (mode.reference_start >= rlen or mode.reference_start > 0)) else 0
    var re = rlen if (mode.kind == Mode.ENDS and (mode.reference_end >= rlen or mode.reference_end > 0)) else 0
    var qs = qlen if (mode.kind == Mode.ENDS and (mode.query_start >= qlen or mode.query_start > 0)) else 0
    var qe = qlen if (mode.kind == Mode.ENDS and (mode.query_end >= qlen or mode.query_end > 0)) else 0
    return Model(
        Model.uniform(0, costs.mismatch),
        del_pieces^,
        ins_pieces^,
        ENDS,
        rs,
        re,
        qs,
        qe,
        False,
        -1_000_000,
        1_000_000,
    )


def _model_for_scoring(scoring: Scoring, mode: Mode, rlen: Int, qlen: Int) -> Model:
    var table = List[Int](length=256 * 256, fill=-1_000_000)
    var ab = scoring.alphabet.as_bytes()
    var k = len(ab)
    for i in range(k):
        for j in range(k):
            table[Int(ab[i]) * 256 + Int(ab[j])] = Int(scoring.substitutions[i * k + j])
    var pieces = List[Tuple[Int, Int]]()
    pieces.append((Int(scoring.gaps.extend) - Int(scoring.gaps.open), -Int(scoring.gaps.extend)))
    var kind = 2 if mode.kind == Mode.SMITH_WATERMAN else ENDS
    return Model(table^, pieces.copy(), pieces^, kind, 0, 0, 0, 0, False, -1_000_000, 1_000_000)


def _gpu_available() -> Bool:
    try:
        var scoring = Scoring.dna()
        _ = score("AC", "CA", scoring, Mode.GLOBAL, placement=Placement.on_gpu(0, 1))
        return True
    except:
        return False


def _verify_raw_cigar(
    reference: Span[UInt8, _],
    query: Span[UInt8, _],
    al: Alignment,
    costs: Costs,
) raises -> Int:
    var parsed = cigar_runs(al.cigar)
    var r = al.reference_start
    var q = al.query_start
    var cost = 0
    for i in range(len(parsed[0])):
        var op = parsed[0][i]
        var n = parsed[1][i]
        assert_true(n > 0)
        if op == UInt8(ord("=")):
            for k in range(n):
                assert_equal(reference[r + k], query[q + k])
            r += n
            q += n
        elif op == UInt8(ord("X")):
            for k in range(n):
                assert_true(reference[r + k] != query[q + k])
            cost += n * costs.mismatch
            r += n
            q += n
        elif op == UInt8(ord("M")):
            for k in range(n):
                if reference[r + k] != query[q + k]:
                    cost += costs.mismatch
            r += n
            q += n
        elif op == UInt8(ord("D")):
            cost += costs.gap(n, True)
            r += n
        elif op == UInt8(ord("I")):
            cost += costs.gap(n, False)
            q += n
        else:
            assert_true(False, "unexpected CIGAR op")
    assert_equal(r, al.reference_end)
    assert_equal(q, al.query_end)
    assert_equal(cost, al.cost)
    return cost


def test_degenerate_lengths_against_oracle() raises:
    """Checks 0, 1, 2, 13, 37, 63, 64, 65, 97, 127, 128, 129 lengths across modes vs oracle."""
    var lengths: List[Int] = [0, 1, 2, 13, 37, 63, 64, 65, 97, 127, 128, 129]
    var cost_list = List[Costs]()
    cost_list.append(Costs.edit())
    cost_list.append(Costs.affine(4, 6, 2))
    var modes = List[Mode]()
    modes.append(Mode.GLOBAL)
    modes.append(Mode.INFIX)
    modes.append(Mode.PREFIX)
    modes.append(Mode.SUFFIX)

    for idx in range(len(lengths)):
        var rlen = lengths[idx]
        var qlen = lengths[(idx * 5 + 3) % len(lengths)]
        var r_str = _pseudo_dna_str(rlen, UInt64(1000 + rlen))
        var q_str = _pseudo_dna_str(qlen, UInt64(2000 + qlen))
        for ci in range(len(cost_list)):
            var c = cost_list[ci]
            for mi in range(len(modes)):
                var m = modes[mi]
                var model = _model_for_costs(c, m, rlen, qlen)
                var opt = optimum(model, r_str, q_str)
                assert_true(Bool(opt))
                var expected_cost = -opt.value()
                var d = distance(r_str, q_str, c, m)
                assert_equal(d, expected_cost)
                var al = align(r_str, q_str, c, m)
                assert_equal(al.cost, expected_cost)
                var p = check_alignment(
                    model,
                    r_str,
                    q_str,
                    al.cigar,
                    al.reference_start,
                    al.reference_end,
                    al.query_start,
                    al.query_end,
                )
                assert_equal(p.cost, expected_cost)

    # Same-length pairs at every boundary length (including 64/65/128/129).
    for l in lengths:
        var r_bytes = _pseudo_dna(l, UInt64(9000 + l))
        var q_bytes = _mutated_bytes(r_bytes, UInt64(7000 + l), sub_pct=10, indel_pct=4)
        var r_str = String(unsafe_from_utf8=r_bytes)
        var q_str = String(unsafe_from_utf8=q_bytes)
        var c = Costs.affine(4, 6, 2)
        var model = _model_for_costs(c, Mode.GLOBAL, l, len(q_bytes))
        var expected_cost = -optimum(model, r_str, q_str).value()
        assert_equal(distance(r_str, q_str, c, Mode.GLOBAL), expected_cost)
        var al = align(r_str, q_str, c, Mode.GLOBAL)
        assert_equal(al.cost, expected_cost)
        _ = check_alignment(
            model,
            r_str,
            q_str,
            al.cigar,
            al.reference_start,
            al.reference_end,
            al.query_start,
            al.query_end,
        )


def test_cost_regimes_against_oracle() raises:
    """Checks unit, linear, affine, two-piece, asymmetric deletions, and mismatch > 2*(open+ext)."""
    var regimes = List[Costs]()
    regimes.append(Costs.edit())
    regimes.append(Costs.linear(3, 2))
    regimes.append(Costs.affine(4, 6, 2))
    regimes.append(Costs.two_piece(4, 6, 2, 24, 1))
    regimes.append(Costs.affine(4, 5, 2).with_deletions(6, 1))
    regimes.append(Costs.two_piece(4, 5, 2, 20, 1).with_deletions(6, 1))
    regimes.append(Costs.affine(20, 2, 1))  # mismatch (20) > 2*(open+ext) (6)

    var refs = List[String]()
    var qrys = List[String]()
    var r0 = _pseudo_dna(48, 111)
    refs.append(String(unsafe_from_utf8=r0))
    qrys.append(String(unsafe_from_utf8=_mutated_bytes(r0, 222, sub_pct=20, indel_pct=12)))
    refs.append("ACGTACGTTTTTTTACGTACGT")
    qrys.append("ACGTACGTACGTACGT")
    refs.append("ACGTACGTACGT")
    qrys.append("ACGTTTTTTTGTACGT")
    refs.append("AAAAATAAAA")
    qrys.append("AAAAACAAAA")

    for ri in range(len(refs)):
        var r_str = refs[ri]
        var q_str = qrys[ri]
        for ci in range(len(regimes)):
            var c = regimes[ci]
            var model = _model_for_costs(c, Mode.GLOBAL, r_str.byte_length(), q_str.byte_length())
            var expected_cost = -optimum(model, r_str, q_str).value()
            assert_equal(distance(r_str, q_str, c, Mode.GLOBAL), expected_cost)
            assert_equal(score(r_str, q_str, c, Mode.GLOBAL), -expected_cost)
            var al = align(r_str, q_str, c, Mode.GLOBAL)
            assert_equal(al.cost, expected_cost)
            var p = check_alignment(
                model,
                r_str,
                q_str,
                al.cigar,
                al.reference_start,
                al.reference_end,
                al.query_start,
                al.query_end,
            )
            assert_equal(p.cost, expected_cost)


def test_extreme_scoring_and_forced_splits() raises:
    """Tests Int8.min/Int8.max cells, 1-letter alphabet, empty zdrop/end_bonus, and max_memory=1024 forced splits."""
    # 1. Int8.min / Int8.max substitution table cells
    var ab = "ACGT"
    var mat = List[Int8](length=16, fill=Int8(-128))
    for i in range(4):
        mat[i * 4 + i] = Int8(127)
    var extreme = Scoring.tabulated(ab, mat^, opening=-4, extension=-2)
    var r_ex = "ACGTACGTACGT"
    var q_ex = "ACGTCCGTACGT"
    var m_glob = _model_for_scoring(extreme, Mode.GLOBAL, r_ex.byte_length(), q_ex.byte_length())
    var m_loc = _model_for_scoring(extreme, Mode.local(), r_ex.byte_length(), q_ex.byte_length())
    var exp_g = optimum(m_glob, r_ex, q_ex).value()
    var exp_l = optimum(m_loc, r_ex, q_ex).value()
    assert_equal(score(r_ex, q_ex, extreme, Mode.GLOBAL), exp_g)
    assert_equal(score(r_ex, q_ex, extreme, Mode.local()), exp_l)
    var al_g = align(r_ex, q_ex, extreme, Mode.GLOBAL)
    var al_l = align(r_ex, q_ex, extreme, Mode.local())
    assert_equal(-al_g.cost, exp_g)
    assert_equal(-al_l.cost, exp_l)
    assert_equal(
        check_alignment(
            m_glob, r_ex, q_ex, al_g.cigar, al_g.reference_start, al_g.reference_end, al_g.query_start, al_g.query_end
        ).score,
        exp_g,
    )
    assert_equal(
        check_alignment(
            m_loc, r_ex, q_ex, al_l.cigar, al_l.reference_start, al_l.reference_end, al_l.query_start, al_l.query_end
        ).score,
        exp_l,
    )

    # 2. 1-letter alphabet
    var mono = Scoring.uniform(2, -1, -2, -1, "A")
    var mono_lens: List[Int] = [0, 1, 10, 70]
    for l1 in mono_lens:
        for l2 in mono_lens:
            var s1 = "A" * l1
            var s2 = "A" * l2
            var mm = _model_for_scoring(mono, Mode.GLOBAL, l1, l2)
            var want = optimum(mm, s1, s2).value()
            assert_equal(score(s1, s2, mono, Mode.GLOBAL), want)
            var al = align(s1, s2, mono, Mode.GLOBAL)
            assert_equal(-al.cost, want)
            assert_equal(
                check_alignment(
                    mm, s1, s2, al.cigar, al.reference_start, al.reference_end, al.query_start, al.query_end
                ).score,
                want,
            )

    # 3. Empty sequences with zdrop / end_bonus
    var ext_scored = Mode.extension(2, zdrop=5, end_bonus=3)
    var ext_zero = Mode.extension(0, zdrop=5, end_bonus=3)
    var c_ext = Costs.affine(4, 2, 1)
    assert_equal(score("", "", c_ext, ext_scored), 0)
    assert_equal(score("ACGT", "", c_ext, ext_scored), 0)
    assert_equal(score("", "ACGT", c_ext, ext_scored), 0)
    assert_equal(score("", "ACGT", c_ext, ext_zero), 0)
    var al_e1 = align("ACGT", "", c_ext, ext_scored)
    assert_equal(al_e1.cigar, "")
    assert_equal(al_e1.cost, 0)
    var al_e2 = align("", "ACGT", c_ext, ext_scored)
    assert_equal(al_e2.cigar, "")
    assert_equal(al_e2.cost, 0)

    # 4. Forced linear-space splits (max_memory=1024) for global and local Scoring
    var dna = Scoring.dna()
    var r_big = _pseudo_dna(96, 555)
    var q_big = _mutated_bytes(r_big, 666, sub_pct=15, indel_pct=10)
    var rs_big = String(unsafe_from_utf8=r_big)
    var qs_big = String(unsafe_from_utf8=q_big)
    var mg = _model_for_scoring(dna, Mode.GLOBAL, len(r_big), len(q_big))
    var ml = _model_for_scoring(dna, Mode.local(), len(r_big), len(q_big))
    var want_g = score(rs_big, qs_big, dna, Mode.GLOBAL)
    var want_l = score(rs_big, qs_big, dna, Mode.local())
    var split_g = align(rs_big, qs_big, dna, Mode.GLOBAL, max_memory=1024)
    var split_l = align(rs_big, qs_big, dna, Mode.local(), max_memory=1024)
    assert_equal(-split_g.cost, want_g)
    assert_equal(-split_l.cost, want_l)
    assert_equal(
        check_alignment(
            mg,
            rs_big,
            qs_big,
            split_g.cigar,
            split_g.reference_start,
            split_g.reference_end,
            split_g.query_start,
            split_g.query_end,
        ).score,
        want_g,
    )
    assert_equal(
        check_alignment(
            ml,
            rs_big,
            qs_big,
            split_l.cigar,
            split_l.reference_start,
            split_l.reference_end,
            split_l.query_start,
            split_l.query_end,
        ).score,
        want_l,
    )


def _assert_unknown_symbol(caught: Bool, kind: ErrorKind, label: String) raises:
    assert_true(caught, String("expected UNKNOWN_SYMBOL for ", label))
    assert_equal(kind, ErrorKind.UNKNOWN_SYMBOL)


def test_sentinel_bytes_refused_everywhere() raises:
    """0xFE and 0xFF must be rejected with UNKNOWN_SYMBOL across distance, align, score, local_scores, distances, alignments, search.
    """
    var sentinels: List[UInt8] = [0xFE, 0xFF]
    for sv in sentinels:
        var bad_bytes: List[UInt8] = [65, 67, sv, 71, 84]
        var ok_bytes: List[UInt8] = [65, 67, 71, 84, 65]
        var bad_str = text_of(Span(bad_bytes))
        var ok_str = String(unsafe_from_utf8=ok_bytes)
        var bad_refs: List[String] = [ok_str, bad_str]
        var ok_refs: List[String] = [ok_str, ok_str]
        var ok_qrys: List[String] = [ok_str, ok_str]
        var bad_qrys: List[String] = [ok_str, bad_str]

        # distance (String and bytes)
        var caught = False
        var kind = ErrorKind.INVALID_ARGUMENT
        try:
            _ = distance(bad_str, ok_str)
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "distance(str)")

        caught = False
        try:
            _ = distance(Span(ok_bytes), Span(bad_bytes))
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "distance(bytes)")

        # align (String and bytes)
        caught = False
        try:
            _ = align(bad_str, ok_str)
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "align(str)")

        caught = False
        try:
            _ = align(Span(ok_bytes), Span(bad_bytes))
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "align(bytes)")

        # score (GLOBAL and local(2))
        caught = False
        try:
            _ = score(bad_str, ok_str, Costs.affine(4, 6, 2), Mode.local(2))
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "score(local)")

        caught = False
        try:
            _ = score(Span(ok_bytes), Span(bad_bytes), Costs.edit(), Mode.GLOBAL)
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "score(bytes global)")

        # local_scores (String and bytes)
        caught = False
        try:
            _ = local_scores(bad_str, ok_str, Costs.affine(4, 6, 2), Mode.local(2))
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "local_scores(str)")

        caught = False
        try:
            _ = local_scores(Span(ok_bytes), Span(bad_bytes), Costs.affine(4, 6, 2), Mode.local(2))
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "local_scores(bytes)")

        # distances (batch, past SIMD lanes -> MUST raise UNKNOWN_SYMBOL)
        var long_ok = "ACGT" * 200
        var long_bad = long_ok + bad_str
        var long_bad_refs: List[String] = [long_ok, long_bad]
        var long_ok_refs: List[String] = [long_ok, long_ok]
        var long_ok_qrys: List[String] = [long_ok, long_ok]
        var long_bad_qrys: List[String] = [long_ok, long_bad]
        caught = False
        var msg = String()
        try:
            _ = distances(long_bad_refs, long_ok_qrys)
        except e:
            caught = True
            msg = String(e)
        assert_true(caught, "expected UNKNOWN_SYMBOL for distances(long ref)")
        assert_true(String(ErrorKind.UNKNOWN_SYMBOL.phrase()) in msg or "0xFE" in msg, msg)

        caught = False
        msg = String()
        try:
            _ = distances(long_ok_refs, long_bad_qrys)
        except e:
            caught = True
            msg = String(e)
        assert_true(caught, "expected UNKNOWN_SYMBOL for distances(long qry)")
        assert_true(String(ErrorKind.UNKNOWN_SYMBOL.phrase()) in msg or "0xFE" in msg, msg)

        # distances (short SIMD-lane batches, edit & affine, ref & qry, including max_cost and >32B tail)
        caught = False
        msg = String()
        try:
            _ = distances(bad_refs, ok_qrys)
        except e:
            caught = True
            msg = String(e)
        assert_true(caught, "expected UNKNOWN_SYMBOL for distances(short ref)")
        assert_true(String(ErrorKind.UNKNOWN_SYMBOL.phrase()) in msg or "0xFE" in msg, msg)

        caught = False
        msg = String()
        try:
            _ = distances(ok_refs, bad_qrys)
        except e:
            caught = True
            msg = String(e)
        assert_true(caught, "expected UNKNOWN_SYMBOL for distances(short qry)")
        assert_true(String(ErrorKind.UNKNOWN_SYMBOL.phrase()) in msg or "0xFE" in msg, msg)

        caught = False
        msg = String()
        try:
            _ = distances(bad_refs, ok_qrys, Costs.affine(4, 6, 2))
        except e:
            caught = True
            msg = String(e)
        assert_true(caught, "expected UNKNOWN_SYMBOL for distances(short affine ref)")
        assert_true(String(ErrorKind.UNKNOWN_SYMBOL.phrase()) in msg or "0xFE" in msg, msg)

        caught = False
        msg = String()
        try:
            _ = distances(ok_refs, bad_qrys, Costs.affine(4, 6, 2))
        except e:
            caught = True
            msg = String(e)
        assert_true(caught, "expected UNKNOWN_SYMBOL for distances(short affine qry)")
        assert_true(String(ErrorKind.UNKNOWN_SYMBOL.phrase()) in msg or "0xFE" in msg, msg)

        # Sentinel past the first 32-byte SIMD chunk (still short enough for SIMD lanes)
        var mid_ok = "ACGT" * 16
        var mid_bad = "ACGT" * 10 + bad_str + "ACGT" * 5
        var mid_bad_refs: List[String] = [mid_ok, mid_bad]
        var mid_ok_qrys: List[String] = [mid_ok, mid_ok]
        caught = False
        msg = String()
        try:
            _ = distances(mid_bad_refs, mid_ok_qrys, max_cost=0)
        except e:
            caught = True
            msg = String(e)
        assert_true(caught, "expected UNKNOWN_SYMBOL for distances(short tail ref, max_cost=0)")
        assert_true(String(ErrorKind.UNKNOWN_SYMBOL.phrase()) in msg or "0xFE" in msg, msg)

        # Exact input-order error semantics when a sentinel pair shares a batch with an out-of-band pair
        var band_refs: List[String] = [ok_str, "AAAA", bad_str]
        var band_qrys: List[String] = [ok_str, "AAAAAAAAAA", ok_str]
        caught = False
        msg = String()
        try:
            _ = distances(band_refs, band_qrys, band=Band(0, 0))
        except e:
            caught = True
            msg = String(e)
        assert_true(caught, "expected band error before later sentinel")
        assert_true(String(ErrorKind.OUTSIDE_BAND.phrase()) in msg or "band" in msg, msg)

        var band_refs_first: List[String] = [bad_str, "AAAA"]
        var band_qrys_first: List[String] = [ok_str, "AAAAAAAAAA"]
        caught = False
        msg = String()
        try:
            _ = distances(band_refs_first, band_qrys_first, band=Band(0, 0))
        except e:
            caught = True
            msg = String(e)
        assert_true(caught, "expected UNKNOWN_SYMBOL before later band error")
        assert_true(String(ErrorKind.UNKNOWN_SYMBOL.phrase()) in msg or "0xFE" in msg, msg)

        # alignments (batch, short edit + short affine SIMD lanes + long affine, ref & qry)
        caught = False
        try:
            _ = alignments(bad_refs, ok_qrys)
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "alignments(short edit ref)")

        caught = False
        try:
            _ = alignments(ok_refs, bad_qrys)
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "alignments(short edit qry)")

        caught = False
        try:
            _ = alignments(bad_refs, ok_qrys, Costs.affine(4, 6, 2))
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "alignments(short affine ref)")

        caught = False
        try:
            _ = alignments(ok_refs, bad_qrys, Costs.affine(4, 6, 2))
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "alignments(short affine qry)")

        caught = False
        try:
            _ = alignments(long_bad_refs, long_ok_qrys, Costs.affine(4, 6, 2))
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "alignments(long affine ref)")

        caught = False
        try:
            _ = alignments(long_ok_refs, long_bad_qrys, Costs.affine(4, 6, 2))
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "alignments(long affine qry)")

        # search (global & local SIMD-lane fast paths, ref & qry, plus >32B tail)
        caught = False
        try:
            _ = search(bad_refs, ok_str, Costs.edit(), Mode.GLOBAL)
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "search(global ref)")

        caught = False
        try:
            _ = search(ok_refs, bad_str, Costs.edit(), Mode.GLOBAL)
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "search(global qry)")

        caught = False
        try:
            _ = search(bad_refs, ok_str, Costs.affine(4, 6, 2), Mode.local(2))
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "search(local ref)")

        caught = False
        try:
            _ = search(ok_refs, bad_str, Costs.affine(4, 6, 2), Mode.local(2))
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "search(local qry)")

        caught = False
        try:
            _ = search(mid_bad_refs, mid_ok, Costs.affine(4, 6, 2), Mode.local(2))
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "search(local tail ref)")

        caught = False
        try:
            _ = search(ok_refs, mid_bad, Costs.affine(4, 6, 2), Mode.local(2))
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "search(local tail qry)")

        # align_seeded (short and long, ref and qry)
        var aligner = Aligner()
        var no_seeds = List[Seed]()
        caught = False
        try:
            _ = aligner.align_seeded(Span(bad_bytes), Span(ok_bytes), Span(no_seeds))
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "align_seeded(short ref)")

        caught = False
        try:
            _ = aligner.align_seeded(Span(ok_bytes), Span(bad_bytes), Span(no_seeds))
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "align_seeded(short qry)")

        var seeded_long_ok = "ACGT" * 300
        var seeded_long_bad = "ACGT" * 299 + bad_str
        caught = False
        try:
            _ = aligner.align_seeded(seeded_long_bad.as_bytes(), seeded_long_ok.as_bytes(), Span(no_seeds))
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "align_seeded(long ref)")

        caught = False
        try:
            _ = aligner.align_seeded(seeded_long_ok.as_bytes(), seeded_long_bad.as_bytes(), Span(no_seeds))
        except e:
            caught = True
            kind = e.kind
        _assert_unknown_symbol(caught, kind, "align_seeded(long qry)")


def test_ties_parity_with_oracle() raises:
    """Verifies Ties.KSW2, Ties.LEFT, Ties.RIGHT exact optimality and free-end rule_span against oracle."""
    var pairs = List[Tuple[String, String]]()
    pairs.append(("ACGTTTTACG", "ACGTTTACG"))
    pairs.append(("ACACACACAC", "ACACACAC"))
    pairs.append(("AAAACAAA", "AAAAGAAA"))
    pairs.append(("TTTTACGTACGTTTTT", "ACGTACGT"))
    pairs.append(("ACGTACGTGGGG", "ACGTACGT"))
    pairs.append(("GGGGACGTACGT", "ACGTACGT"))

    var cost_list = List[Costs]()
    cost_list.append(Costs.edit())
    cost_list.append(Costs.affine(4, 6, 2))
    cost_list.append(Costs.affine(4, 1, 1))

    var modes = List[Mode]()
    modes.append(Mode.GLOBAL)
    modes.append(Mode.INFIX)
    modes.append(Mode.PREFIX)
    modes.append(Mode.SUFFIX)

    var tie_list: List[Ties] = [Ties.KSW2, Ties.LEFT, Ties.RIGHT]

    for pair in pairs:
        var r_str = pair[0]
        var q_str = pair[1]
        for ci in range(len(cost_list)):
            var c = cost_list[ci]
            for mi in range(len(modes)):
                var m = modes[mi]
                var model = _model_for_costs(c, m, r_str.byte_length(), q_str.byte_length())
                var expected_cost = -optimum(model, r_str, q_str).value()
                for ti in range(len(tie_list)):
                    var t = tie_list[ti]
                    var al = align(r_str, q_str, c, m, ties=t)
                    assert_equal(al.cost, expected_cost)
                    var p = check_alignment(
                        model,
                        r_str,
                        q_str,
                        al.cigar,
                        al.reference_start,
                        al.reference_end,
                        al.query_start,
                        al.query_end,
                    )
                    assert_equal(p.cost, expected_cost)
                    var p2 = priced(model, r_str, q_str, al.cigar, (al.reference_start, al.query_start))
                    assert_equal(p2.cost, expected_cost)
                    if m.kind == Mode.ENDS and not m.is_global() and (t == Ties.LEFT or t == Ties.RIGHT):
                        var rs = rule_span(model, r_str, q_str, t == Ties.LEFT)
                        assert_equal(al.reference_start, rs[0])
                        assert_equal(al.reference_end, rs[1])
                        assert_equal(al.query_start, rs[2])
                        assert_equal(al.query_end, rs[3])

    # Specific deterministic left/right placement sanity checks.
    assert_equal(align("ACGTTTTACG", "ACGTTTACG", Costs.affine(4, 6, 2), ties=Ties.LEFT).cigar, "3=1D6=")
    assert_equal(align("ACGTTTTACG", "ACGTTTACG", Costs.affine(4, 6, 2), ties=Ties.RIGHT).cigar, "6=1D3=")
    assert_equal(align("AAAACAAA", "AAAAGAAA", Costs.affine(10, 1, 1), ties=Ties.LEFT).cigar, "4=1D1I3=")
    assert_equal(align("AAAACAAA", "AAAAGAAA", Costs.affine(10, 1, 1), ties=Ties.RIGHT).cigar, "4=1I1D3=")


def test_non_utf8_bytes() raises:
    """Non-UTF-8 bytes (0x80, 0xC3, 0xFD, etc.) work cleanly via byte-span APIs without UTF-8 assertions."""
    var r_bytes: List[UInt8] = [0x80, 0xC3, 0xFD, 0x00, 0x01, 0x7F, 0x80, 0xC3, 0xFD, 0x41, 0x42, 0x43]
    var q_bytes: List[UInt8] = [0x80, 0xC3, 0x00, 0x01, 0x7F, 0x80, 0xC4, 0xFD, 0x41, 0x42, 0x43]
    var costs = Costs.affine(4, 6, 2)

    var d = distance(Span(r_bytes), Span(q_bytes), costs, Mode.GLOBAL)
    var al = align(Span(r_bytes), Span(q_bytes), costs, Mode.GLOBAL)
    assert_equal(al.cost, d)
    assert_equal(_verify_raw_cigar(Span(r_bytes), Span(q_bytes), al, costs), d)

    var sc = score(Span(r_bytes), Span(q_bytes), costs, Mode.local(2))
    var ls = local_scores(Span(r_bytes), Span(q_bytes), costs, Mode.local(2))
    assert_equal(ls.score, sc)
    assert_true(sc > 0)

    # Also test align_seeded on >1024-byte non-UTF-8 buffers containing 0x80, 0xC3, 0xFD.
    var big_r = List[UInt8](capacity=1500)
    var vals: List[UInt8] = [0x80, 0xC3, 0xFD, 0x41, 0x43, 0x47, 0x54]
    for i in range(1500):
        big_r.append(vals[i % len(vals)])
    var big_q = big_r.copy()
    big_q[750] = 0x99
    var seeds = List[Seed]()
    seeds.append(Seed(0, 0, 740, False, False))
    seeds.append(Seed(760, 760, 740, False, False))
    var aln = Aligner(warm=False)
    var opt = aln.align_seeded(Span(big_r), Span(big_q), Span(seeds), costs, Mode.GLOBAL)
    assert_true(Bool(opt))
    var seeded = opt.take()
    assert_equal(seeded.cost, 4)
    assert_equal(_verify_raw_cigar(Span(big_r), Span(big_q), seeded, costs), 4)


def test_gpu_vs_cpu_parity() raises:
    """Checks Metal GPU vs CPU parity when an accelerator is available."""
    if not _gpu_available():
        print("    skipped: no accelerator serves a real alignment here")
        return

    var dna = Scoring.dna()
    var gpu = Placement.on_gpu(0, 4)
    var refs = List[String]()
    var qrys = List[String]()
    for i in range(8):
        var r = _pseudo_dna(16 + i * 19, UInt64(4000 + i))
        var q = _mutated_bytes(r, UInt64(5000 + i), sub_pct=12, indel_pct=8)
        refs.append(String(unsafe_from_utf8=r))
        qrys.append(String(unsafe_from_utf8=q))

    for i in range(len(refs)):
        var cpu_sg = score(refs[i], qrys[i], dna, Mode.GLOBAL)
        var gpu_sg = score(refs[i], qrys[i], dna, Mode.GLOBAL, placement=gpu)
        assert_equal(gpu_sg, cpu_sg)

        var cpu_sl = score(refs[i], qrys[i], dna, Mode.local())
        var gpu_sl = score(refs[i], qrys[i], dna, Mode.local(), placement=gpu)
        assert_equal(gpu_sl, cpu_sl)

        var gpu_ag = align(refs[i], qrys[i], dna, Mode.GLOBAL, placement=gpu)
        assert_equal(-gpu_ag.cost, cpu_sg)

    var cpu_scores = scores(refs, qrys, dna, Mode.GLOBAL)
    var gpu_scores = scores(refs, qrys, dna, Mode.GLOBAL, placement=gpu)
    assert_equal(len(gpu_scores), len(cpu_scores))
    for i in range(len(cpu_scores)):
        assert_equal(gpu_scores[i], cpu_scores[i])

    var cpu_dists = distances(refs, qrys, Costs.edit())
    var gpu_dists = distances(refs, qrys, Costs.edit(), placement=gpu)
    for i in range(len(cpu_dists)):
        assert_equal(gpu_dists[i], cpu_dists[i])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
