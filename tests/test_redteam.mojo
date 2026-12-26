"""Adversarial boundary, contract, sentinel, tie-breaking, non-UTF-8, and GPU/CPU parity tests for karan."""

from std.testing import TestSuite, assert_equal, assert_true

from karan.cigar import text_of
from karan import (
    Aligner,
    Alignment,
    Band,
    Costs,
    ErrorKind,
    LongAligner,
    LongAlignment,
    LongChain,
    LongPreset,
    Mode,
    Placement,
    Scoring,
    Seed,
    Ties,
    align,
    alignments,
    distance,
    distances,
    encode_nt4,
    local_scores,
    name_hash,
    score,
    scores,
    search,
)
from karan.cigar import cigar_runs
from karan.common import FIRST_SENTINEL, SECOND_SENTINEL
from karan.engines import spelled_from_lanes
from karan.cigar import reversed_list
from karan.lane_local import LocalCosts, _target_vector, lane_local_ends, lane_local_scores, local_width
from karan.scored import end_of
from karan.lanes import BLOCK, ByteTexts, SpanTexts, StringTexts, side_by_side
from karan.long_fill import revcomp_into
from karan.errors import AlignmentError
from karan.penalties import ALIGNED, penalties_of
from karan.search_space import SearchSpace
from karan.wavefront import HISTORY_LIMIT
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


def _pseudo_alphabet_bytes(n: Int, seed: UInt64, alphabet: Span[UInt8, _]) -> List[UInt8]:
    var out = List[UInt8](capacity=n)
    var k = len(alphabet)
    var x = seed
    for _ in range(n):
        x = x * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        out.append(alphabet[Int((x >> 33) % UInt64(k))])
    return out^


def _mutate_with_alphabet(
    src: Span[UInt8, _],
    seed: UInt64,
    alphabet: Span[UInt8, _],
    sub_permille: Int,
    indel_permille: Int,
) -> List[UInt8]:
    var out = List[UInt8](capacity=len(src) + 32)
    var k = len(alphabet)
    var x = seed
    for i in range(len(src)):
        x = x * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        var r = Int((x >> 33) % 1000)
        if r < indel_permille // 2:
            continue
        if r < indel_permille:
            out.append(alphabet[Int((x >> 40) % UInt64(k))])
            out.append(src[i])
        elif r < indel_permille + sub_permille:
            var b = alphabet[Int((x >> 40) % UInt64(k))]
            if b == src[i]:
                b = alphabet[Int(((x >> 40) + 1) % UInt64(k))]
            out.append(b)
        else:
            out.append(src[i])
    return out^


def _assert_edit_matches_fresh(
    mut aligner: Aligner,
    ref_b: Span[UInt8, _],
    qry_b: Span[UInt8, _],
    mode: Mode,
    band: Band,
    label: String,
) raises:
    var costs = Costs.edit()
    var d_got = aligner.distance(ref_b, qry_b, costs, mode, band=band)
    var al_got = aligner.align(ref_b, qry_b, costs, mode, band=band)
    var fresh = Aligner(warm=False)
    var d_want = fresh.distance(ref_b, qry_b, costs, mode, band=band)
    var al_want = fresh.align(ref_b, qry_b, costs, mode, band=band)
    assert_equal(d_got, d_want, String(label, " distance"))
    assert_equal(al_got.cost, d_got, String(label, " align.cost==distance"))
    assert_equal(al_got.cost, al_want.cost, String(label, " cost"))
    assert_equal(al_got.reference_start, al_want.reference_start, String(label, " reference_start"))
    assert_equal(al_got.reference_end, al_want.reference_end, String(label, " reference_end"))
    assert_equal(al_got.query_start, al_want.query_start, String(label, " query_start"))
    assert_equal(al_got.query_end, al_want.query_end, String(label, " query_end"))
    assert_equal(al_got.cigar, al_want.cigar, String(label, " cigar"))
    assert_equal(_verify_raw_cigar(ref_b, qry_b, al_got, costs), d_got, String(label, " cigar_verify"))


def test_edit_space_reuse_torture() raises:
    """Tortures EditSpace (Profile + Frontier) reuse on one Aligner across sizes, alphabets, modes, empties, and errors.
    """
    var aligner = Aligner(warm=True)
    var dna = "ACGT".as_bytes()
    var no_band = Band()

    # 1. 20 kbp DNA.
    var ref1 = _pseudo_dna(20_000, 10001)
    var qry1 = _mutate_with_alphabet(Span(ref1), 10002, dna, 6, 4)
    _assert_edit_matches_fresh(aligner, Span(ref1), Span(qry1), Mode.GLOBAL, no_band, "step1_20k_dna")

    # 2. 50 bp extended ASCII / non-ACGT (N, X, R, ...).
    var ext1 = "NXRKMYBWSVHD!?@#".as_bytes()
    var ref2 = _pseudo_alphabet_bytes(50, 10003, ext1)
    var qry2 = _mutate_with_alphabet(Span(ref2), 10004, ext1, 180, 100)
    _assert_edit_matches_fresh(aligner, Span(ref2), Span(qry2), Mode.GLOBAL, no_band, "step2_50bp_ext")

    # 3. 5 kbp Mode.INFIX (unbanded and banded, plus query longer than ref slice).
    var ref3 = _pseudo_dna(7_000, 10005)
    var slice3 = List[UInt8](capacity=5_000)
    for i in range(1_000, 6_000):
        slice3.append(ref3[i])
    var qry3 = _mutate_with_alphabet(Span(slice3), 10006, dna, 8, 6)
    _assert_edit_matches_fresh(aligner, Span(ref3), Span(qry3), Mode.INFIX, no_band, "step3a_5k_infix")
    # Banded around the expected start offset (+1000) with slack.
    _assert_edit_matches_fresh(
        aligner, Span(ref3), Span(qry3), Mode.INFIX, Band(1_000 - 128, 1_000 + 128), "step3b_5k_infix_banded"
    )
    # Reversed orientation (query from end of ref, ref reversed).
    var ref3_rev = List[UInt8](capacity=len(ref3))
    for i in range(len(ref3) - 1, -1, -1):
        ref3_rev.append(ref3[i])
    var qry3_rev = List[UInt8](capacity=len(qry3))
    for i in range(len(qry3) - 1, -1, -1):
        qry3_rev.append(qry3[i])
    _assert_edit_matches_fresh(aligner, Span(ref3_rev), Span(qry3_rev), Mode.INFIX, no_band, "step3c_5k_infix_rev")

    # 4. Empty sequences.
    var empty_b = List[UInt8]()
    var empty_b2 = List[UInt8]()
    _assert_edit_matches_fresh(aligner, Span(empty_b), Span(ref2), Mode.GLOBAL, no_band, "step4a_empty_ref")
    _assert_edit_matches_fresh(aligner, Span(ref2), Span(empty_b), Mode.GLOBAL, no_band, "step4b_empty_qry")
    _assert_edit_matches_fresh(aligner, Span(empty_b), Span(empty_b2), Mode.GLOBAL, no_band, "step4c_both_empty")
    _assert_edit_matches_fresh(aligner, Span(ref2), Span(empty_b), Mode.INFIX, no_band, "step4d_infix_empty_qry")

    # 5. Error: 0xFF sentinel in reference and query for both distance and align.
    var bad_ref = ref2.copy()
    bad_ref[25] = 0xFF
    var caught_d_ref = False
    try:
        _ = aligner.distance(Span(bad_ref), Span(qry2), Costs.edit(), Mode.GLOBAL)
    except e:
        assert_equal(e.kind, ErrorKind.UNKNOWN_SYMBOL)
        caught_d_ref = True
    assert_true(caught_d_ref, "expected UNKNOWN_SYMBOL from distance(bad_ref)")

    var bad_qry = qry2.copy()
    bad_qry[17] = 0xFF
    var caught_a_qry = False
    try:
        _ = aligner.align(Span(ref2), Span(bad_qry), Costs.edit(), Mode.GLOBAL)
    except e:
        assert_equal(e.kind, ErrorKind.UNKNOWN_SYMBOL)
        caught_a_qry = True
    assert_true(caught_a_qry, "expected UNKNOWN_SYMBOL from align(bad_qry)")

    # 6. 10 kbp DNA.
    var ref6 = _pseudo_dna(10_000, 10007)
    var qry6 = _mutate_with_alphabet(Span(ref6), 10008, dna, 8, 6)
    _assert_edit_matches_fresh(aligner, Span(ref6), Span(qry6), Mode.GLOBAL, no_band, "step6_10k_dna")

    # 7. 64/65 bp boundary.
    var b_lens: List[Int] = [64, 65]
    for rlen in b_lens:
        for qlen in b_lens:
            var rb = _pseudo_dna(rlen, UInt64(10100 + rlen * 10 + qlen))
            var qb = _mutate_with_alphabet(Span(rb), UInt64(10200 + rlen * 10 + qlen), dna, 100, 0)
            while len(qb) < qlen:
                qb.append(UInt8(ord("G")))
            while len(qb) > qlen:
                _ = qb.pop()
            _assert_edit_matches_fresh(
                aligner, Span(rb), Span(qb), Mode.GLOBAL, no_band, String("step7_boundary_", rlen, "_", qlen)
            )

    # 8. 10 kbp extended alphabet with DIFFERENT symbols (including non-UTF-8 high bytes, excluding 0xFE/0xFF).
    var ext2: List[UInt8] = [
        0x30,
        0x31,
        0x32,
        0x33,
        0x34,
        0x61,
        0x62,
        0x63,
        0x80,
        0x91,
        0xA2,
        0xB3,
        0xC4,
        0xD5,
        0xE6,
        0xFD,
    ]
    var ref8 = _pseudo_alphabet_bytes(10_000, 10009, Span(ext2))
    var qry8 = _mutate_with_alphabet(Span(ref8), 10010, Span(ext2), 6, 4)
    _assert_edit_matches_fresh(aligner, Span(ref8), Span(qry8), Mode.GLOBAL, no_band, "step8_10k_ext_diff")
    # Sanity check text_of helper works on non-UTF-8 bytes if inspected.
    var sample_text = text_of(Span(ref8)[0:4])
    assert_equal(sample_text.byte_length(), 4)


def _revcomp_nt4(seq: Span[UInt8, _]) -> List[UInt8]:
    var n = len(seq)
    var out = List[UInt8](capacity=n)
    for i in range(n - 1, -1, -1):
        var b = seq[i]
        out.append(UInt8(3) - b if b < 4 else UInt8(4))
    return out^


def _exact_nt4_seeds(
    ref_enc: Span[UInt8, _],
    qry_enc: Span[UInt8, _],
    k: Int,
    step: Int,
) -> List[Seed]:
    var out = List[Seed]()
    var rlen = len(ref_enc)
    var qlen = len(qry_enc)
    var qrc = _revcomp_nt4(qry_enc)
    # Index k-mers by simple direct scan on compact synthetic test sequences (step >= k/2).
    var r_pos = 0
    while r_pos + k <= rlen:
        var q_pos = 0
        while q_pos + k <= qlen:
            var eq_f = True
            var eq_r = True
            for j in range(k):
                var rb = ref_enc[r_pos + j]
                if eq_f and rb != qry_enc[q_pos + j]:
                    eq_f = False
                if eq_r and rb != qrc[q_pos + j]:
                    eq_r = False
                if not eq_f and not eq_r:
                    break
            if eq_f:
                out.append(Seed(r_pos, q_pos, k, False, False))
            if eq_r:
                # Forward-strand query coordinate of the reverse-complement k-mer.
                out.append(Seed(r_pos, qlen - (q_pos + k), k, True, False))
            q_pos += step
        r_pos += step
    return out^


def _assert_long_aligns_equal(
    got: List[LongAlignment],
    want: List[LongAlignment],
    label: String,
) raises:
    assert_equal(len(got), len(want), String(label, " len"))
    for i in range(len(want)):
        var p = String(label, "[", i, "]")
        assert_equal(got[i].reference_start, want[i].reference_start, String(p, " reference_start"))
        assert_equal(got[i].reference_end, want[i].reference_end, String(p, " reference_end"))
        assert_equal(got[i].query_start, want[i].query_start, String(p, " query_start"))
        assert_equal(got[i].query_end, want[i].query_end, String(p, " query_end"))
        assert_equal(got[i].reverse, want[i].reverse, String(p, " reverse"))
        assert_equal(got[i].score, want[i].score, String(p, " score"))
        assert_equal(got[i].dp_max, want[i].dp_max, String(p, " dp_max"))
        assert_equal(got[i].chain_score, want[i].chain_score, String(p, " chain_score"))
        assert_equal(got[i].secondary_score, want[i].secondary_score, String(p, " secondary_score"))
        assert_equal(got[i].mapq, want[i].mapq, String(p, " mapq"))
        assert_equal(got[i].matches, want[i].matches, String(p, " matches"))
        assert_equal(got[i].block_length, want[i].block_length, String(p, " block_length"))
        assert_equal(got[i].primary, want[i].primary, String(p, " primary"))
        assert_equal(got[i].supplementary, want[i].supplementary, String(p, " supplementary"))
        assert_equal(got[i].inversion, want[i].inversion, String(p, " inversion"))
        assert_equal(got[i].cigar_string(), want[i].cigar_string(), String(p, " cigar"))


def _assert_long_chains_equal(
    got: List[LongChain],
    want: List[LongChain],
    label: String,
) raises:
    assert_equal(len(got), len(want), String(label, " len"))
    for i in range(len(want)):
        var p = String(label, "[", i, "]")
        assert_equal(got[i].query_start, want[i].query_start, String(p, " query_start"))
        assert_equal(got[i].query_end, want[i].query_end, String(p, " query_end"))
        assert_equal(got[i].reference_start, want[i].reference_start, String(p, " reference_start"))
        assert_equal(got[i].reference_end, want[i].reference_end, String(p, " reference_end"))
        assert_equal(got[i].reverse, want[i].reverse, String(p, " reverse"))
        assert_equal(got[i].score, want[i].score, String(p, " score"))
        assert_equal(got[i].anchors, want[i].anchors, String(p, " anchors"))
        assert_equal(got[i].primary, want[i].primary, String(p, " primary"))


def _mutate_nt4(src: Span[UInt8, _], seed: UInt64, sub_permille: Int, indel_permille: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=len(src) + 16)
    var x = seed
    for i in range(len(src)):
        x = x * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        var r = Int((x >> 33) % 1000)
        if r < indel_permille // 2:
            continue
        if r < indel_permille:
            out.append(UInt8((x >> 40) & 3))
            out.append(src[i])
        elif r < indel_permille + sub_permille:
            var b = UInt8((x >> 40) & 3)
            if b == src[i]:
                b = (b + 1) & 3
            out.append(b)
        else:
            out.append(src[i])
    return out^


def test_long_aligner_reuse_torture() raises:
    """Tortures LongAligner (ChainSpace, scratch lists, qrev/trev) reuse across forward, revcomp, empty, error, and chains().
    """
    var ref_raw = _pseudo_dna(8_000, 90001)
    var ref_enc = encode_nt4(Span(ref_raw))
    # Duplicate [500..2500) at [4500..6500) with 1% SNPs so reads produce multi-chain primary + secondary alignments.
    var copy_src = List[UInt8](capacity=2_000)
    for i in range(500, 2_500):
        copy_src.append(ref_enc[i])
    var copy_div = _mutate_nt4(Span(copy_src), 90002, 10, 0)
    for i in range(2_000):
        ref_enc[4_500 + i] = copy_div[i]

    var fwd_qry = _mutate_nt4(Span(copy_src), 90003, 4, 4)
    var rev_base = _mutate_nt4(Span(copy_src), 90004, 5, 3)
    var rev_qry = _revcomp_nt4(Span(rev_base))
    var k = 19
    var fwd_seeds = _exact_nt4_seeds(Span(ref_enc), Span(fwd_qry), k, 25)
    var rev_seeds = _exact_nt4_seeds(Span(ref_enc), Span(rev_qry), k, 25)
    var no_seeds = List[Seed]()

    var preset = LongPreset.map_hifi()
    preset.best_n = 5
    preset.pri_ratio = 0.5
    var h_fwd = name_hash("fwd_read")
    var h_rev = name_hash("rev_read")

    var aligner = LongAligner()

    # 1. Forward multi-chain read.
    var f1 = LongAligner()
    var r1_got = aligner.align(Span(ref_enc), Span(fwd_qry), Span(fwd_seeds), preset, h_fwd, 0)
    var r1_want = f1.align(Span(ref_enc), Span(fwd_qry), Span(fwd_seeds), preset, h_fwd, 0)
    assert_true(len(r1_got) >= 2, "expected multi-chain forward alignments")
    _assert_long_aligns_equal(r1_got, r1_want, "step1_fwd")

    # 2. Reverse-complement multi-chain read (exercises qrev/trev).
    var f2 = LongAligner()
    var r2_got = aligner.align(Span(ref_enc), Span(rev_qry), Span(rev_seeds), preset, h_rev, 0)
    var r2_want = f2.align(Span(ref_enc), Span(rev_qry), Span(rev_seeds), preset, h_rev, 0)
    assert_true(len(r2_got) >= 2, "expected multi-chain reverse alignments")
    assert_true(r2_got[0].reverse, "expected reverse primary alignment")
    _assert_long_aligns_equal(r2_got, r2_want, "step2_rev")

    # 3. 0-seed read.
    var f3 = LongAligner()
    var r3_got = aligner.align(Span(ref_enc), Span(fwd_qry), Span(no_seeds), preset, h_fwd, 0)
    var r3_want = f3.align(Span(ref_enc), Span(fwd_qry), Span(no_seeds), preset, h_fwd, 0)
    assert_equal(len(r3_got), 0)
    _assert_long_aligns_equal(r3_got, r3_want, "step3_zero_seeds")

    # 4. Error: invalid nt4 base byte 5 in query.
    var bad_qry = fwd_qry.copy()
    bad_qry[42] = UInt8(5)
    var caught = False
    try:
        _ = aligner.align(Span(ref_enc), Span(bad_qry), Span(fwd_seeds), preset, h_fwd, 0)
    except e:
        assert_equal(e.kind, ErrorKind.UNKNOWN_SYMBOL)
        caught = True
    assert_true(caught, "expected UNKNOWN_SYMBOL for invalid nt4 byte 5")

    # 5. Valid forward read after error.
    var f5 = LongAligner()
    var r5_got = aligner.align(Span(ref_enc), Span(fwd_qry), Span(fwd_seeds), preset, h_fwd, 0)
    var r5_want = f5.align(Span(ref_enc), Span(fwd_qry), Span(fwd_seeds), preset, h_fwd, 0)
    _assert_long_aligns_equal(r5_got, r5_want, "step5_fwd_after_err")

    # 6. Valid chains() call (forward and reverse).
    var f6a = LongAligner()
    var c6a_got = aligner.chains(len(ref_enc), len(fwd_qry), Span(fwd_seeds), preset, h_fwd)
    var c6a_want = f6a.chains(len(ref_enc), len(fwd_qry), Span(fwd_seeds), preset, h_fwd)
    assert_true(len(c6a_got) >= 2, "expected multiple chains")
    _assert_long_chains_equal(c6a_got, c6a_want, "step6a_chains_fwd")

    var f6b = LongAligner()
    var c6b_got = aligner.chains(len(ref_enc), len(rev_qry), Span(rev_seeds), preset, h_rev)
    var c6b_want = f6b.chains(len(ref_enc), len(rev_qry), Span(rev_seeds), preset, h_rev)
    _assert_long_chains_equal(c6b_got, c6b_want, "step6b_chains_rev")

    # 7. Valid reverse read after chains().
    var f7 = LongAligner()
    var r7_got = aligner.align(Span(ref_enc), Span(rev_qry), Span(rev_seeds), preset, h_rev, 0)
    var r7_want = f7.align(Span(ref_enc), Span(rev_qry), Span(rev_seeds), preset, h_rev, 0)
    _assert_long_aligns_equal(r7_got, r7_want, "step7_rev_after_chains")


def _score_acgt_cigar(
    ref_b: Span[UInt8, _],
    qry_b: Span[UInt8, _],
    al: Alignment,
    mat: Span[Int8, _],
    opening: Int,
    extension: Int,
) -> Int:
    """Independently rescores an ACGT affine-gap alignment from its raw CIGAR and bounds."""
    var ri = al.reference_start
    var qi = al.query_start
    var runs = cigar_runs(al.cigar)
    var ops = runs[0].copy()
    var lens = runs[1].copy()
    var total = 0
    for k in range(len(ops)):
        var op = ops[k]
        var count = lens[k]
        if op == UInt8(ord("=")) or op == UInt8(ord("X")) or op == UInt8(ord("M")):
            for _ in range(count):
                var a = _acgt_idx(ref_b[ri])
                var b = _acgt_idx(qry_b[qi])
                total += Int(mat[a * 4 + b])
                ri += 1
                qi += 1
        elif op == UInt8(ord("D")):
            total += opening + count * extension
            ri += count
        elif op == UInt8(ord("I")):
            total += opening + count * extension
            qi += count
    if ri != al.reference_end or qi != al.query_end:
        return Int.min
    return total


def _acgt_idx(b: UInt8) -> Int:
    if b == UInt8(ord("A")):
        return 0
    if b == UInt8(ord("C")):
        return 1
    if b == UInt8(ord("G")):
        return 2
    return 3


def _check_local_scoring_case(
    ref_s: String,
    qry_s: String,
    scoring: Scoring,
    mat: Span[Int8, _],
    opening: Int,
    extension: Int,
    label: String,
    check_oracle: Bool = False,
) raises:
    var ref_b = ref_s.as_bytes()
    var qry_b = qry_s.as_bytes()
    var al = align(ref_s, qry_s, scoring, Mode.local())
    var sc = score(ref_s, qry_s, scoring, Mode.local())
    assert_equal(al.score, sc, String(label, " al.score==score"))
    assert_equal(-al.cost, al.score, String(label, " -al.cost==al.score"))
    assert_true(0 <= al.reference_start and al.reference_start <= al.reference_end, String(label, " r_order"))
    assert_true(al.reference_end <= len(ref_b), String(label, " r_end"))
    assert_true(0 <= al.query_start and al.query_start <= al.query_end, String(label, " q_order"))
    assert_true(al.query_end <= len(qry_b), String(label, " q_end"))
    assert_equal(
        _score_acgt_cigar(ref_b, qry_b, al, mat, opening, extension),
        al.score,
        String(label, " cigar_rescore"),
    )
    if al.score == 0:
        assert_equal(al.cigar, "", String(label, " zero_score_empty_cigar"))
        assert_equal(al.reference_start, al.reference_end, String(label, " zero_score_rspan"))
        assert_equal(al.query_start, al.query_end, String(label, " zero_score_qspan"))
    if check_oracle:
        var m = _model_for_scoring(scoring, Mode.local(), len(ref_b), len(qry_b))
        var want = optimum(m, ref_s, qry_s).value()
        assert_equal(sc, want, String(label, " oracle_score"))
        var chk = check_alignment(
            m, ref_s, qry_s, al.cigar, al.reference_start, al.reference_end, al.query_start, al.query_end
        )
        assert_equal(chk.score, want, String(label, " oracle_check_score"))


def test_multistrip_local_and_reach_back_torture() raises:
    """Torture-tests multi-strip `Scoring` local alignment and `reach_back` tie-breaking across both
    Int16 (narrow) and Int32 (wide) non-uniform substitution matrices, short oracle cases, 4,000 bp
    multi-strip pairs with planted identical islands, asymmetric lengths, and empty sequences."""
    var ab = "ACGT"
    # Narrow (Int16) non-uniform asymmetric matrix.
    var mat_narrow: List[Int8] = [
        6,
        -2,
        -5,
        -3,
        -2,
        7,
        -6,
        -3,
        -5,
        -6,
        5,
        -2,
        -3,
        -3,
        -2,
        8,
    ]
    var sc_narrow = Scoring.tabulated(ab, mat_narrow.copy(), opening=-4, extension=-2)

    # Wide (Int32) non-uniform matrix: at 4,000 bp high-scoring matches exceed Int16.max (32,767).
    var mat_wide: List[Int8] = [
        120,
        -90,
        -110,
        -85,
        -90,
        125,
        -105,
        -95,
        -110,
        -105,
        118,
        -88,
        -85,
        -95,
        -88,
        127,
    ]
    var sc_wide = Scoring.tabulated(ab, mat_wide.copy(), opening=-30, extension=-15)

    # 1. Short cases checked directly against exact oracle DP.
    var short_cases = List[Tuple[String, String]]()
    short_cases.append(("", ""))
    short_cases.append(("", "ACGT"))
    short_cases.append(("ACGT", ""))
    short_cases.append(("A", "A"))
    short_cases.append(("A", "C"))
    short_cases.append(("AAAA", "TTTT"))
    # Identical high-scoring islands forcing reach_back and end-cell ties.
    var island_s = "ACGTACGTCCGG"
    short_cases.append(("TTTT" + island_s + "TTTT" + island_s + "TTTT", "GGGG" + island_s + "GGGG"))
    short_cases.append((island_s + "TT" + island_s, "CC" + island_s + "AA" + island_s))
    for i in range(len(short_cases)):
        var rs = short_cases[i][0]
        var qs = short_cases[i][1]
        _check_local_scoring_case(rs, qs, sc_narrow, Span(mat_narrow), -4, -2, String("short_n_", i), True)
        _check_local_scoring_case(rs, qs, sc_wide, Span(mat_wide), -30, -15, String("short_w_", i), True)

    # 2. 4,000 bp multi-strip pairs (4+ strips for Int16, 7+ strips for Int32).
    var r4k = _pseudo_dna(4_000, 77001)
    var q4k_div = _mutated_bytes(r4k, 77002, sub_pct=20, indel_pct=6)
    var r4k_s = text_of(Span(r4k))
    var q4k_div_s = text_of(Span(q4k_div))
    _check_local_scoring_case(r4k_s, q4k_div_s, sc_narrow, Span(mat_narrow), -4, -2, "4k_div_narrow")
    _check_local_scoring_case(r4k_s, q4k_div_s, sc_wide, Span(mat_wide), -30, -15, "4k_div_wide")

    # Plant two identical 220 bp islands in distinct strips (rows 620 and 2,520) so reach_back and
    # swept_cells must break exact multi-strip ties consistently.
    var island = _pseudo_dna(220, 77003)
    var r_tie = _pseudo_dna(4_000, 77004)
    var q_tie = _pseudo_dna(4_000, 77005)
    for k in range(220):
        r_tie[620 + k] = island[k]
        r_tie[2_520 + k] = island[k]
        q_tie[900 + k] = island[k]
        q_tie[2_900 + k] = island[k]
    var r_tie_s = text_of(Span(r_tie))
    var q_tie_s = text_of(Span(q_tie))
    _check_local_scoring_case(r_tie_s, q_tie_s, sc_narrow, Span(mat_narrow), -4, -2, "4k_tie_narrow")
    _check_local_scoring_case(r_tie_s, q_tie_s, sc_wide, Span(mat_wide), -30, -15, "4k_tie_wide")

    # High-score 4,000 bp near-identical pair guarantees Int32 overflow-avoiding wide multi-strip path (> 32,767).
    var q4k_hi = _mutated_bytes(r4k, 77006, sub_pct=1, indel_pct=0)
    var q4k_hi_s = text_of(Span(q4k_hi))
    var al_hi_w = align(r4k_s, q4k_hi_s, sc_wide, Mode.local())
    assert_true(al_hi_w.score > 32_767, String("expected >Int16.max wide local score, got ", al_hi_w.score))
    _check_local_scoring_case(r4k_s, q4k_hi_s, sc_wide, Span(mat_wide), -30, -15, "4k_hi_wide")

    # Verify cross-path consistency (1 vs 4 CPU threads, max_memory=1024).
    var al_w1 = align(r_tie_s, q_tie_s, sc_narrow, Mode.local(), placement=Placement.on_cpu(1))
    var al_f1 = align(r_tie_s, q_tie_s, sc_narrow, Mode.local(), placement=Placement.on_cpu(4))
    assert_equal(al_w1.score, al_f1.score)
    assert_equal(al_w1.reference_start, al_f1.reference_start)
    assert_equal(al_w1.reference_end, al_f1.reference_end)
    assert_equal(al_w1.query_start, al_f1.query_start)
    assert_equal(al_w1.query_end, al_f1.query_end)
    assert_equal(al_w1.cigar, al_f1.cigar)
    var al_mem = align(r_tie_s, q_tie_s, sc_narrow, Mode.local(), max_memory=1024)
    assert_equal(al_mem.score, al_f1.score)
    assert_equal(al_mem.reference_start, al_f1.reference_start)
    assert_equal(al_mem.reference_end, al_f1.reference_end)
    assert_equal(al_mem.query_start, al_f1.query_start)
    assert_equal(al_mem.query_end, al_f1.query_end)
    assert_equal(al_mem.cigar, al_f1.cigar)

    var batch_r: List[String] = [r_tie_s, r4k_s]
    var batch_q: List[String] = [q_tie_s, q4k_hi_s]
    var b1 = alignments(batch_r, batch_q, sc_wide, Mode.local(), placement=Placement.on_cpu(1))
    var b4 = alignments(batch_r, batch_q, sc_wide, Mode.local(), placement=Placement.on_cpu(4))
    for idx in range(2):
        assert_equal(b4[idx].score, b1[idx].score)
        assert_equal(b4[idx].reference_start, b1[idx].reference_start)
        assert_equal(b4[idx].reference_end, b1[idx].reference_end)
        assert_equal(b4[idx].query_start, b1[idx].query_start)
        assert_equal(b4[idx].query_end, b1[idx].query_end)
        assert_equal(b4[idx].cigar, b1[idx].cigar)

    # 3. Asymmetric lengths & empty sequences against 4,000 bp.
    var s600 = text_of(Span(_pseudo_dna(600, 77007)))
    var all_a = "A" * 4_000
    var all_t = "T" * 4_000
    _check_local_scoring_case(r4k_s, s600, sc_narrow, Span(mat_narrow), -4, -2, "asym_4k_600_n")
    _check_local_scoring_case(s600, r4k_s, sc_narrow, Span(mat_narrow), -4, -2, "asym_600_4k_n")
    _check_local_scoring_case(r4k_s, s600, sc_wide, Span(mat_wide), -30, -15, "asym_4k_600_w")
    _check_local_scoring_case(s600, r4k_s, sc_wide, Span(mat_wide), -30, -15, "asym_600_4k_w")
    _check_local_scoring_case(r4k_s, "G", sc_narrow, Span(mat_narrow), -4, -2, "asym_4k_1_n")
    _check_local_scoring_case("G", r4k_s, sc_narrow, Span(mat_narrow), -4, -2, "asym_1_4k_n")
    _check_local_scoring_case(r4k_s, "", sc_narrow, Span(mat_narrow), -4, -2, "asym_4k_0_n")
    _check_local_scoring_case("", r4k_s, sc_narrow, Span(mat_narrow), -4, -2, "asym_0_4k_n")
    _check_local_scoring_case(all_a, all_t, sc_narrow, Span(mat_narrow), -4, -2, "all_mismatch_4k_n")
    _check_local_scoring_case(all_a, all_t, sc_wide, Span(mat_wide), -30, -15, "all_mismatch_4k_w")


def test_band_doubling_reuse_torture() raises:
    """Tortures `band_doubling` reuse of `EditSpace.frontier` and `EditSpace.bounds` on a single
    `Aligner(warm=True)`, alternating 1% divergent 20 kbp -> 25% divergent 10 kbp -> extended alphabet
    with N/X -> 1 bp -> 20 kbp, asserting bit-exact equivalence against fresh `Aligner(warm=False)`."""
    var aligner = Aligner(warm=True)
    var dna = "ACGT".as_bytes()
    var dna_nx = "ACGTNX".as_bytes()
    var no_band = Band()

    # 1. 1% divergent 20 kbp DNA.
    var r1 = _pseudo_dna(20_000, 88001)
    var q1 = _mutate_with_alphabet(Span(r1), 88002, dna, 6, 4)
    _assert_edit_matches_fresh(aligner, Span(r1), Span(q1), Mode.GLOBAL, no_band, "bd_step1_20k_1pct")

    # 2. 25% divergent 10 kbp DNA (forces multi-round band_doubling, growing frontier & bounds).
    var r2 = _pseudo_dna(10_000, 88003)
    var q2 = _mutate_with_alphabet(Span(r2), 88004, dna, 180, 70)
    _assert_edit_matches_fresh(aligner, Span(r2), Span(q2), Mode.GLOBAL, no_band, "bd_step2_10k_25pct")

    # 3. Extended alphabet with N/X (short and medium).
    var r3a = _pseudo_alphabet_bytes(2_500, 88005, dna_nx)
    var q3a = _mutate_with_alphabet(Span(r3a), 88006, dna_nx, 120, 50)
    _assert_edit_matches_fresh(aligner, Span(r3a), Span(q3a), Mode.GLOBAL, no_band, "bd_step3a_2500_nx")

    var r3b = "ACGTNXACGTNX".as_bytes()
    var q3b = "ACGXNTACGNXT".as_bytes()
    _assert_edit_matches_fresh(aligner, r3b, q3b, Mode.GLOBAL, no_band, "bd_step3b_12_nx")

    # 4. 1 bp sequences (match, mismatch, extended symbol).
    _assert_edit_matches_fresh(aligner, "A".as_bytes(), "A".as_bytes(), Mode.GLOBAL, no_band, "bd_step4a_1bp_eq")
    _assert_edit_matches_fresh(aligner, "A".as_bytes(), "C".as_bytes(), Mode.GLOBAL, no_band, "bd_step4b_1bp_ne")
    _assert_edit_matches_fresh(aligner, "N".as_bytes(), "X".as_bytes(), Mode.GLOBAL, no_band, "bd_step4c_1bp_nx")

    # 5. Back to 20 kbp DNA (1% divergent, then tail-clustered errors forcing retry on reused buffers).
    var r5 = _pseudo_dna(20_000, 88007)
    var q5 = _mutate_with_alphabet(Span(r5), 88008, dna, 6, 4)
    _assert_edit_matches_fresh(aligner, Span(r5), Span(q5), Mode.GLOBAL, no_band, "bd_step5a_20k_1pct")

    var r5b = _pseudo_dna(20_000, 88009)
    var q5b = r5b.copy()
    var tail_mut = _mutate_with_alphabet(Span(r5b)[17_500:20_000], 88010, dna, 220, 80)
    var q5b_tail = List[UInt8](capacity=17_500 + len(tail_mut))
    for i in range(17_500):
        q5b_tail.append(q5b[i])
    for b in tail_mut:
        q5b_tail.append(b)
    _assert_edit_matches_fresh(aligner, Span(r5b), Span(q5b_tail), Mode.GLOBAL, no_band, "bd_step5b_20k_tail")

    # 6. Empty pair after heavy multi-round reuse.
    _assert_edit_matches_fresh(aligner, "".as_bytes(), "".as_bytes(), Mode.GLOBAL, no_band, "bd_step6_empty")


def _assert_same_aln(got: Alignment, want: Alignment, label: String) raises:
    assert_equal(got.cost, want.cost, String(label, " cost"))
    assert_equal(got.score, want.score, String(label, " score"))
    assert_equal(got.reference_start, want.reference_start, String(label, " ref_start"))
    assert_equal(got.reference_end, want.reference_end, String(label, " ref_end"))
    assert_equal(got.query_start, want.query_start, String(label, " qry_start"))
    assert_equal(got.query_end, want.query_end, String(label, " qry_end"))
    assert_equal(got.cigar, want.cigar, String(label, " cigar"))


def test_spelled_from_lanes_and_ksw_rewrite_torture() raises:
    """Torture-tests `spelled_from_lanes` / `ksw_rewrite` unique-path guards and fallbacks:
    0-edit exact matches, 0-indel pairs with `cost < gap(1,T)+gap(1,F)` and `cost >= gap(1,T)+gap(1,F)`
    (including custom costs where `1D+1I == 2X`), asymmetric gap costs, multi-indel ties, and
    `Mode.INFIX` / `Mode.ends_free` / `Mode.GLOBAL` under `KSW2` / `LEFT` / `RIGHT`, asserting exact
    parity between batched `alignments(...)`, single-pair `align(...)`, and direct `spelled_from_lanes`."""
    var refs = List[String]()
    var qs = List[String]()

    # Exact match (0 edits)
    refs.append("ACGTACGTACGTACGT")
    qs.append("ACGTACGTACGTACGT")
    # 1 mismatch (0 indels, cost < gap(1,T)+gap(1,F))
    refs.append("ACGTACGTACGTACGT")
    qs.append("ACGTACGCACGTACGT")
    # 2 mismatches where 1D+1I competes directly with 2X (AC vs CA flanked by anchors)
    refs.append("GGACGG")
    qs.append("GGCAGG")
    refs.append("ACGTACGTACGTACGT")
    qs.append("ACGTACGTAGTCACGT")
    # 3 mismatches (cost > gap(1,T)+gap(1,F))
    refs.append("ACGTACGTACGTACGT")
    qs.append("ATGTACGCACGTACAT")
    # Multi-indel ties: homopolymer & tandem repeat shifts
    refs.append("AAAAAAAACCCCCCCC")
    qs.append("AAAAAAACCCCCCC")
    refs.append("ATATATATATATATAT")
    qs.append("ATATATATATAT")
    refs.append("ACACACACACACACAC")
    qs.append("ACACACACGTACACAC")
    # Mixed indels & swaps with flanking sequence for INFIX / ends_free
    refs.append("TTTTGGGGACGTACGTAAAACCCC")
    qs.append("ACGTGCATACGT")
    refs.append("CCCGTTACACGTTACGGAAACCC")
    qs.append("TTAGCACGTACG")
    # Asymmetric indel-rich pair
    refs.append("ACGTACGTACGTACGTACGT")
    qs.append("ACGTTACGTTACG")
    refs.append("ACGTTACGTTACG")
    qs.append("ACGTACGTACGTACGTACGT")
    # Multiple spaced 2X swaps
    refs.append("TTACGGTTACGGTACGTT")
    qs.append("TTGCAGTTGCAAGTACTT")
    # Short boundary pairs
    refs.append("AC")
    qs.append("CA")
    refs.append("A")
    qs.append("A")
    refs.append("A")
    qs.append("C")

    var cost_names: List[String] = [
        "edit",
        "lin_4_4_2eq2x",
        "aff_4_2_2_2eq2x",
        "aff_3_1_2_2eq2x",
        "aff_5_1_4_2eq2x",
        "tp_4_2_2_6_1_2eq2x",
        "asym_del_cheap_2eq2x",
        "asym_ins_cheap_2eq2x",
        "asym_del_very_cheap",
        "asym_ins_very_cheap",
        "asym_5_4_2_d2_1",
        "asym_twopiece",
    ]
    var costs_list: List[Costs] = [
        Costs.edit(),
        Costs.linear(4, 4),
        Costs.affine(4, 2, 2),
        Costs.affine(3, 1, 2),
        Costs.affine(5, 1, 4),
        Costs.two_piece(4, 2, 2, 6, 1),
        Costs.affine(4, 3, 2).with_deletions(1, 2),
        Costs.affine(4, 1, 2).with_deletions(3, 2),
        Costs.affine(6, 5, 2).with_deletions(1, 1),
        Costs.affine(6, 1, 1).with_deletions(5, 2),
        Costs.affine(5, 4, 2).with_deletions(2, 1),
        Costs.two_piece(6, 2, 3, 7, 1).with_deletions(1, 2, 5, 1),
    ]

    var mode_names: List[String] = [
        "GLOBAL",
        "INFIX",
        "ends_free_6_6_2_2",
        "ends_free_8_0_0_4",
    ]
    var modes: List[Mode] = [
        Mode.GLOBAL,
        Mode.INFIX,
        Mode.ends_free(reference_start=6, reference_end=6, query_start=2, query_end=2),
        Mode.ends_free(reference_start=8, reference_end=0, query_start=0, query_end=4),
    ]

    var tie_names: List[String] = ["KSW2", "LEFT", "RIGHT"]
    var tie_rules: List[Ties] = [Ties.KSW2, Ties.LEFT, Ties.RIGHT]

    for c_idx in range(len(costs_list)):
        var c = costs_list[c_idx]
        var cname = cost_names[c_idx]
        for m_idx in range(len(modes)):
            var m = modes[m_idx]
            var mname = mode_names[m_idx]
            for t_idx in range(len(tie_rules)):
                var rule = tie_rules[t_idx]
                var tname = tie_names[t_idx]
                for eqx_flag in [True, False]:
                    var b1 = alignments(refs, qs, c, m, ties=rule, eqx=eqx_flag, threads=1)
                    var b4 = alignments(refs, qs, c, m, ties=rule, eqx=eqx_flag, threads=4)
                    assert_equal(len(b1), len(refs))
                    assert_equal(len(b4), len(refs))
                    for i in range(len(refs)):
                        var single = align(refs[i], qs[i], c, m, ties=rule, eqx=eqx_flag)
                        var lbl = String(cname, " ", mname, " ", tname, " eqx=", eqx_flag, " i=", i)
                        _assert_same_aln(b1[i], single, String("b1 ", lbl))
                        _assert_same_aln(b4[i], single, String("b4 ", lbl))

    # Direct `spelled_from_lanes` torture for 0-indel diagonal lane moves under `Ties.KSW2`:
    # verifies exact-match skip, `cost < gap(1,T)+gap(1,F)` unique-path skip, AND that
    # `cost == gap(1,T)+gap(1,F)` (`1D+1I == 2X`) is NOT wrongly skipped!
    var diag_pairs_r: List[String] = ["ACGTACGT", "ACGTACGT", "GGACGG", "AC", "ACGTACGT"]
    var diag_pairs_q: List[String] = ["ACGTACGT", "ACGTGCGT", "GGCAGG", "CA", "ATGCAGGT"]
    var diag_mismatches: List[Int] = [0, 1, 2, 2, 3]
    var diag_costs: List[Costs] = [
        Costs.edit(),
        Costs.linear(4, 4),
        Costs.affine(4, 2, 2),
        Costs.affine(3, 1, 2),
        Costs.affine(4, 3, 2).with_deletions(1, 2),
        Costs.affine(4, 1, 2).with_deletions(3, 2),
        Costs.two_piece(4, 2, 2, 6, 1),
    ]
    var diag_cnames: List[String] = [
        "edit",
        "lin_4_4",
        "aff_4_2_2",
        "aff_3_1_2",
        "asym_del_2eq2x",
        "asym_ins_2eq2x",
        "tp_4_2_2_6_1",
    ]
    var space = SearchSpace()
    var saw_eq_threshold = False
    for c_idx in range(len(diag_costs)):
        var c = diag_costs[c_idx]
        var pen = penalties_of(c)
        var one_del_ins = c.gap(1, True) + c.gap(1, False)
        for p_idx in range(len(diag_pairs_r)):
            var r_s = diag_pairs_r[p_idx]
            var q_s = diag_pairs_q[p_idx]
            var n = r_s.byte_length()
            var mm = diag_mismatches[p_idx]
            var diag_cost = mm * c.mismatch
            if diag_cost == one_del_ins and mm == 2:
                saw_eq_threshold = True
            for eqx_flag in [True, False]:
                var moves = List[UInt8](length=n, fill=UInt8(ALIGNED))
                var span_arr: Array[Int, 4] = [0, n, 0, n]
                var spelled = spelled_from_lanes(
                    r_s.as_bytes(),
                    q_s.as_bytes(),
                    diag_cost,
                    moves^,
                    span_arr.unsafe_ptr(),
                    pen,
                    c,
                    Mode.GLOBAL,
                    Band(),
                    Ties.KSW2,
                    eqx_flag,
                    HISTORY_LIMIT,
                    space,
                )
                assert_true(Bool(spelled), "spelled_from_lanes should succeed")
                var got = spelled.value().copy()
                var want = align(r_s, q_s, c, Mode.GLOBAL, ties=Ties.KSW2, eqx=eqx_flag)
                var lbl = String("direct ", diag_cnames[c_idx], " p=", p_idx, " eqx=", eqx_flag)
                _assert_same_aln(got, want, lbl)
    assert_true(saw_eq_threshold, "expected custom costs hitting exact 1D+1I == 2X threshold")


def _repeat_byte(b: UInt8, n: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=n)
    for _ in range(n):
        out.append(b)
    return out^


def _pack_byte_texts(items: List[List[UInt8]]) -> Tuple[List[UInt8], List[Int]]:
    var buf = List[UInt8]()
    var starts = List[Int](capacity=len(items) + 1)
    starts.append(0)
    for i in range(len(items)):
        for b in items[i]:
            buf.append(b)
        starts.append(len(buf))
    return (buf^, starts^)


def _verify_lane_local_batch(
    refs: List[String],
    qs: List[String],
    costs: LocalCosts,
    api_costs: Costs,
    match_score: Int,
    label: String,
) raises:
    var n = len(refs)
    var scores_out = List[Int32](length=n, fill=-1)
    var settled = List[Bool](length=n, fill=False)
    var count = lane_local_scores(
        n,
        StringTexts.of(refs),
        StringTexts.of(qs),
        costs,
        (FIRST_SENTINEL, SECOND_SENTINEL),
        1,
        scores_out.unsafe_ptr(),
        settled.unsafe_ptr(),
    )
    assert_equal(count, n, String(label, " settled count"))
    var mode = Mode.local(match_score)
    for i in range(n):
        assert_true(settled[i], String(label, " settled[", i, "]"))
        var want = score(refs[i], qs[i], api_costs, mode)
        assert_equal(Int(scores_out[i]), want, String(label, " i=", i))


def _make_exact_score_pair(target_score: Int, hit: Int) -> Tuple[String, String]:
    """Build an ACGT pair whose optimal local score under `Costs.edit()`/`Costs.affine(1,6,2)` is exact."""
    if target_score == 0:
        return ("AAAA", "CCCC")
    if hit == 1:
        var s = "A" * target_score
        return (s, s)
    # hit == 2 with mismatch == 1 (open+ext >= 7 so no gap beats a mismatch or stop):
    # even 2k: k exact matches; odd 2k+1: (k) matches + 1 mismatch + 1 match = 2k - 1 + 2 = 2k + 1.
    if target_score % 2 == 0:
        var s = "A" * (target_score // 2)
        return (s, s)
    var left_n = (target_score - 1) // 2
    if left_n == 0:
        # With hit=2 and mismatch=1, minimum positive local score is 2 (no pair scores 1).
        return ("AAAA", "CCCC")
    var r = String("A" * left_n, "C", "A")
    var q = String("A" * left_n, "G", "A")
    return (r, q)


def test_lane_local_u8_boundary_and_gate_torture() raises:
    """Torture-tests `lane_local` unsigned 8-bit SWIPE: exact scores 0/1/253/254/255/256/500,
    both adaptive group-0 gate branches (<50% vs >=50% settling, including exact 31/64 vs 32/64),
    1-piece and 2-piece local costs, and 0xFE/0xFF sentinel refusal in the uint8 stage."""
    # 1. Exact boundary scores: 0, 1, 253, 254 (exact u8), 255, 256, 500 (int16 fallback).
    var boundary_targets: List[Int] = [0, 1, 253, 254, 255, 256, 500]
    var c_edit = Costs.edit()
    var lc_edit = LocalCosts.of(c_edit, 1)
    var b_refs = List[String]()
    var b_qs = List[String]()
    for t in boundary_targets:
        var p = _make_exact_score_pair(t, 1)
        b_refs.append(p[0])
        b_qs.append(p[1])
    # Also include empty pair.
    b_refs.append("")
    b_qs.append("")
    _verify_lane_local_batch(b_refs, b_qs, lc_edit, c_edit, 1, "u8_boundary_hit1")
    for idx in range(len(boundary_targets)):
        assert_equal(
            score(b_refs[idx], b_qs[idx], c_edit, Mode.local(1)),
            boundary_targets[idx],
            String("expected exact target score ", boundary_targets[idx]),
        )

    # Same boundaries under hit=2, mismatch=1, affine gap (exact 0, 2, 253, 254, 255, 256, 500).
    var c_aff = Costs.affine(1, 6, 2)
    var lc_aff = LocalCosts.of(c_aff, 2)
    var aff_targets: List[Int] = [0, 2, 253, 254, 255, 256, 500]
    var a_refs = List[String]()
    var a_qs = List[String]()
    for t in aff_targets:
        var p = _make_exact_score_pair(t, 2)
        a_refs.append(p[0])
        a_qs.append(p[1])
    _verify_lane_local_batch(a_refs, a_qs, lc_aff, c_aff, 2, "u8_boundary_hit2")
    for idx in range(len(aff_targets)):
        assert_equal(
            score(a_refs[idx], a_qs[idx], c_aff, Mode.local(2)),
            aff_targets[idx],
            String("expected exact hit=2 target score ", aff_targets[idx]),
        )

    # 2. Adaptive group-0 gate branches: exact 31/64 (<50% -> early fallthrough to int16)
    #    vs 32/64 (>=50% -> continues sweeping group 1 in u8), for BOTH 1-piece and 2-piece costs.
    var c_two = Costs.two_piece(4, 4, 2, 24, 1)
    var lc_two = LocalCosts.of(c_two, 2)
    var c_two_asym = Costs.two_piece(4, 6, 2, 16, 1).with_deletions(4, 1, 14, 1)
    var lc_two_asym = LocalCosts.of(c_two_asym, 2)

    var g_models: List[Tuple[Costs, LocalCosts, Int, String]] = [
        (c_edit, lc_edit, 1, "edit_1p"),
        (c_aff, lc_aff, 2, "aff_1p"),
        (c_two, lc_two, 2, "two_piece_sym"),
        (c_two_asym, lc_two_asym, 2, "two_piece_asym"),
    ]
    for m in g_models:
        var api_c = m[0]
        var lc = m[1]
        var ms = m[2]
        var mname = m[3]
        var long_len = 260 if ms == 1 else 160  # ensures min(r, q) * hit >= 255 triggers gate
        for g0_settle_count in [0, 31, 32, 64]:
            var refs = List[String]()
            var qs = List[String]()
            # First 64 pairs all share ref length `long_len` so they occupy group 0 after sorting.
            for i in range(64):
                if i < g0_settle_count:
                    if i % 3 == 0:
                        refs.append("A" * long_len)
                        qs.append("C" * long_len)
                    else:
                        # Mix short matching queries so g0 settles both 0 and positive <255 scores.
                        var q_len = 1 + (i % (200 // ms))
                        refs.append(String("A" * q_len, "T" * (long_len - q_len)))
                        qs.append("A" * q_len)
                else:
                    # Saturating pair (>= 255).
                    refs.append("G" * long_len)
                    qs.append("G" * long_len)
            # Group 1: 64 shorter pairs spanning exact boundaries and 2-piece internal gaps.
            for j in range(64):
                var t = boundary_targets[j % len(boundary_targets)] if ms == 1 else aff_targets[j % len(aff_targets)]
                if j % 8 == 7:
                    # Long internal deletion/insertion favoring piece 2.
                    var flank = String(unsafe_from_utf8=_pseudo_dna(30, UInt64(1000 + j)))
                    var tail = String(unsafe_from_utf8=_pseudo_dna(30, UInt64(2000 + j)))
                    var ins = "T" * 24
                    if j % 16 == 7:
                        refs.append(String(flank, ins, tail))
                        qs.append(String(flank, tail))
                    else:
                        refs.append(String(flank, tail))
                        qs.append(String(flank, ins, tail))
                elif t <= 200:
                    var p = _make_exact_score_pair(t, ms)
                    refs.append(p[0])
                    qs.append(p[1])
                else:
                    var s = String(unsafe_from_utf8=_pseudo_dna(80, UInt64(3000 + j)))
                    refs.append(s)
                    qs.append(s)
            _verify_lane_local_batch(refs, qs, lc, api_c, ms, String("gate ", mname, " g0_settle=", g0_settle_count))
            # Also exercise `search(..., Mode.local(ms))` end-to-end on a 2-piece + boundary query.
            if g0_settle_count == 31 or g0_settle_count == 32:
                var q_search = "A" * 130
                var hits = search(refs, q_search, api_c, Mode.local(ms), threads=1)
                assert_equal(len(hits), len(refs))
                for h in hits:
                    var want_s = score(refs[h.index], q_search, api_c, Mode.local(ms))
                    assert_equal(h.score, want_s, String("search ", mname, " g0=", g0_settle_count, " idx=", h.index))

    # 3. 0xFE / 0xFF sentinel refusal in the uint8 stage (both non-gated and gated group 0).
    for gated in [False, True]:
        var ref_bytes = List[List[UInt8]]()
        var qry_bytes = List[List[UInt8]]()
        var is_sentinel = List[Bool]()
        var expected = List[Int]()
        var base_len = 160 if gated else 40
        for i in range(64):
            if i == 0 or i == 17:
                # 0xFE in ref & query at same position (naive u8 eq would score > 0 and settle!).
                var r = _repeat_byte(UInt8(ord("A")), 10)
                var q = _repeat_byte(UInt8(ord("A")), 10)
                r[5] = FIRST_SENTINEL
                q[5] = FIRST_SENTINEL
                ref_bytes.append(r^)
                qry_bytes.append(q^)
                is_sentinel.append(True)
                expected.append(-1)
            elif i == 1 or i == 33:
                # 0xFF in ref & query at same position.
                var r = _repeat_byte(UInt8(ord("C")), 10)
                var q = _repeat_byte(UInt8(ord("C")), 10)
                r[3] = SECOND_SENTINEL
                q[3] = SECOND_SENTINEL
                ref_bytes.append(r^)
                qry_bytes.append(q^)
                is_sentinel.append(True)
                expected.append(-1)
            elif i == 2:
                # 0xFE in ref only.
                var r = _repeat_byte(UInt8(ord("G")), base_len)
                r[0] = FIRST_SENTINEL
                var q = _repeat_byte(UInt8(ord("T")), base_len)
                ref_bytes.append(r^)
                qry_bytes.append(q^)
                is_sentinel.append(True)
                expected.append(-1)
            elif i == 3:
                # 0xFF in query only.
                var r = _repeat_byte(UInt8(ord("A")), base_len)
                var q = _repeat_byte(UInt8(ord("A")), base_len)
                q[base_len - 1] = SECOND_SENTINEL
                ref_bytes.append(r^)
                qry_bytes.append(q^)
                is_sentinel.append(True)
                expected.append(-1)
            elif i < 34:
                # Clean settling pairs (< 255).
                var n_clean = 10 + (i % 15)
                var s = _repeat_byte(UInt8(ord("A")), n_clean)
                ref_bytes.append(s.copy())
                qry_bytes.append(s^)
                is_sentinel.append(False)
                expected.append(n_clean * 2)
            else:
                # Clean saturating (if gated) or matching (if not gated) pairs.
                var s = _repeat_byte(UInt8(ord("G")), base_len)
                ref_bytes.append(s.copy())
                qry_bytes.append(s^)
                is_sentinel.append(False)
                expected.append(base_len * 2)
        var rp = _pack_byte_texts(ref_bytes)
        var qp = _pack_byte_texts(qry_bytes)
        var r_texts = ByteTexts(
            rp[0].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
            rp[1].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
        )
        var q_texts = ByteTexts(
            qp[0].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
            qp[1].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
        )
        var s_out = List[Int32](length=64, fill=-1)
        var s_done = List[Bool](length=64, fill=False)
        var settled_n = lane_local_scores(
            64,
            r_texts,
            q_texts,
            lc_aff,
            (FIRST_SENTINEL, SECOND_SENTINEL),
            1,
            s_out.unsafe_ptr(),
            s_done.unsafe_ptr(),
        )
        _ = rp[0][0]
        _ = rp[1][0]
        _ = qp[0][0]
        _ = qp[1][0]
        var clean_n = 0
        for i in range(64):
            if is_sentinel[i]:
                assert_true(not s_done[i], String("sentinel must not settle gated=", gated, " i=", i))
                assert_equal(Int(s_out[i]), -1, String("sentinel score untouched gated=", gated, " i=", i))
            else:
                clean_n += 1
                assert_true(s_done[i], String("clean pair must settle gated=", gated, " i=", i))
                assert_equal(Int(s_out[i]), expected[i], String("clean score gated=", gated, " i=", i))
        assert_equal(settled_n, clean_n, String("settled count equals clean count gated=", gated))


def _assert_local_aln_equal(got: Alignment, want: Alignment, label: String) raises:
    assert_equal(got.score, want.score, String(label, " score"))
    assert_equal(got.cost, want.cost, String(label, " cost"))
    assert_equal(got.reference_start, want.reference_start, String(label, " reference_start"))
    assert_equal(got.reference_end, want.reference_end, String(label, " reference_end"))
    assert_equal(got.query_start, want.query_start, String(label, " query_start"))
    assert_equal(got.query_end, want.query_end, String(label, " query_end"))
    assert_equal(got.cigar, want.cigar, String(label, " cigar"))


def _repeat_motif(motif: StaticString, total_len: Int) -> String:
    var m = motif.as_bytes()
    var out = List[UInt8](capacity=total_len)
    for i in range(total_len):
        out.append(m[i % len(m)])
    return text_of(Span(out))


def test_search_local_ends_and_lane_parity_torture() raises:
    """Tortures `search(..., Mode.local(2), best=80, aligned=True)` (`kept >= 16` -> `lane_local_ends`)
    and direct `lane_local_ends` against single-pair `align` / `scored.end_of` across Ties, threads,
    length ratios (<, ==, >), heavy max-score ties, zero-score hits, 254/255/256+ saturation, 1-piece,
    2-piece, and asymmetric costs, valid non-UTF-8 bytes, and 0xFE/0xFF sentinels via `text_of`."""
    var models = List[Costs]()
    var model_names = List[String]()
    models.append(Costs.affine(4, 6, 2))
    model_names.append("aff_1p")
    models.append(Costs.two_piece(4, 6, 2, 12, 1))
    model_names.append("tp_2p")
    models.append(Costs.affine(4, 5, 2).with_deletions(6, 1))
    model_names.append("asym_1p")
    models.append(Costs.two_piece(4, 5, 2, 12, 1).with_deletions(6, 1, 14, 2))
    model_names.append("asym_2p")

    var match_score = 2
    var local_mode = Mode.local(match_score)
    var ties_list = [Ties.LEFT, Ties.RIGHT, Ties.KSW2]
    var tie_names = ["left", "right", "ksw2"]

    # Build a 40-bp query and 92-ref DB covering: < len(qry), == len(qry), > len(qry),
    # heavy max-score ties (repeated motifs + duplicated blocks), zero-score disjoint hits,
    # non-UTF-8 valid bytes, and random mutated hits.
    var qry = String("ACGTACGTACGTACGTATATATATGCGCGCGCACGTACGT")
    assert_equal(qry.byte_length(), 40)
    var db = List[String](capacity=92)
    # 0..9: zero-score hits (disjoint alphabet N/X/Y/Z - never matches ACGT).
    for i in range(10):
        var z_len = 15 + i * 5
        var z_bytes = List[UInt8](capacity=z_len)
        var z_alpha = "NXYZ".as_bytes()
        for j in range(z_len):
            z_bytes.append(z_alpha[(i + j) % 4])
        db.append(text_of(Span(z_bytes)))
    # 10..25: heavily tied repeated motifs across <, ==, > len(qry).
    for i in range(16):
        var rlen = 24 + i * 3  # spans 24..69 (includes <40, ==40, >40)
        if i % 4 == 0:
            db.append(_repeat_motif("ACGT", rlen))
        elif i % 4 == 1:
            db.append(_repeat_motif("AT", rlen))
        elif i % 4 == 2:
            db.append(_repeat_motif("GC", rlen))
        else:
            # Duplicate identical optimal blocks separated by mismatches.
            db.append(String("TTTTACGTACGTNNNNACGTACGTNNNNACGTACGTTTTT"))
    # 26..29: valid non-UTF-8 non-sentinel bytes (0x80, 0xB5, 0xFD).
    var nu1: List[UInt8] = [0x80, 0xB5, 0xFD, 0x41, 0x43, 0x47, 0x54, 0x41, 0x43, 0x47, 0x54, 0x80, 0xFD]
    var nu2: List[UInt8] = [0xFD, 0x41, 0x54, 0x41, 0x54, 0x41, 0x54, 0x41, 0x54, 0xB5, 0x80]
    db.append(text_of(Span(nu1)))
    db.append(text_of(Span(nu2)))
    db.append(String("ACGTACGTACGTACGT"))  # len < 40 exact motif
    db.append(String("TTTTACGTACGTACGTACGTGGGG"))  # len < 40 flanked motif
    # 30..59: len(ref) < len(qry) (12..39)
    for i in range(30):
        var sub_len = 12 + (i % 28)
        var s = _pseudo_dna(sub_len, UInt64(1000 + i))
        db.append(text_of(Span(s)))
    # 60..75: len(ref) == len(qry) (40)
    var q_bytes = List[UInt8]()
    for b in qry.as_bytes():
        q_bytes.append(b)
    for i in range(16):
        var m = _mutated_bytes(q_bytes, UInt64(2000 + i), sub_pct=8 + (i % 15), indel_pct=5)
        if len(m) > 40:
            m.resize(40, UInt8(ord("A")))
        while len(m) < 40:
            m.append(UInt8(ord("A")))
        db.append(text_of(Span(m)))
    # 76..91: len(ref) > len(qry) (48..90)
    for i in range(16):
        var m = _mutated_bytes(q_bytes, UInt64(3000 + i), sub_pct=6 + (i % 12), indel_pct=4)
        var pad_l = _pseudo_dna(6 + (i % 20), UInt64(4000 + i))
        var pad_r = _pseudo_dna(6 + ((i * 3) % 24), UInt64(5000 + i))
        var full = List[UInt8]()
        for b in pad_l:
            full.append(b)
        for b in m:
            full.append(b)
        for b in pad_r:
            full.append(b)
        db.append(text_of(Span(full)))
    assert_equal(len(db), 92)

    for c_idx in range(len(models)):
        var costs = models[c_idx]
        for t_idx in range(len(ties_list)):
            var ties = ties_list[t_idx]
            for th in [1, 18]:
                var hits = search(db, qry, costs, local_mode, best=80, aligned=True, ties=ties, threads=th)
                assert_equal(len(hits), 80, "must keep 80 hits so lane_local_ends runs")
                for h_idx in range(len(hits)):
                    var ref_idx = hits[h_idx].index
                    var want = align(db[ref_idx], qry, costs, local_mode, ties=ties)
                    assert_equal(
                        hits[h_idx].score,
                        want.score,
                        String("srch score ", model_names[c_idx], " ", tie_names[t_idx], " th=", th, " h=", h_idx),
                    )
                    _assert_local_aln_equal(
                        hits[h_idx].alignment.value(),
                        want,
                        String("srch aln ", model_names[c_idx], " ", tie_names[t_idx], " th=", th, " h=", h_idx),
                    )

    # Also test uint8 saturation boundary (scores 254, 255/256, >255) in search(..., best=80, aligned=True).
    var long_qry = _pseudo_dna_str(140, 0xABCDEF01)
    var long_q_bytes = List[UInt8]()
    for b in long_qry.as_bytes():
        long_q_bytes.append(b)
    var sat_db = List[String](capacity=84)
    # Match prefix of length 127 (score 254), 128 (256), 130 (260), 140 (280), and 126 (252) + mismatch pads.
    for match_len in [125, 126, 127, 128, 129, 130, 140]:
        var r = List[UInt8](capacity=140)
        for j in range(140):
            if j < match_len:
                r.append(long_q_bytes[j])
            else:
                r.append(UInt8(ord("N")))
        sat_db.append(text_of(Span(r)))
    # Include a zero-score hit and heavily tied repeat refs, plus mutated refs below/above 255.
    sat_db.append(_repeat_motif("N", 140))
    sat_db.append(_repeat_motif("ACGT", 160))
    sat_db.append(_repeat_motif("AT", 120))
    while len(sat_db) < 84:
        var k = len(sat_db)
        var mut_r = _mutated_bytes(long_q_bytes, UInt64(9000 + k), sub_pct=4 + (k % 20), indel_pct=k % 3)
        sat_db.append(text_of(Span(mut_r)))
    for ties in ties_list:
        for th in [1, 18]:
            var sat_hits = search(
                sat_db, long_qry, Costs.affine(4, 6, 2), local_mode, best=80, aligned=True, ties=ties, threads=th
            )
            assert_equal(len(sat_hits), 80)
            for h_idx in range(len(sat_hits)):
                var want = align(sat_db[sat_hits[h_idx].index], long_qry, Costs.affine(4, 6, 2), local_mode, ties=ties)
                _assert_local_aln_equal(
                    sat_hits[h_idx].alignment.value(),
                    want,
                    String("sat_srch th=", th, " h=", h_idx),
                )

    # Also test exact search(..., best=80, aligned=True) where ALL 80 kept hits include zero-score hits!
    var z_db = List[String](capacity=80)
    for i in range(80):
        if i < 20:
            z_db.append(String("ACGTACGTACGT"))
        else:
            z_db.append(_repeat_motif("N", 10 + (i % 30)))
    for ties in ties_list:
        var z_hits = search(
            z_db, String("ACGTACGT"), Costs.affine(4, 6, 2), local_mode, best=80, aligned=True, ties=ties, threads=18
        )
        assert_equal(len(z_hits), 80)
        for h_idx in range(len(z_hits)):
            var want = align(
                z_db[z_hits[h_idx].index], String("ACGTACGT"), Costs.affine(4, 6, 2), local_mode, ties=ties
            )
            _assert_local_aln_equal(z_hits[h_idx].alignment.value(), want, String("zero_srch h=", h_idx))

    # Sentinel checks via karan.cigar.text_of (ASSERT=all safe).
    var bad_bytes = List[UInt8]()
    for b in "ACGTACGTACGTACGT".as_bytes():
        bad_bytes.append(b)
    bad_bytes[0] = FIRST_SENTINEL
    var bad_str_fe = text_of(Span(bad_bytes))
    bad_bytes[0] = UInt8(ord("A"))
    bad_bytes.append(SECOND_SENTINEL)
    var bad_str_ff = text_of(Span(bad_bytes))

    # Public search must raise UNKNOWN_SYMBOL when sentinel appears in ref or query.
    var s_db = db.copy()
    s_db[3] = bad_str_fe
    var saw_err = False
    var ek = ErrorKind.INVALID_ARGUMENT
    try:
        _ = search(s_db, qry, Costs.affine(4, 6, 2), local_mode, best=80, aligned=True, threads=18)
    except e:
        saw_err = True
        ek = e.kind
    _assert_unknown_symbol(saw_err, ek, "search(local best=80 sentinel ref)")

    saw_err = False
    try:
        _ = search(db, bad_str_ff, Costs.affine(4, 6, 2), local_mode, best=80, aligned=True, threads=18)
    except e:
        saw_err = True
        ek = e.kind
    _assert_unknown_symbol(saw_err, ek, "search(local best=80 sentinel qry)")

    # Direct lane_local_ends mixed 72-pair batch with 0xFE/0xFF sentinels, heavy ties, zero-score,
    # and 254/255/256+ scores; both reverse=False and reverse=True; both known_scores=None and provided.
    var e_refs = List[List[UInt8]](capacity=72)
    var e_qs = List[List[UInt8]](capacity=72)
    var e_sent = List[Bool](length=72, fill=False)
    for i in range(72):
        if i == 0 or i == 11 or i == 35 or i == 63 or i == 66 or i == 71:
            var sent = FIRST_SENTINEL if (i % 2 == 0) else SECOND_SENTINEL
            var r = _pseudo_dna(40, UInt64(6000 + i))
            var q = _pseudo_dna(36, UInt64(7000 + i))
            if i == 0 or i == 66:
                r[0] = sent
            elif i == 11:
                r[38] = sent  # past byte 32
            elif i == 35:
                q[0] = sent
            else:
                q[34] = sent  # past byte 32
            e_refs.append(r^)
            e_qs.append(q^)
            e_sent[i] = True
        elif i == 1:
            # Score 254 exact (127 matches * 2)
            var r = _pseudo_dna(127, 0x1234)
            e_refs.append(r.copy())
            e_qs.append(r^)
        elif i == 2:
            # Score 256 exact (128 matches * 2)
            var r = _pseudo_dna(128, 0x1235)
            e_refs.append(r.copy())
            e_qs.append(r^)
        elif i == 3:
            # Disjoint zero-score
            e_refs.append(_repeat_byte(UInt8(ord("N")), 20))
            e_qs.append(_repeat_byte(UInt8(ord("X")), 25))
        elif i % 5 == 0:
            # Heavily tied repeat motif, len(ref) < len(qry) / == / >
            var m_str = _repeat_motif("ACGT", 20 + (i % 35))
            var q_str = _repeat_motif("ACGT", 32)
            var r = List[UInt8]()
            var q = List[UInt8]()
            for b in m_str.as_bytes():
                r.append(b)
            for b in q_str.as_bytes():
                q.append(b)
            e_refs.append(r^)
            e_qs.append(q^)
        else:
            var r = _pseudo_dna(18 + (i % 30), UInt64(8000 + i))
            var q = _mutated_bytes(r, UInt64(8500 + i), sub_pct=15, indel_pct=8)
            e_refs.append(r^)
            e_qs.append(q^)

    var rp = _pack_byte_texts(e_refs)
    var qp = _pack_byte_texts(e_qs)
    var r_texts = ByteTexts(
        rp[0].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
        rp[1].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
    )
    var q_texts = ByteTexts(
        qp[0].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
        qp[1].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
    )
    for c_idx in range(len(models)):
        var costs = models[c_idx]
        var lc = LocalCosts.of(costs, match_score)
        var known = List[Int32](length=72, fill=0)
        for i in range(72):
            if not e_sent[i]:
                var w = end_of(Span(e_refs[i]), Span(e_qs[i]), costs, match_score)
                known[i] = Int32(w[0])
        var known_ptr = known.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
        for rev in [False, True]:
            for pass_known in [False, True]:
                var s_out = List[Int32](length=72, fill=-1)
                var re_out = List[Int32](length=72, fill=-1)
                var qe_out = List[Int32](length=72, fill=-1)
                var done = List[Bool](length=72, fill=False)
                var settled_n = lane_local_ends(
                    72,
                    r_texts,
                    q_texts,
                    lc,
                    (FIRST_SENTINEL, SECOND_SENTINEL),
                    4,
                    s_out.unsafe_ptr(),
                    re_out.unsafe_ptr(),
                    qe_out.unsafe_ptr(),
                    done.unsafe_ptr(),
                    rev,
                    Optional[Pointer[Int32, ImmUntrackedOrigin]](known_ptr) if pass_known else None,
                )
                var clean_n = 0
                for i in range(72):
                    if e_sent[i]:
                        assert_true(not done[i], String("local_ends sentinel unsettled i=", i))
                        assert_equal(Int(s_out[i]), -1, String("local_ends sentinel score untouched i=", i))
                        assert_equal(Int(re_out[i]), -1, String("local_ends sentinel ref_end untouched i=", i))
                        assert_equal(Int(qe_out[i]), -1, String("local_ends sentinel qry_end untouched i=", i))
                    else:
                        clean_n += 1
                        assert_true(done[i], String("local_ends clean must settle i=", i))
                        var w: Tuple[Int, Int, Int, Bool]
                        if rev:
                            var rr = reversed_list(Span(e_refs[i]))
                            var qq = reversed_list(Span(e_qs[i]))
                            w = end_of(Span(rr), Span(qq), costs, match_score)
                        else:
                            w = end_of(Span(e_refs[i]), Span(e_qs[i]), costs, match_score)
                        var lbl = String(
                            "lane_local_ends ", model_names[c_idx], " rev=", rev, " known=", pass_known, " i=", i
                        )
                        assert_equal(Int(s_out[i]), w[0], String(lbl, " score"))
                        assert_equal(Int(re_out[i]), w[1], String(lbl, " ref_end"))
                        assert_equal(Int(qe_out[i]), w[2], String(lbl, " qry_end"))
                assert_equal(settled_n, clean_n, "lane_local_ends settled_n equals clean count")
    _ = rp[0][0]
    _ = rp[1][0]
    _ = qp[0][0]
    _ = qp[1][0]


def _verify_local_ends_against_scored(
    refs: List[List[UInt8]],
    qs: List[List[UInt8]],
    is_sent: List[Bool],
    costs: Costs,
    match_score: Int,
    known: List[Int32],
    pass_known: Bool,
    reverse: Bool,
    threads: Int,
    label: String,
) raises:
    var n = len(refs)
    var rp = _pack_byte_texts(refs)
    var qp = _pack_byte_texts(qs)
    var r_texts = ByteTexts(
        rp[0].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
        rp[1].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
    )
    var q_texts = ByteTexts(
        qp[0].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
        qp[1].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
    )
    var s_out = List[Int32](length=n, fill=-1)
    var re_out = List[Int32](length=n, fill=-1)
    var qe_out = List[Int32](length=n, fill=-1)
    var done = List[Bool](length=n, fill=False)
    var known_ptr = known.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
    var settled_n = lane_local_ends(
        n,
        r_texts,
        q_texts,
        LocalCosts.of(costs, match_score),
        (FIRST_SENTINEL, SECOND_SENTINEL),
        threads,
        s_out.unsafe_ptr(),
        re_out.unsafe_ptr(),
        qe_out.unsafe_ptr(),
        done.unsafe_ptr(),
        reverse,
        Optional[Pointer[Int32, ImmUntrackedOrigin]](known_ptr) if pass_known else None,
    )
    var clean_n = 0
    for i in range(n):
        if is_sent[i]:
            assert_true(not done[i], String(label, " sentinel unsettled i=", i))
            assert_equal(Int(s_out[i]), -1, String(label, " sentinel score untouched i=", i))
            assert_equal(Int(re_out[i]), -1, String(label, " sentinel ref_end untouched i=", i))
            assert_equal(Int(qe_out[i]), -1, String(label, " sentinel qry_end untouched i=", i))
        else:
            clean_n += 1
            assert_true(done[i], String(label, " clean settled i=", i))
            var want: Tuple[Int, Int, Int, Bool]
            if reverse:
                var rr = reversed_list(Span(refs[i]))
                var qq = reversed_list(Span(qs[i]))
                want = end_of(Span(rr), Span(qq), costs, match_score)
            else:
                want = end_of(Span(refs[i]), Span(qs[i]), costs, match_score)
            assert_equal(Int(s_out[i]), want[0], String(label, " score i=", i))
            assert_equal(Int(re_out[i]), want[1], String(label, " ref_end i=", i))
            assert_equal(Int(qe_out[i]), want[2], String(label, " qry_end i=", i))
    assert_equal(settled_n, clean_n, String(label, " settled count"))
    _ = rp[0][0]
    _ = rp[1][0]
    _ = qp[0][0]
    _ = qp[1][0]


def test_skewed_u8_swipe_and_target_clamp_torture() raises:
    """Tortures Wave 24's W32 skewed 2-row `u8` SWIPE (`_local_u8_pair_rows` / `_local_u8_single_row`),
    `local_width[DType.uint8]() >= 32`, `_target_vector` defensive clamping, saturation boundaries
    (253..300), `lane_local_ends` with `known_scores >= 255` (no modulo-256 wrap), `search(..., Mode.local(2))`,
    and `0xFE`/`0xFF` sentinel refusal via `text_of`."""
    assert_true(local_width[DType.uint8]() >= 32, "local_width[uint8] must be >= 32")

    # 1. Direct `_target_vector` defensive clamp check (zero modulo wrap for u8 and int16).
    var clamp_known: List[Int32] = [-5, 0, 1, 254, 255, 256, 257, 300, 1000, 32767, 32768, 40000]
    var clamp_members = List[Int](capacity=len(clamp_known))
    for i in range(len(clamp_known)):
        clamp_members.append(i)
    var clamp_ptr = clamp_known.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
    var tv_u8 = _target_vector[DType.uint8](clamp_members, True, clamp_ptr)
    var want_u8: List[Int] = [0, 0, 1, 254, 255, 255, 255, 255, 255, 255, 255, 255]
    for lane in range(len(clamp_known)):
        assert_equal(Int(tv_u8[lane]), want_u8[lane], String("_target_vector u8 clamp lane=", lane))
    var tv_i16 = _target_vector[DType.int16](clamp_members, True, clamp_ptr)
    var want_i16: List[Int] = [0, 0, 1, 254, 255, 256, 257, 300, 1000, 32767, 32767, 32767]
    for lane in range(len(clamp_known)):
        assert_equal(Int(tv_i16[lane]), want_i16[lane], String("_target_vector i16 clamp lane=", lane))

    # 2. Odd/even rows x columns grid covering empty, single-row, single-col, 2-row skewed, odd tail, and >W64.
    var row_dims: List[Int] = [0, 1, 2, 3, 4, 5, 17, 63, 64, 65]
    var col_dims: List[Int] = [0, 1, 2, 3, 17, 65]
    var models: List[Costs] = [
        Costs.affine(1, 2, 1),
        Costs.affine(2, 5, 2).with_deletions(3, 1),
        Costs.two_piece(2, 4, 2, 10, 1),
        Costs.two_piece(2, 5, 2, 10, 1).with_deletions(3, 1, 12, 2),
    ]
    var model_names: List[String] = ["1p_sym", "1p_asym", "2p_sym", "2p_asym"]
    var ms = 2
    var group_n = 34  # exceeds W32 lane width and exercises a partial second group.
    for m_idx in range(len(models)):
        var costs = models[m_idx]
        var lc = LocalCosts.of(costs, ms)
        for r_len in row_dims:
            for c_len in col_dims:
                var refs = List[List[UInt8]](capacity=group_n)
                var qs = List[List[UInt8]](capacity=group_n)
                var is_sent = List[Bool](capacity=group_n)
                for i in range(group_n):
                    # First 24 pairs pin exact (r_len, c_len); remainder vary lengths to test lane padding.
                    var rr = r_len if i < 24 else (r_len if r_len == 0 else (i % (r_len + 1)))
                    var qq = c_len if i < 24 else (c_len if c_len == 0 else ((i * 7) % (c_len + 1)))
                    var r = _pseudo_dna(rr, UInt64(10000 + m_idx * 1000 + r_len * 37 + c_len * 13 + i))
                    var q: List[UInt8]
                    if i % 5 == 0 and rr > 0 and qq > 0:
                        q = _mutated_bytes(r, UInt64(20000 + i * 17), sub_pct=20, indel_pct=15)
                        while len(q) > qq:
                            _ = q.pop()
                        while len(q) < qq:
                            q.append(UInt8(ord("A")) if len(q) % 2 == 0 else UInt8(ord("T")))
                    elif i % 5 == 1:
                        q = _repeat_byte(UInt8(ord("N")), qq)  # guaranteed zero-score lane
                    else:
                        q = _pseudo_dna(qq, UInt64(30000 + m_idx * 1000 + r_len * 19 + c_len * 41 + i))
                    var sent = False
                    if (i == 32 and rr > 0) or (i == 33 and qq > 0):
                        sent = True
                        if i == 32 and rr > 0:
                            r[rr // 2] = FIRST_SENTINEL
                        if i == 33 and qq > 0:
                            q[qq // 2] = SECOND_SENTINEL
                    refs.append(r^)
                    qs.append(q^)
                    is_sent.append(sent)

                var rp = _pack_byte_texts(refs)
                var qp = _pack_byte_texts(qs)
                var r_texts = ByteTexts(
                    rp[0].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
                    rp[1].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
                )
                var q_texts = ByteTexts(
                    qp[0].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
                    qp[1].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
                )
                var s_out = List[Int32](length=group_n, fill=-1)
                var done = List[Bool](length=group_n, fill=False)
                var settled_n = lane_local_scores(
                    group_n,
                    r_texts,
                    q_texts,
                    lc,
                    (FIRST_SENTINEL, SECOND_SENTINEL),
                    2,
                    s_out.unsafe_ptr(),
                    done.unsafe_ptr(),
                )
                var clean_n = 0
                for i in range(group_n):
                    if is_sent[i]:
                        assert_true(
                            not done[i],
                            String("skewed sent unsettled ", model_names[m_idx], " ", r_len, "x", c_len, " i=", i),
                        )
                        assert_equal(Int(s_out[i]), -1, "skewed sent untouched")
                    else:
                        clean_n += 1
                        assert_true(
                            done[i],
                            String("skewed settled ", model_names[m_idx], " ", r_len, "x", c_len, " i=", i),
                        )
                        var want = end_of(Span(refs[i]), Span(qs[i]), costs, ms)[0]
                        assert_equal(
                            Int(s_out[i]),
                            want,
                            String("skewed score ", model_names[m_idx], " ", r_len, "x", c_len, " i=", i),
                        )
                assert_equal(settled_n, clean_n, "skewed settled count")
                _ = len(rp[0])
                _ = len(rp[1])
                _ = len(qp[0])
                _ = len(qp[1])

    # 3. `search(..., Mode.local(2), ...)` parity on odd/even sizes (0..65) across all 4 models.
    var s_db = List[String]()
    var s_refs_bytes = List[List[UInt8]]()
    for r_len in row_dims:
        for k in range(3):
            var rb = _pseudo_dna(r_len, UInt64(40000 + r_len * 11 + k))
            if k == 2 and r_len >= 4:
                rb[r_len // 2] = UInt8(0xB5)  # valid non-UTF-8 non-sentinel byte via text_of
            s_db.append(text_of(Span(rb)))
            s_refs_bytes.append(rb^)
    var s_qry_lens: List[Int] = [1, 2, 3, 17, 65]
    for m_idx in range(len(models)):
        var costs = models[m_idx]
        for q_len in s_qry_lens:
            var qb = _pseudo_dna(q_len, UInt64(50000 + m_idx * 100 + q_len))
            var q_str = text_of(Span(qb))
            var hits = search(s_db, q_str, costs, Mode.local(ms), best=len(s_db), aligned=True, threads=4)
            for h in hits:
                var want = end_of(Span(s_refs_bytes[h.index]), Span(qb), costs, ms)
                assert_equal(
                    h.score,
                    want[0],
                    String("search score ", model_names[m_idx], " q=", q_len, " idx=", h.index),
                )
                var aln = h.alignment.value().copy()
                assert_equal(aln.score, want[0], "search aln score")
                assert_equal(aln.reference_end, want[1], "search aln ref_end")
                assert_equal(aln.query_end, want[2], "search aln qry_end")

    # 4. Saturation boundaries (253, 254, 255, 256, 300) in `lane_local_scores`.
    var sat_targets: List[Int] = [253, 254, 255, 256, 300]
    var sat_models: List[Tuple[Costs, Int, String]] = [
        (Costs.edit(), 1, "sat_edit"),
        (Costs.affine(1, 6, 2), 2, "sat_aff2"),
    ]
    for sm in sat_models:
        var c = sm[0]
        var h = sm[1]
        var nm = sm[2]
        var refs = List[List[UInt8]]()
        var qs = List[List[UInt8]]()
        for i in range(40):
            var tgt = sat_targets[i % len(sat_targets)]
            var pair = _make_exact_score_pair(tgt, h)
            var rb = List[UInt8]()
            var qb = List[UInt8]()
            for b in pair[0].as_bytes():
                rb.append(b)
            for b in pair[1].as_bytes():
                qb.append(b)
            var w = end_of(Span(rb), Span(qb), c, h)
            assert_equal(w[0], tgt, String(nm, " constructed exact target ", tgt))
            refs.append(rb^)
            qs.append(qb^)
        var rp = _pack_byte_texts(refs)
        var qp = _pack_byte_texts(qs)
        var r_texts = ByteTexts(
            rp[0].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
            rp[1].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
        )
        var q_texts = ByteTexts(
            qp[0].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
            qp[1].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
        )
        var s_out = List[Int32](length=40, fill=-1)
        var done = List[Bool](length=40, fill=False)
        var sn = lane_local_scores(
            40,
            r_texts,
            q_texts,
            LocalCosts.of(c, h),
            (FIRST_SENTINEL, SECOND_SENTINEL),
            2,
            s_out.unsafe_ptr(),
            done.unsafe_ptr(),
        )
        assert_equal(sn, 40, String(nm, " all settled"))
        for i in range(40):
            var w = end_of(Span(refs[i]), Span(qs[i]), c, h)
            assert_equal(Int(s_out[i]), w[0], String(nm, " score i=", i))
        _ = rp[0][0]
        _ = rp[1][0]
        _ = qp[0][0]
        _ = qp[1][0]

    # Mid-sweep skewed 65x65 saturation where row 2k hits 255 before row 2k+1 reads s0_prev.
    var hi_costs = Costs.affine(1, 6, 2)
    var hi_ms = 5
    var hi_refs = List[List[UInt8]]()
    var hi_qs = List[List[UInt8]]()
    for i in range(40):
        if i < 20:
            var r = _pseudo_dna(65, UInt64(60000 + i))
            var q = _repeat_byte(UInt8(ord("N")), 65)
            for j in range(40):
                q[j] = r[j]
            hi_refs.append(r^)
            hi_qs.append(q^)
        elif i < 30:
            var r = _pseudo_dna(65, UInt64(61000 + i))
            var q = _repeat_byte(UInt8(ord("N")), 65)
            var m_cnt = 50 if (i % 2 == 0) else 51
            for j in range(m_cnt):
                q[j] = r[j]
            hi_refs.append(r^)
            hi_qs.append(q^)
        else:
            var r = _pseudo_dna(65, UInt64(62000 + i))
            var q = r.copy()
            hi_refs.append(r^)
            hi_qs.append(q^)
    var hrp = _pack_byte_texts(hi_refs)
    var hqp = _pack_byte_texts(hi_qs)
    var hr_texts = ByteTexts(
        hrp[0].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
        hrp[1].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
    )
    var hq_texts = ByteTexts(
        hqp[0].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
        hqp[1].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
    )
    var hs_out = List[Int32](length=40, fill=-1)
    var hdone = List[Bool](length=40, fill=False)
    var hsn = lane_local_scores(
        40,
        hr_texts,
        hq_texts,
        LocalCosts.of(hi_costs, hi_ms),
        (FIRST_SENTINEL, SECOND_SENTINEL),
        2,
        hs_out.unsafe_ptr(),
        hdone.unsafe_ptr(),
    )
    assert_equal(hsn, 40, "mid-sweep saturation all settled")
    for i in range(40):
        var want = end_of(Span(hi_refs[i]), Span(hi_qs[i]), hi_costs, hi_ms)[0]
        assert_equal(Int(hs_out[i]), want, String("mid-sweep sat i=", i))
    _ = hrp[0][0]
    _ = hrp[1][0]
    _ = hqp[0][0]
    _ = hqp[1][0]

    # 5. Direct `lane_local_ends` with `known_scores` spanning 0, 253, 254, 255, 256, 257, 300, 1000
    #    plus sentinels via `text_of`, both `reverse=False` and `reverse=True`.
    var ends_targets: List[Int] = [0, 253, 254, 255, 256, 257, 300, 1000]
    var e_refs = List[List[UInt8]]()
    var e_qs = List[List[UInt8]]()
    var e_sent = List[Bool]()
    var e_known = List[Int32]()
    var e_costs = Costs.edit()
    for i in range(40):
        if i == 38 or i == 39:
            var r = _pseudo_dna(30, UInt64(70000 + i))
            var q = _pseudo_dna(30, UInt64(71000 + i))
            if i == 38:
                r[10] = FIRST_SENTINEL
            else:
                q[12] = SECOND_SENTINEL
            assert_equal(text_of(Span(r)).byte_length(), 30, "text_of preserves FIRST_SENTINEL")
            assert_equal(text_of(Span(q)).byte_length(), 30, "text_of preserves SECOND_SENTINEL")
            e_refs.append(r^)
            e_qs.append(q^)
            e_sent.append(True)
            e_known.append(Int32(256))
        else:
            var tgt = ends_targets[i % len(ends_targets)]
            var pair = _make_exact_score_pair(tgt, 1)
            var rb = List[UInt8]()
            var qb = List[UInt8]()
            if tgt > 0:
                rb.append(UInt8(ord("N")))
                rb.append(UInt8(ord("X")))
                qb.append(UInt8(ord("Y")))
                qb.append(UInt8(ord("Z")))
            for b in pair[0].as_bytes():
                rb.append(b)
            for b in pair[1].as_bytes():
                qb.append(b)
            if tgt > 0:
                rb.append(UInt8(ord("N")))
                qb.append(UInt8(ord("Y")))
            var w = end_of(Span(rb), Span(qb), e_costs, 1)
            assert_equal(w[0], tgt, String("ends exact target ", tgt))
            e_refs.append(rb^)
            e_qs.append(qb^)
            e_sent.append(False)
            e_known.append(Int32(tgt))
    for rev in [False, True]:
        for pass_known in [False, True]:
            _verify_local_ends_against_scored(
                e_refs,
                e_qs,
                e_sent,
                e_costs,
                1,
                e_known,
                pass_known,
                rev,
                4,
                String("ends_k256_rev=", rev, "_known=", pass_known),
            )


def _assert_local_costs_eq(got: LocalCosts, want: LocalCosts, label: String) raises:
    assert_equal(got.hit, want.hit, String(label, " hit"))
    assert_equal(got.mismatch, want.mismatch, String(label, " mismatch"))
    assert_equal(got.deletion_open, want.deletion_open, String(label, " deletion_open"))
    assert_equal(got.deletion_extend, want.deletion_extend, String(label, " deletion_extend"))
    assert_equal(got.insertion_open, want.insertion_open, String(label, " insertion_open"))
    assert_equal(got.insertion_extend, want.insertion_extend, String(label, " insertion_extend"))
    assert_equal(got.pieces, want.pieces, String(label, " pieces"))
    assert_equal(got.deletion_open2, want.deletion_open2, String(label, " deletion_open2"))
    assert_equal(got.deletion_extend2, want.deletion_extend2, String(label, " deletion_extend2"))
    assert_equal(got.insertion_open2, want.insertion_open2, String(label, " insertion_open2"))
    assert_equal(got.insertion_extend2, want.insertion_extend2, String(label, " insertion_extend2"))


def _make_gcd_pair(scale: Int, kind: Int, index: Int) raises -> Tuple[List[UInt8], List[UInt8], Bool]:
    """Builds `(ref, qry, has_sentinel)` exercising zero, exact 254/255/256*g boundaries, and general DNA."""
    if index == 0:
        return (_repeat_byte(UInt8(ord("A")), 254), _repeat_byte(UInt8(ord("A")), 254), False)
    if index == 1:
        return (_repeat_byte(UInt8(ord("A")), 255), _repeat_byte(UInt8(ord("A")), 255), False)
    if index == 2:
        return (_repeat_byte(UInt8(ord("A")), 256), _repeat_byte(UInt8(ord("A")), 256), False)
    if index == 3:
        var r = _pseudo_dna(24, UInt64(90000 + scale * 100 + kind))
        var q = _pseudo_dna(24, UInt64(91000 + scale * 100 + kind))
        r[0] = FIRST_SENTINEL
        assert_equal(text_of(Span(r)).byte_length(), 24, "text_of FIRST_SENTINEL")
        return (r^, q^, True)
    if index == 4:
        var r = _pseudo_dna(24, UInt64(92000 + scale * 100 + kind))
        var q = _pseudo_dna(24, UInt64(93000 + scale * 100 + kind))
        q[23] = SECOND_SENTINEL
        assert_equal(text_of(Span(q)).byte_length(), 24, "text_of SECOND_SENTINEL")
        return (r^, q^, True)
    if index == 5:
        return (_repeat_byte(UInt8(ord("N")), 12), _repeat_byte(UInt8(ord("C")), 12), False)
    if index == 6:
        return (List[UInt8](), _pseudo_dna(10, UInt64(94000 + index)), False)
    var rlen = 8 + (index * 7) % 45
    var qlen = 6 + (index * 11) % 43
    var r = _pseudo_dna(rlen, UInt64(95000 + scale * 1000 + kind * 100 + index))
    var q: List[UInt8]
    if index % 3 == 0:
        q = _mutated_bytes(r, UInt64(96000 + scale * 1000 + kind * 100 + index), sub_pct=18, indel_pct=12)
        while len(q) > qlen:
            _ = q.pop()
        while len(q) < qlen:
            q.append(UInt8(ord("G")) if len(q) % 2 == 0 else UInt8(ord("C")))
    else:
        q = _pseudo_dna(qlen, UInt64(97000 + scale * 1000 + kind * 100 + index))
    return (r^, q^, False)


def test_gcd_local_cost_normalization_torture() raises:
    """Torture tests `LocalCosts.gcd_scale`/`scaled`, scaled `lane_local_scores`/`lane_local_ends`,
    pre-settled non-double-scaling, odd `known_scores` fallback, `254/255/256*g` saturation boundaries,
    `Int32` overflow guard, `0xFE`/`0xFF` sentinels, `Scoring.dna()` batch parity, and `search` 1T vs 18T."""
    # 1. `gcd_scale()` and `scaled()` edge cases.
    var all_zero = LocalCosts(0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0)
    assert_equal(all_zero.gcd_scale(), 1, "all_zero gcd_scale")
    _assert_local_costs_eq(all_zero.scaled(1), all_zero, "all_zero scaled(1)")

    var zero_hit = LocalCosts(0, -4, -6, -2, -6, -2, 1, 0, 0, 0, 0)
    assert_equal(zero_hit.gcd_scale(), 2, "zero_hit gcd_scale")
    _assert_local_costs_eq(
        zero_hit.scaled(2),
        LocalCosts(0, -2, -3, -1, -3, -1, 1, 0, 0, 0, 0),
        "zero_hit scaled(2)",
    )

    # `pieces == 1` must ignore odd piece-2 fields in `gcd_scale()`, while `scaled` preserves `pieces == 1`.
    var p1_dirty = LocalCosts(6, -12, -18, -6, -18, -6, 1, -3, -1, -5, -7)
    assert_equal(p1_dirty.gcd_scale(), 6, "pieces==1 ignores piece-2")
    _assert_local_costs_eq(
        p1_dirty.scaled(6),
        LocalCosts(1, -2, -3, -1, -3, -1, 1, -1, -1, -1, -2),
        "pieces==1 scaled(6)",
    )

    # `pieces == 2` mixed parity.
    var p2_gcd2 = LocalCosts(6, -12, -18, -6, -18, -6, 2, -12, -4, -18, -6)
    assert_equal(p2_gcd2.gcd_scale(), 2, "pieces==2 mixed parity gcd=2")
    _assert_local_costs_eq(
        p2_gcd2.scaled(2),
        LocalCosts(3, -6, -9, -3, -9, -3, 2, -6, -2, -9, -3),
        "pieces==2 scaled(2)",
    )
    var p2_gcd1 = LocalCosts(6, -12, -18, -6, -18, -6, 2, -12, -5, -18, -6)
    assert_equal(p2_gcd1.gcd_scale(), 1, "pieces==2 coprime piece-2 gcd=1")

    # 2. `lane_local_scores` and `lane_local_ends` across scale = 1, 2, 3, 4, 6 and 4 cost shapes.
    var scales: List[Int] = [1, 2, 3, 4, 6]
    var shape_names: List[String] = ["1p_sym", "1p_asym", "2p_sym", "2p_asym"]
    for g in scales:
        var cost_list = List[Costs]()
        cost_list.append(Costs.affine(2 * g, g, g))
        cost_list.append(Costs.affine(2 * g, g, g).with_deletions(2 * g, g))
        cost_list.append(Costs.two_piece(2 * g, g, g, 4 * g, g))
        cost_list.append(Costs.two_piece(2 * g, g, g, 4 * g, g).with_deletions(2 * g, g, 5 * g, g))
        for k_idx in range(len(cost_list)):
            var c = cost_list[k_idx]
            var lc = LocalCosts.of(c, g)
            assert_equal(lc.gcd_scale(), g, String("expected gcd=", g, " ", shape_names[k_idx]))

            var n = 20
            var refs = List[List[UInt8]](capacity=n)
            var qs = List[List[UInt8]](capacity=n)
            var is_sent = List[Bool](capacity=n)
            for i in range(n):
                var item = _make_gcd_pair(g, k_idx, i)
                refs.append(item[0].copy())
                qs.append(item[1].copy())
                is_sent.append(item[2])
            var rp = _pack_byte_texts(refs)
            var qp = _pack_byte_texts(qs)
            var r_texts = ByteTexts(
                rp[0].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
                rp[1].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
            )
            var q_texts = ByteTexts(
                qp[0].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
                qp[1].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
            )

            # 2a. `lane_local_scores` with pair 7 pre-settled to odd score 777 (must NOT be double-scaled).
            var s_out = List[Int32](length=n, fill=-1)
            var done = List[Bool](length=n, fill=False)
            done[7] = True
            s_out[7] = Int32(777)
            var sn = lane_local_scores(
                n,
                r_texts,
                q_texts,
                lc,
                (FIRST_SENTINEL, SECOND_SENTINEL),
                2,
                s_out.unsafe_ptr(),
                done.unsafe_ptr(),
            )
            var want_newly = 0
            for i in range(n):
                var lbl = String("gcd_scores g=", g, " ", shape_names[k_idx], " i=", i)
                if i == 7:
                    assert_true(done[i], String(lbl, " presettled stays True"))
                    assert_equal(Int(s_out[i]), 777, String(lbl, " presettled not double-scaled"))
                elif is_sent[i]:
                    assert_true(not done[i], String(lbl, " sentinel unsettled"))
                    assert_equal(Int(s_out[i]), -1, String(lbl, " sentinel score untouched"))
                else:
                    want_newly += 1
                    assert_true(done[i], String(lbl, " clean settled"))
                    var want = end_of(Span(refs[i]), Span(qs[i]), c, g)[0]
                    assert_equal(Int(s_out[i]), want, String(lbl, " exact score"))
                    if i == 0:
                        assert_equal(want, 254 * g, String(lbl, " boundary 254*g"))
                    elif i == 1:
                        assert_equal(want, 255 * g, String(lbl, " boundary 255*g"))
                    elif i == 2:
                        assert_equal(want, 256 * g, String(lbl, " boundary 256*g"))
            assert_equal(sn, want_newly, String("gcd_scores count g=", g, " ", shape_names[k_idx]))

            # 2b. `lane_local_ends` (forward & reverse) with:
            #   - `known_mode = 0`: no `known_scores`
            #   - `known_mode = 1`: divisible `known_scores` on unsettled, odd 777 on pre-settled pair 7
            #   - `known_mode = 2`: non-divisible `known_scores` on unsettled pair 8 (forces scale=1 fallback)
            for rev in [False, True]:
                var exact_known = List[Int32](length=n, fill=0)
                var exact_re = List[Int32](length=n, fill=0)
                var exact_qe = List[Int32](length=n, fill=0)
                for i in range(n):
                    if not is_sent[i]:
                        var w: Tuple[Int, Int, Int, Bool]
                        if rev:
                            var rr = reversed_list(Span(refs[i]))
                            var qq = reversed_list(Span(qs[i]))
                            w = end_of(Span(rr), Span(qq), c, g)
                        else:
                            w = end_of(Span(refs[i]), Span(qs[i]), c, g)
                        exact_known[i] = Int32(w[0])
                        exact_re[i] = Int32(w[1])
                        exact_qe[i] = Int32(w[2])
                exact_known[7] = Int32(777)  # odd known score on pre-settled pair

                var known_modes = 3 if g > 1 else 2
                for km in range(known_modes):
                    var es = List[Int32](length=n, fill=-1)
                    var ere = List[Int32](length=n, fill=-1)
                    var eqe = List[Int32](length=n, fill=-1)
                    var edone = List[Bool](length=n, fill=False)
                    edone[7] = True
                    es[7] = Int32(333)
                    ere[7] = Int32(11)
                    eqe[7] = Int32(22)
                    var kvec = exact_known.copy()
                    if km == 2:
                        # Make an unsettled pair carry a non-divisible known_score so `_try_scale_known_scores`
                        # returns False and `lane_local_ends` falls back cleanly to `scale = 1`.
                        kvec[8] = Int32(Int(exact_known[8]) + 1)
                    var kptr = kvec.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
                    var en = lane_local_ends(
                        n,
                        r_texts,
                        q_texts,
                        lc,
                        (FIRST_SENTINEL, SECOND_SENTINEL),
                        2,
                        es.unsafe_ptr(),
                        ere.unsafe_ptr(),
                        eqe.unsafe_ptr(),
                        edone.unsafe_ptr(),
                        rev,
                        Optional[Pointer[Int32, ImmUntrackedOrigin]](kptr) if km > 0 else None,
                    )
                    var want_en = 0
                    for i in range(n):
                        var lbl = String("gcd_ends g=", g, " ", shape_names[k_idx], " rev=", rev, " km=", km, " i=", i)
                        if i == 7:
                            assert_true(edone[i], String(lbl, " presettled stays True"))
                            assert_equal(Int(es[i]), 333, String(lbl, " presettled score untouched"))
                            assert_equal(Int(ere[i]), 11, String(lbl, " presettled ref_end untouched"))
                            assert_equal(Int(eqe[i]), 22, String(lbl, " presettled qry_end untouched"))
                        elif is_sent[i]:
                            assert_true(not edone[i], String(lbl, " sentinel unsettled"))
                            assert_equal(Int(es[i]), -1, String(lbl, " sentinel score untouched"))
                        elif km == 2 and i == 8:
                            # Wrong known_score is above optimum; just verify it did not crash or disturb neighbors.
                            if edone[i]:
                                want_en += 1
                        else:
                            want_en += 1
                            assert_true(edone[i], String(lbl, " clean settled"))
                            assert_equal(Int(es[i]), Int(exact_known[i]), String(lbl, " score"))
                            assert_equal(Int(ere[i]), Int(exact_re[i]), String(lbl, " ref_end"))
                            assert_equal(Int(eqe[i]), Int(exact_qe[i]), String(lbl, " qry_end"))
                    assert_equal(en, want_en, String("gcd_ends count g=", g, " ", shape_names[k_idx], " km=", km))
                    _ = kvec[0]
            _ = rp[0][0]
            _ = rp[1][0]
            _ = qp[0][0]
            _ = qp[1][0]

    # 3. Int32 overflow guard: `scale = 1_000_000_000` (0 matches -> 0, 2 matches -> 2e9, 5 matches -> unsettled).
    var ov_costs = LocalCosts.symmetric(1_000_000_000, -2_000_000_000, -2_000_000_000, -1_000_000_000)
    assert_equal(ov_costs.gcd_scale(), 1_000_000_000, "overflow gcd_scale")
    var ov_refs: List[String] = ["CCCC", "AA", "AAAAA", "AAA"]
    var ov_qs: List[String] = ["GGGG", "AA", "AAAAA", "AAA"]
    var ov_s = List[Int32](length=4, fill=-1)
    var ov_done = List[Bool](length=4, fill=False)
    var ov_n = lane_local_scores(
        4,
        StringTexts.of(ov_refs),
        StringTexts.of(ov_qs),
        ov_costs,
        (FIRST_SENTINEL, SECOND_SENTINEL),
        1,
        ov_s.unsafe_ptr(),
        ov_done.unsafe_ptr(),
    )
    assert_equal(ov_n, 2, "overflow lane_local_scores settled count")
    assert_true(ov_done[0] and Int(ov_s[0]) == 0, "overflow 0 matches settles to 0")
    assert_true(ov_done[1] and Int(ov_s[1]) == 2_000_000_000, "overflow 2 matches settles to 2e9")
    assert_true(not ov_done[2], "overflow 5 matches unsettled")
    assert_true(not ov_done[3], "overflow 3 matches unsettled")

    var ov_es = List[Int32](length=4, fill=-1)
    var ov_ere = List[Int32](length=4, fill=-1)
    var ov_eqe = List[Int32](length=4, fill=-1)
    var ov_edone = List[Bool](length=4, fill=False)
    var ov_en = lane_local_ends(
        4,
        StringTexts.of(ov_refs),
        StringTexts.of(ov_qs),
        ov_costs,
        (FIRST_SENTINEL, SECOND_SENTINEL),
        1,
        ov_es.unsafe_ptr(),
        ov_ere.unsafe_ptr(),
        ov_eqe.unsafe_ptr(),
        ov_edone.unsafe_ptr(),
    )
    assert_equal(ov_en, 2, "overflow lane_local_ends settled count")
    assert_true(ov_edone[0] and Int(ov_es[0]) == 0, "overflow ends 0 matches")
    assert_true(ov_edone[1] and Int(ov_es[1]) == 2_000_000_000, "overflow ends 2 matches")
    assert_equal(Int(ov_ere[1]), 2, "overflow ends 2 matches ref_end")
    assert_equal(Int(ov_eqe[1]), 2, "overflow ends 2 matches qry_end")
    assert_true(not ov_edone[2], "overflow ends 5 matches unsettled")
    assert_true(not ov_edone[3], "overflow ends 3 matches unsettled")
    _ = ov_refs[0]
    _ = ov_qs[0]

    # 4. Batched `scores(..., Scoring.dna(), Mode.local())` parity vs single-pair `score` (exact gcd=2 path).
    var dna = Scoring.dna()
    var b_refs = List[String](capacity=140)
    var b_qs = List[String](capacity=140)
    var exact_lens: List[Int] = [0, 1, 126, 127, 128, 253, 254, 255, 256, 300]
    for l in exact_lens:
        var s = "A" * l
        b_refs.append(s)
        b_qs.append(s)
    for i in range(130):
        var rl = 10 + (i * 13) % 280
        var ql = 10 + (i * 17) % 280
        var r = _pseudo_dna(rl, UInt64(110000 + i))
        var q: List[UInt8]
        if i % 3 == 0:
            q = _mutated_bytes(r, UInt64(111000 + i), sub_pct=8, indel_pct=4)
            while len(q) > ql:
                _ = q.pop()
        else:
            q = _pseudo_dna(ql, UInt64(112000 + i))
        b_refs.append(text_of(Span(r)))
        b_qs.append(text_of(Span(q)))
    var b_got = scores(b_refs, b_qs, dna, Mode.local(), placement=Placement.on_cpu(4))
    assert_equal(len(b_got), len(b_refs), "Scoring.dna batch length")
    for i in range(len(b_refs)):
        var want = score(b_refs[i], b_qs[i], dna, Mode.local())
        assert_equal(b_got[i], want, String("Scoring.dna local parity i=", i))

    # 5. `search(..., Mode.local(2), ...)` 1T vs 18T parity with gcd=2 affine costs across 254*2=508 boundary.
    var db = List[String](capacity=260)
    var q_seed = _pseudo_dna(260, UInt64(120000))
    var query = text_of(Span(q_seed))
    for i in range(256):
        if i < 4:
            db.append(String(query[byte = 0 : 253 + i]))
        elif i == 4 or i == 5:
            db.append(text_of(Span(_pseudo_dna(120 + i * 7, UInt64(120500 + i)))))
        elif i % 2 == 0:
            db.append(text_of(Span(_pseudo_dna(180 + (i % 60), UInt64(121000 + i)))))
        else:
            var m = _mutated_bytes(q_seed, UInt64(122000 + i), sub_pct=6, indel_pct=2)
            db.append(text_of(Span(m)))
    for c_idx in range(2):
        var sc_costs = Costs.affine(4, 4, 2) if c_idx == 0 else Costs.affine(4, 6, 2)
        var base_h = search(db, query, sc_costs, Mode.local(2), threads=1)
        var got_h = search(db, query, sc_costs, Mode.local(2), threads=18)
        assert_equal(len(got_h), len(base_h), String("search gcd=2 len c=", c_idx))
        for i in range(len(base_h)):
            assert_equal(got_h[i].index, base_h[i].index, String("search gcd=2 index c=", c_idx, " i=", i))
            assert_equal(got_h[i].score, base_h[i].score, String("search gcd=2 score c=", c_idx, " i=", i))
        var base_a = search(db, query, sc_costs, Mode.local(2), best=16, aligned=True, threads=1)
        var got_a = search(db, query, sc_costs, Mode.local(2), best=16, aligned=True, threads=18)
        assert_equal(len(got_a), len(base_a), String("search gcd=2 aligned len c=", c_idx))
        for i in range(len(base_a)):
            assert_equal(got_a[i].index, base_a[i].index, String("search gcd=2 aln index c=", c_idx, " i=", i))
            assert_equal(got_a[i].score, base_a[i].score, String("search gcd=2 aln score c=", c_idx, " i=", i))
            assert_equal(
                got_a[i].alignment.value().cigar,
                base_a[i].alignment.value().cigar,
                String("search gcd=2 aln cigar c=", c_idx, " i=", i),
            )
        # Sentinels in a gcd=2 local search must raise UNKNOWN_SYMBOL consistently on 1T and 18T.
        for sv in [FIRST_SENTINEL, SECOND_SENTINEL]:
            var db_sent = db.copy()
            var poisoned = q_seed.copy()
            poisoned[10] = sv
            db_sent[4] = text_of(Span(poisoned))
            for t in [1, 18]:
                var caught = False
                var kind = ErrorKind.INVALID_ARGUMENT
                try:
                    _ = search(db_sent, query, sc_costs, Mode.local(2), threads=t)
                except e:
                    caught = True
                    kind = e.kind
                _assert_unknown_symbol(caught, kind, String("search gcd=2 sentinel c=", c_idx, " sv=", sv, " t=", t))


def _check_side_by_side_broadcast_width[width: Int]() raises:
    var counts: List[Int] = [0, 1, 7, 8, 9, 16, 17, 33]
    var group_sizes: List[Int] = [0, 1, width // 2, width - 1, width]
    var pads: List[Int] = [-1, 0x5A, Int(FIRST_SENTINEL), Int(SECOND_SENTINEL)]
    var staging = List[UInt8]()

    for count in counts:
        var stride = ((max(count, 1) + BLOCK - 1) // BLOCK) * BLOCK
        for sent_mode in range(3):
            var raw = List[UInt8](capacity=count)
            for p in range(count):
                raw.append(UInt8(0x20 + ((p * 37 + count * 13) % 90)))
            var expected_sent = False
            if count > 0 and sent_mode == 1:
                raw[0] = FIRST_SENTINEL
                expected_sent = True
            elif count > 0 and sent_mode == 2:
                raw[count - 1] = SECOND_SENTINEL
                expected_sent = True
            var texts = SpanTexts.of(Span(raw))

            for m_count in group_sizes:
                var members = List[Int](capacity=m_count)
                for m in range(m_count):
                    members.append(m)
                for rev in [False, True]:
                    for pad in pads:
                        var buf = List[UInt8](length=stride * width, fill=UInt8(0xA5))
                        var got_sent = side_by_side[SpanTexts, width](
                            texts, members, count, staging, buf.unsafe_ptr(), rev, pad
                        )
                        var want_sent = expected_sent and m_count > 0
                        var lbl = String(
                            "bcast w=",
                            width,
                            " count=",
                            count,
                            " m=",
                            m_count,
                            " rev=",
                            rev,
                            " pad=",
                            pad,
                            " sm=",
                            sent_mode,
                        )
                        assert_equal(got_sent, want_sent, String(lbl, " sentinel"))
                        if m_count == 0:
                            continue
                        if pad >= 0:
                            var fill = UInt8(pad)
                            for p in range(stride):
                                for lane in range(width):
                                    var want: UInt8
                                    if lane < m_count and p < count:
                                        want = raw[count - 1 - p] if rev else raw[p]
                                    else:
                                        want = fill
                                    assert_equal(
                                        Int(buf[p * width + lane]),
                                        Int(want),
                                        String(lbl, " p=", p, " lane=", lane),
                                    )
                        else:
                            for p in range(count):
                                var want = raw[count - 1 - p] if rev else raw[p]
                                for lane in range(m_count):
                                    assert_equal(
                                        Int(buf[p * width + lane]),
                                        Int(want),
                                        String(lbl, " p=", p, " lane=", lane),
                                    )
            _ = raw


def _make_padded_case(
    width: Int, min_len: Int, all_equal: Bool, sent_where: Int, seed: Int
) -> Tuple[List[List[UInt8]], Int, Bool]:
    var seqs = List[List[UInt8]](capacity=width)
    var max_len = 0
    var has_sent = False
    for lane in range(width):
        var l: Int
        if all_equal:
            l = min_len
        elif lane == 0:
            l = min_len
        else:
            var extra_opts: List[Int] = [0, 1, 7, 8, 9, 15, 20]
            l = min_len + extra_opts[(lane + seed) % len(extra_opts)]
        if l > max_len:
            max_len = l
        var s = List[UInt8](capacity=l)
        for p in range(l):
            s.append(UInt8(0x21 + ((p * 29 + lane * 17 + seed * 7) % 85)))
        if sent_where == 1 and lane == width - 1 and min_len > 0:
            s[0] = FIRST_SENTINEL
            has_sent = True
        elif sent_where == 2 and not all_equal and lane == 1 and l > min_len:
            s[l - 1] = SECOND_SENTINEL
            has_sent = True
        elif sent_where == 3 and lane == 0 and l > 0:
            s[l - 1] = SECOND_SENTINEL
            has_sent = True
        seqs.append(s^)
    return (seqs^, max_len, has_sent)


def _check_side_by_side_padded_direct_width[width: Int]() raises:
    var min_lens: List[Int] = [0, 7, 8, 9, 16, 17]
    var pads: List[Int] = [0x5A, Int(FIRST_SENTINEL), Int(SECOND_SENTINEL)]
    var members = List[Int](capacity=width)
    for m in range(width):
        members.append(m)
    var staging = List[UInt8]()

    for min_len in min_lens:
        for all_equal in [False, True]:
            for sent_where in range(4):
                var item = _make_padded_case(width, min_len, all_equal, sent_where, min_len * 3 + width)
                var seqs = item[0].copy()
                var max_len = item[1]
                var want_sent = item[2]
                var stride = ((max(max_len, 1) + BLOCK - 1) // BLOCK) * BLOCK

                var str_seqs = List[String](capacity=width)
                for i in range(width):
                    str_seqs.append(text_of(Span(seqs[i])))
                var packed = _pack_byte_texts(seqs)

                for pad in pads:
                    var fill = UInt8(pad)
                    var lbl = String(
                        "pad_direct w=",
                        width,
                        " min=",
                        min_len,
                        " eq=",
                        all_equal,
                        " sw=",
                        sent_where,
                        " pad=",
                        pad,
                    )

                    # StringTexts padded direct.
                    var s_buf = List[UInt8](length=stride * width, fill=UInt8(0xA5))
                    var s_sent = side_by_side[StringTexts, width](
                        StringTexts.of(str_seqs), members, max_len, staging, s_buf.unsafe_ptr(), False, pad
                    )
                    assert_equal(s_sent, want_sent, String(lbl, " StringTexts sentinel"))

                    # ByteTexts padded direct.
                    var b_buf = List[UInt8](length=stride * width, fill=UInt8(0xA5))
                    var b_texts = ByteTexts(
                        packed[0].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
                        packed[1].unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin](),
                    )
                    var b_sent = side_by_side[ByteTexts, width](
                        b_texts, members, max_len, staging, b_buf.unsafe_ptr(), False, pad
                    )
                    assert_equal(b_sent, want_sent, String(lbl, " ByteTexts sentinel"))

                    for p in range(stride):
                        for lane in range(width):
                            var want = seqs[lane][p] if p < len(seqs[lane]) else fill
                            assert_equal(
                                Int(s_buf[p * width + lane]),
                                Int(want),
                                String(lbl, " StringTexts p=", p, " lane=", lane),
                            )
                            assert_equal(
                                Int(b_buf[p * width + lane]),
                                Int(want),
                                String(lbl, " ByteTexts p=", p, " lane=", lane),
                            )
                _ = str_seqs[0]
                _ = packed[0]
                _ = packed[1]


def test_side_by_side_broadcast_and_padded_direct_torture() raises:
    """Torture tests `side_by_side` `SpanTexts` broadcast and `StringTexts`/`ByteTexts` padded direct
    paths across `width = 8, 16, 32, 64` against a naive byte-by-byte reference."""
    _check_side_by_side_broadcast_width[8]()
    _check_side_by_side_broadcast_width[16]()
    _check_side_by_side_broadcast_width[32]()
    _check_side_by_side_broadcast_width[64]()
    _check_side_by_side_padded_direct_width[8]()
    _check_side_by_side_padded_direct_width[16]()
    _check_side_by_side_padded_direct_width[32]()
    _check_side_by_side_padded_direct_width[64]()


def _scalar_revcomp_byte(c: UInt8) -> UInt8:
    return UInt8(3) - c if c < UInt8(4) else UInt8(4)


def _check_revcomp_into_buf(src: List[UInt8], mut padded_dst: List[UInt8], label: String) raises:
    var n = len(src)
    comptime GUARD = 16
    comptime CANARY = UInt8(0xA5)
    padded_dst.resize(unsafe_uninit_length=n + 2 * GUARD)
    for i in range(len(padded_dst)):
        padded_dst[i] = CANARY
    revcomp_into(padded_dst.unsafe_ptr().unsafe_offset(GUARD), src.unsafe_ptr().as_imm(), n)
    for i in range(GUARD):
        assert_equal(Int(padded_dst[i]), Int(CANARY), String(label, " pre-guard[", i, "]"))
        assert_equal(Int(padded_dst[GUARD + n + i]), Int(CANARY), String(label, " post-guard[", i, "]"))
    for i in range(n):
        var want = _scalar_revcomp_byte(src[n - 1 - i])
        assert_equal(Int(padded_dst[GUARD + i]), Int(want), String(label, " revcomp[", i, "]"))


def _check_build_qseq0_buf(mut aligner: LongAligner, src: List[UInt8], label: String) raises:
    var n = len(src)
    aligner._build_qseq0(Span(src))
    assert_equal(len(aligner.qseq0), 2 * n, String(label, " qseq0 len"))
    for i in range(n):
        assert_equal(Int(aligner.qseq0[i]), Int(src[i]), String(label, " fwd[", i, "]"))
        var want_rc = _scalar_revcomp_byte(src[n - 1 - i])
        assert_equal(Int(aligner.qseq0[n + i]), Int(want_rc), String(label, " rc[", i, "]"))


def test_revcomp_into_and_build_qseq0_parity_torture() raises:
    """Tortures SIMD `revcomp_into`, `LongAligner._build_qseq0`, and `LongAligner.align` (fwd & rev)
    across lengths `0, 1, 7, 15, 16, 17, 31, 32, 33, 35`, values `0, 1, 2, 3, 4, 5, 255`,
    guard bytes, and buffer reuse (`33 -> 16 -> 0`)."""
    var lengths = [0, 1, 7, 15, 16, 17, 31, 32, 33, 35]
    var values: List[UInt8] = [0, 1, 2, 3, 4, 5, 255]

    # 1. Direct revcomp_into and _build_qseq0 across every length x uniform value and mixed values.
    var padded_dst = List[UInt8]()
    var buf_aligner = LongAligner()

    for ln in lengths:
        for v in values:
            var seq = List[UInt8](length=ln, fill=v)
            var lbl = String("uniform len=", ln, " val=", Int(v))
            _check_revcomp_into_buf(seq, padded_dst, lbl)
            _check_build_qseq0_buf(buf_aligner, seq, lbl)

        # Mixed sequence cycling all 7 values across every SIMD/tail lane.
        var mixed = List[UInt8](capacity=ln)
        for i in range(ln):
            mixed.append(values[(i * 3 + ln) % len(values)])
        var mlbl = String("mixed len=", ln)
        _check_revcomp_into_buf(mixed, padded_dst, mlbl)
        _check_build_qseq0_buf(buf_aligner, mixed, mlbl)

    # 2. Explicit buffer reuse sequence: 33 -> 16 -> 0 -> 35 -> 33 -> 16 -> 0 -> 17 -> 1 -> 32 -> 15 -> 7 -> 0.
    var reuse_lens = [33, 16, 0, 35, 33, 16, 0, 17, 1, 32, 15, 7, 0]
    for step in range(len(reuse_lens)):
        var ln = reuse_lens[step]
        var seq = List[UInt8](capacity=ln)
        for i in range(ln):
            seq.append(values[(i + step * 2) % len(values)])
        var lbl = String("reuse step=", step, " len=", ln)
        _check_revcomp_into_buf(seq, padded_dst, lbl)
        _check_build_qseq0_buf(buf_aligner, seq, lbl)

    # 3. End-to-end LongAligner.align parity (forward & reverse-complement seeds) across lengths
    # 0, 1, 7, 15, 16, 17, 31, 32, 33, 35 and reuse 33 -> 16 -> 0 (plus invalid values 5, 255).
    var ref_raw = _pseudo_dna(300, 314159)
    var ref_enc = encode_nt4(Span(ref_raw))
    var preset = LongPreset.map_hifi()
    preset.min_cnt = 1
    preset.min_chain_score = 1
    preset.min_dp_max = 1
    var reused = LongAligner()
    var end_lens = [0, 1, 7, 15, 16, 17, 31, 32, 33, 35, 33, 16, 0]
    for step in range(len(end_lens)):
        var ln = end_lens[step]
        var fwd_q = List[UInt8](capacity=ln)
        for i in range(ln):
            # Include valid wildcard 4 occasionally away from the exact anchor seed.
            if ln >= 20 and i == ln - 1:
                fwd_q.append(UInt8(4))
            else:
                fwd_q.append(ref_enc[80 + i])
        var rev_q = _revcomp_nt4(Span(fwd_q))
        var fwd_seeds = List[Seed]()
        var rev_seeds = List[Seed]()
        if ln > 0:
            var span_len = min(ln, 15)
            fwd_seeds.append(Seed(80, 0, span_len, False, False))
            # Reverse seed: query pos is on the forward strand of `rev_q` matching ref [80..80+span_len).
            rev_seeds.append(Seed(80, ln - span_len, span_len, True, False))

        var fresh_fwd = LongAligner()
        var got_fwd = reused.align(Span(ref_enc), Span(fwd_q), Span(fwd_seeds), preset, name_hash("q_fwd"), 0)
        var want_fwd = fresh_fwd.align(Span(ref_enc), Span(fwd_q), Span(fwd_seeds), preset, name_hash("q_fwd"), 0)
        _assert_long_aligns_equal(got_fwd, want_fwd, String("align_fwd step=", step, " len=", ln))

        var fresh_rev = LongAligner()
        var got_rev = reused.align(Span(ref_enc), Span(rev_q), Span(rev_seeds), preset, name_hash("q_rev"), 0)
        var want_rev = fresh_rev.align(Span(ref_enc), Span(rev_q), Span(rev_seeds), preset, name_hash("q_rev"), 0)
        _assert_long_aligns_equal(got_rev, want_rev, String("align_rev step=", step, " len=", ln))

        if ln == 0:
            assert_equal(len(got_fwd), 0, "empty fwd must produce 0 alignments")
            assert_equal(len(got_rev), 0, "empty rev must produce 0 alignments")
        elif ln >= 15:
            assert_true(len(got_fwd) >= 1, String("fwd len=", ln, " expected alignment"))
            assert_true(not got_fwd[0].reverse, String("fwd len=", ln, " must be forward strand"))
            assert_true(len(got_rev) >= 1, String("rev len=", ln, " expected alignment"))
            assert_true(got_rev[0].reverse, String("rev len=", ln, " must be reverse strand"))

    # Confirm invalid bytes 5 and 255 raise UNKNOWN_SYMBOL and leave reused aligner clean.
    for bad_val in [UInt8(5), UInt8(255)]:
        var bad_q = List[UInt8](capacity=20)
        for i in range(20):
            bad_q.append(ref_enc[80 + i])
        bad_q[10] = bad_val
        var bad_seeds = List[Seed]()
        bad_seeds.append(Seed(80, 0, 10, False, False))
        var raised = False
        try:
            _ = reused.align(Span(ref_enc), Span(bad_q), Span(bad_seeds), preset, name_hash("bad"), 0)
        except e:
            assert_equal(e.kind, ErrorKind.UNKNOWN_SYMBOL, String("bad_val=", Int(bad_val)))
            raised = True
        assert_true(raised, String("expected UNKNOWN_SYMBOL for bad_val=", Int(bad_val)))

    # Final clean 33 -> 16 -> 0 reuse check after errors.
    for ln in [33, 16, 0]:
        var q = List[UInt8](capacity=ln)
        for i in range(ln):
            q.append(ref_enc[80 + i])
        var rq = _revcomp_nt4(Span(q))
        var rs = List[Seed]()
        if ln > 0:
            rs.append(Seed(80, max(ln - 15, 0), min(ln, 15), True, False))
        var fresh = LongAligner()
        var got = reused.align(Span(ref_enc), Span(rq), Span(rs), preset, name_hash("after_err"), 0)
        var want = fresh.align(Span(ref_enc), Span(rq), Span(rs), preset, name_hash("after_err"), 0)
        _assert_long_aligns_equal(got, want, String("after_err rev len=", ln))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
