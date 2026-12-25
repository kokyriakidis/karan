"""
Seed-anchored alignment (`Aligner.align_seeded`) for megabase-length alleles (`Mode.GLOBAL`) and fast SV-tolerant
semi-global read placement (`Mode.INFIX`).

Chains collinear forward-strand exact anchors in O(N log N) (bounded-window diagonal DP combined with a Fenwick tree
for arbitrary-length structural variant jumps), coalesces abutting match runs, and fills only the inter-anchor gaps
and ends through the reusable WFA/A*PA workspace of `Aligner`.
"""

from std.bit import count_leading_zeros, count_trailing_zeros
from std.memory import unsafe_memset
from std.sys import size_of

from .cigar import CigarWriter, run_letter, run_length
from .common import FIRST_SENTINEL, ImmSpan
from .engines import aligned_within, optional
from .errors import AlignmentError, ErrorKind
from .gap_affine import KEPT_BYTES
from .long_types import Seed
from .modes import Alignment, Band, Costs, Mode, Ties
from .penalties import penalties_of
from .search_space import SearchSpace, SeededSpace

comptime DEFAULT_MAX_GAP_WFA = 16384
"""Largest inter-anchor gap dimension sent to exact WFA; larger divergent bubbles emit D+I directly."""
comptime _CHAIN_WINDOW = 64
"""Local predecessor window checked with diagonal-drift penalty before the global Fenwick SV jump."""
comptime _SV_JUMP_PENALTY = 64
"""Flat chaining penalty for a long-range SV jump via the Fenwick tree."""


@always_inline
def _ins_cost(costs: Costs, n: Int) -> Int:
    if n <= 0:
        return 0
    var c1 = costs.opening + n * costs.extension
    if costs.opening2 >= 0:
        var c2 = costs.opening2 + n * costs.extension2
        if c2 < c1:
            return c2
    return c1


@always_inline
def _del_cost(costs: Costs, n: Int) -> Int:
    if n <= 0:
        return 0
    var c1 = costs.deletion_opening + n * costs.deletion_extension
    if costs.deletion_opening2 >= 0:
        var c2 = costs.deletion_opening2 + n * costs.deletion_extension2
        if c2 < c1:
            return c2
    return c1


@fieldwise_init
struct _Anchor(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var r: Int
    var q: Int
    var span: Int


def _has_sentinel(text: ImmSpan[UInt8, _]) -> Bool:
    """Fast 4-way unrolled NEON-friendly `umax` scan for 0xFE / 0xFF end-marker bytes."""
    comptime CHUNK = 16
    var ptr = text.unsafe_ptr()
    var count = len(text)
    if count >= CHUNK:
        var acc0 = SIMD[DType.uint8, CHUNK](0)
        var i = 0
        if count >= 4 * CHUNK:
            var acc1 = SIMD[DType.uint8, CHUNK](0)
            var acc2 = SIMD[DType.uint8, CHUNK](0)
            var acc3 = SIMD[DType.uint8, CHUNK](0)
            while i + 4 * CHUNK <= count:
                acc0 = max(acc0, ptr.unsafe_offset(i).unsafe_load[width=CHUNK]())
                acc1 = max(acc1, ptr.unsafe_offset(i + CHUNK).unsafe_load[width=CHUNK]())
                acc2 = max(acc2, ptr.unsafe_offset(i + 2 * CHUNK).unsafe_load[width=CHUNK]())
                acc3 = max(acc3, ptr.unsafe_offset(i + 3 * CHUNK).unsafe_load[width=CHUNK]())
                i += 4 * CHUNK
            acc0 = max(max(acc0, acc1), max(acc2, acc3))
        while i + CHUNK <= count:
            acc0 = max(acc0, ptr.unsafe_offset(i).unsafe_load[width=CHUNK]())
            i += CHUNK
        if i < count:
            acc0 = max(acc0, ptr.unsafe_offset(count - CHUNK).unsafe_load[width=CHUNK]())
        return acc0.reduce_max() >= FIRST_SENTINEL
    for i in range(count):
        if ptr[unsafe_offset=i] >= FIRST_SENTINEL:
            return True
    return False


def _refuse_sentinels(reference: ImmSpan[UInt8, _], query: ImmSpan[UInt8, _]) raises AlignmentError:
    """Raises on a 0xFE or 0xFF byte, matching `engines.refuse_sentinels` using `umax` SIMD."""
    if _has_sentinel(reference) or _has_sentinel(query):
        raise AlignmentError(ErrorKind.UNKNOWN_SYMBOL, "a 0xFE or 0xFF byte, the wavefront's end markers")


def _exact_match(reference: ImmSpan[UInt8, _], query: ImmSpan[UInt8, _], r: Int, q: Int, span: Int) -> Bool:
    if span <= 0:
        return True
    var rp = reference.unsafe_ptr().unsafe_offset(r)
    var qp = query.unsafe_ptr().unsafe_offset(q)
    if span >= 32:
        var i = 0
        while i + 32 <= span:
            var diff = rp.unsafe_offset(i).unsafe_load[width=32]() ^ qp.unsafe_offset(i).unsafe_load[width=32]()
            if diff.reduce_max() != 0:
                return False
            i += 32
        if i < span:
            var tail = (
                rp.unsafe_offset(span - 32).unsafe_load[width=32]()
                ^ qp.unsafe_offset(span - 32).unsafe_load[width=32]()
            )
            return tail.reduce_max() == 0
        return True
    if span >= 16:
        var head = rp.unsafe_load[width=16]() ^ qp.unsafe_load[width=16]()
        var tail = (
            rp.unsafe_offset(span - 16).unsafe_load[width=16]() ^ qp.unsafe_offset(span - 16).unsafe_load[width=16]()
        )
        return max(head, tail).reduce_max() == 0
    if span >= 8:
        var head = rp.unsafe_bitcast[UInt64]().unsafe_load() ^ qp.unsafe_bitcast[UInt64]().unsafe_load()
        var tail = (
            rp.unsafe_offset(span - 8).unsafe_bitcast[UInt64]().unsafe_load()
            ^ qp.unsafe_offset(span - 8).unsafe_bitcast[UInt64]().unsafe_load()
        )
        return (head | tail) == 0
    for i in range(span):
        if rp[unsafe_offset=i] != qp[unsafe_offset=i]:
            return False
    return True


def _common_prefix_len(
    reference: ImmSpan[UInt8, _],
    query: ImmSpan[UInt8, _],
    r0: Int,
    q0: Int,
    limit: Int,
) -> Int:
    """Exact common prefix length of `reference[r0:]` and `query[q0:]`, up to `limit` bytes."""
    if limit <= 0:
        return 0
    comptime CHUNK = 32
    var rp = reference.unsafe_ptr().unsafe_offset(r0)
    var qp = query.unsafe_ptr().unsafe_offset(q0)
    var i = 0
    while i + CHUNK <= limit:
        var diff = rp.unsafe_offset(i).unsafe_load[width=CHUNK]() ^ qp.unsafe_offset(i).unsafe_load[width=CHUNK]()
        if diff.reduce_max() != 0:
            break
        i += CHUNK
    while i + 8 <= limit:
        var diff64 = (
            rp.unsafe_offset(i).unsafe_bitcast[UInt64]().unsafe_load()
            ^ qp.unsafe_offset(i).unsafe_bitcast[UInt64]().unsafe_load()
        )
        if diff64 != 0:
            return i + (Int(count_trailing_zeros(diff64)) >> 3)
        i += 8
    while i < limit and rp[unsafe_offset=i] == qp[unsafe_offset=i]:
        i += 1
    return i


def _common_suffix_len(
    reference: ImmSpan[UInt8, _],
    query: ImmSpan[UInt8, _],
    r_end: Int,
    q_end: Int,
    limit: Int,
) -> Int:
    """Exact common suffix length ending at `reference[:r_end]` and `query[:q_end]`, up to `limit` bytes."""
    if limit <= 0:
        return 0
    comptime CHUNK = 32
    var rp = reference.unsafe_ptr().unsafe_offset(r_end)
    var qp = query.unsafe_ptr().unsafe_offset(q_end)
    var i = 0
    while i + CHUNK <= limit:
        var diff = (
            rp.unsafe_offset(-(i + CHUNK)).unsafe_load[width=CHUNK]()
            ^ qp.unsafe_offset(-(i + CHUNK)).unsafe_load[width=CHUNK]()
        )
        if diff.reduce_max() != 0:
            break
        i += CHUNK
    while i + 8 <= limit:
        var diff64 = (
            rp.unsafe_offset(-(i + 8)).unsafe_bitcast[UInt64]().unsafe_load()
            ^ qp.unsafe_offset(-(i + 8)).unsafe_bitcast[UInt64]().unsafe_load()
        )
        if diff64 != 0:
            return i + (Int(count_leading_zeros(diff64)) >> 3)
        i += 8
    while i < limit and rp[unsafe_offset=-(i + 1)] == qp[unsafe_offset=-(i + 1)]:
        i += 1
    return i


@always_inline
def _q_rank_ptr(uniq: ImmPointer[Int, _], m_q: Int, val: Int) -> Int:
    """Largest 1-based rank k with uniq[k - 1] <= val, or 0 if none."""
    var lo = 0
    var hi = m_q
    while lo < hi:
        var mid = lo + ((hi - lo) >> 1)
        if uniq[unsafe_offset=mid] <= val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def _fill_bytes_int(p: MutPointer[Int, _], n: Int, byte_val: UInt8):
    if n > 0:
        unsafe_memset(p.unsafe_bitcast[UInt8](), byte_val, n * size_of[Int]())


@always_inline
def _min_gap_cost(costs: Costs, dr: Int, dq: Int) -> Int:
    var ddiff = abs(dr - dq)
    if ddiff == 0:
        return 0
    return _del_cost(costs, ddiff) if dr > dq else _ins_cost(costs, ddiff)


def _collect_verified_anchors(
    reference: ImmSpan[UInt8, _],
    query: ImmSpan[UInt8, _],
    seeds: ImmSpan[Seed, _],
) -> List[_Anchor]:
    """Filters forward-strand in-bounds exact-matching seeds, sorts by `(r, q, -span)`, and deduplicates `(r, q)`."""
    var rlen = len(reference)
    var qlen = len(query)
    var raw = List[_Anchor](capacity=len(seeds))
    var is_sorted = True
    var has_dup = False
    var prev_r = 0
    var prev_q = 0
    var prev_span = 0
    var has_prev = False
    for i in range(len(seeds)):
        var s = seeds[i]
        if s.reverse or s.span <= 0:
            continue
        if s.reference < 0 or s.query < 0 or s.reference + s.span > rlen or s.query + s.span > qlen:
            continue
        if not _exact_match(reference, query, s.reference, s.query, s.span):
            continue
        if has_prev:
            if s.reference < prev_r or (s.reference == prev_r and s.query < prev_q):
                is_sorted = False
            elif s.reference == prev_r and s.query == prev_q:
                has_dup = True
                if s.span > prev_span:
                    is_sorted = False
        prev_r = s.reference
        prev_q = s.query
        prev_span = s.span
        has_prev = True
        raw.append(_Anchor(s.reference, s.query, s.span))
    var n = len(raw)
    if n == 0:
        return List[_Anchor]()
    if is_sorted and not has_dup:
        return raw^

    if not is_sorted:

        def by_rq(a: _Anchor, b: _Anchor) -> Bool:
            if a.r != b.r:
                return a.r < b.r
            if a.q != b.q:
                return a.q < b.q
            return a.span > b.span

        sort(Span(raw), by_rq)
    var anchors = List[_Anchor](capacity=n)
    for a in raw:
        if len(anchors) > 0:
            var prev = anchors[len(anchors) - 1]
            if prev.r == a.r and prev.q == a.q:
                continue
        anchors.append(a)
    return anchors^


@always_inline
def _local_cand(
    aj: _Anchor,
    ai: _Anchor,
    dp_j: Int,
    diag_i: Int,
    costs: Costs,
    is_infix: Bool,
    max_cost: Int,
) -> Int:
    """Scores predecessor `aj` -> `ai` in the local window, or `0` if invalid/disallowed."""
    if aj.r >= ai.r or aj.q >= ai.q:
        return 0
    var dr = ai.r - aj.r
    var dq = ai.q - aj.q
    if is_infix and max_cost >= 0 and _min_gap_cost(costs, dr, dq) > max_cost:
        return 0
    var step = min(ai.span, min(dr, dq))
    var ddiff = abs(diag_i - (aj.r - aj.q))
    var pen = 0
    if ddiff > 0:
        var base_pen = min(_SV_JUMP_PENALTY, 2 + (ddiff // 16) + 1)
        pen = base_pen + (ddiff // 256 if is_infix else ddiff // 1024)
    return dp_j + step - pen


@always_inline
def _fenwick_query(
    ap: ImmPointer[_Anchor, _],
    up: ImmPointer[Int, _],
    bsp: ImmPointer[Int, _],
    bip: ImmPointer[Int, _],
    m_q: Int,
    ai: _Anchor,
    costs: Costs,
    is_infix: Bool,
    max_cost: Int,
    mut best: Int,
    mut best_p: Int,
):
    """Queries Fenwick tree for best strictly non-overlapping SV-jump predecessor."""
    var qr = _q_rank_ptr(up, m_q, ai.q)
    var f_sc = 0
    var f_idx = -1
    var k = qr
    while k > 0:
        var bk = bsp[unsafe_offset=k]
        if bk > f_sc:
            f_sc = bk
            f_idx = bip[unsafe_offset=k]
        k -= k & -k
    if f_idx >= 0:
        var af = ap[unsafe_offset=f_idx]
        var f_dr = ai.r - (af.r + af.span)
        var f_dq = ai.q - (af.q + af.span)
        if not (is_infix and max_cost >= 0 and _min_gap_cost(costs, f_dr, f_dq) > max_cost):
            var f_ddiff = abs(f_dr - f_dq)
            var f_pen = _SV_JUMP_PENALTY + (f_ddiff // 256 if is_infix else f_ddiff // 1024)
            var cand = f_sc + ai.span - f_pen
            if cand > best:
                best = cand
                best_p = f_idx


def _fenwick_dp[
    packed: Bool
](anchors: List[_Anchor], costs: Costs, is_infix: Bool, max_cost: Int, m_q: Int, mut scratch: SeededSpace,) -> Int:
    """Runs the Fenwick + 64-anchor local-window DP using populated `scratch` rank/order buffers."""
    var n = len(anchors)
    scratch.bit_score.resize(unsafe_uninit_length=m_q + 1)
    scratch.bit_idx.resize(unsafe_uninit_length=m_q + 1)
    scratch.dp.resize(unsafe_uninit_length=n)
    scratch.pred.resize(unsafe_uninit_length=n)

    var bsp = scratch.bit_score.unsafe_ptr()
    var bip = scratch.bit_idx.unsafe_ptr()
    var dpp = scratch.dp.unsafe_ptr()
    var predp = scratch.pred.unsafe_ptr()
    _fill_bytes_int(bsp, m_q + 1, 0)
    _fill_bytes_int(bip, m_q + 1, 0xFF)
    _fill_bytes_int(dpp, n, 0)
    _fill_bytes_int(predp, n, 0xFF)

    var ap = anchors.unsafe_ptr()
    var up = scratch.uniq_q.unsafe_ptr()
    var qrkp = scratch.q_end_rank.unsafe_ptr()
    var rkp = scratch.r_keys.unsafe_ptr()
    var rpp = scratch.r_pairs.unsafe_ptr()

    var pending = 0
    var prefix_max_dp = 0
    var best_score = 0
    var best_last = -1

    for i in range(n):
        var ai = ap[unsafe_offset=i]
        while pending < n:
            var pend_r: Int
            var j: Int
            comptime if packed:
                var rkey = rkp[unsafe_offset=pending]
                pend_r = rkey >> 32
                j = rkey & 0xFFFFFFFF
            else:
                var rp = rpp[unsafe_offset=pending]
                pend_r = rp[0]
                j = rp[1]
            if pend_r > ai.r:
                break
            if j < i:
                var sc_j = dpp[unsafe_offset=j]
                if sc_j > 0:
                    var rk = qrkp[unsafe_offset=j]
                    while rk <= m_q:
                        if sc_j > bsp[unsafe_offset=rk]:
                            bsp[unsafe_offset=rk] = sc_j
                            bip[unsafe_offset=rk] = j
                        rk += rk & -rk
            pending += 1

        var ceiling = prefix_max_dp + ai.span
        var diag_i = ai.r - ai.q
        var best = ai.span
        var best_p = -1
        var cand1 = 0
        if i > 0:
            cand1 = _local_cand(
                ap[unsafe_offset=i - 1], ai, dpp[unsafe_offset=i - 1], diag_i, costs, is_infix, max_cost
            )
        if cand1 == ceiling:
            # Exact ceiling hit: Fenwick <= ceiling - _SV_JUMP_PENALTY < cand1 and j < i - 1 cannot strictly beat it.
            best = cand1
            best_p = i - 1
        else:
            # Preserve exact Fenwick-before-local tie-breaking: skip only when Fenwick cannot match cand1 (or > span).
            var f_ub = ceiling - _SV_JUMP_PENALTY
            var need_fenwick = (f_ub >= cand1) if cand1 > ai.span else (f_ub > ai.span)
            if need_fenwick:
                _fenwick_query(ap, up, bsp, bip, m_q, ai, costs, is_infix, max_cost, best, best_p)
            if cand1 > best:
                best = cand1
                best_p = i - 1
            var lo = max(0, i - _CHAIN_WINDOW)
            for j in range(i - 2, lo - 1, -1):
                var cand = _local_cand(ap[unsafe_offset=j], ai, dpp[unsafe_offset=j], diag_i, costs, is_infix, max_cost)
                if cand > best:
                    best = cand
                    best_p = j
                    if best == ceiling:
                        break

        dpp[unsafe_offset=i] = best
        predp[unsafe_offset=i] = best_p
        if best > prefix_max_dp:
            prefix_max_dp = best
        if best > best_score:
            best_score = best
            best_last = i

    return best_last


def _fenwick_chain(
    anchors: List[_Anchor],
    costs: Costs,
    is_infix: Bool,
    max_cost: Int,
    mut scratch: SeededSpace,
) -> Int:
    """O(N log N) Fenwick-tree + bounded-window diagonal DP over sorted verified anchors.

    Reuses `scratch` buffers, stores predecessor indices in `scratch.pred`, and returns `best_last` (-1 if empty).
    """
    var n = len(anchors)
    if n == 0:
        return -1

    var ap = anchors.unsafe_ptr()
    var can_pack = size_of[Int]() == 8 and n < (1 << 31)
    if can_pack:
        scratch.q_keys.resize(unsafe_uninit_length=n)
        scratch.r_keys.resize(unsafe_uninit_length=n)
        var qkp = scratch.q_keys.unsafe_ptr()
        var rkp = scratch.r_keys.unsafe_ptr()
        var or_ends = 0
        for i in range(n):
            var a = ap[unsafe_offset=i]
            var re = a.r + a.span
            var qe = a.q + a.span
            or_ends |= re | qe
            qkp[unsafe_offset=i] = (qe << 32) | i
            rkp[unsafe_offset=i] = (re << 32) | i
        if or_ends < 0 or or_ends >= (1 << 31):
            can_pack = False

    scratch.uniq_q.resize(unsafe_uninit_length=n)
    scratch.q_end_rank.resize(unsafe_uninit_length=n)
    var up = scratch.uniq_q.unsafe_ptr()
    var qrkp = scratch.q_end_rank.unsafe_ptr()
    var m_q = 0

    if can_pack:
        sort(Span(scratch.q_keys))
        sort(Span(scratch.r_keys))
        var qkp = scratch.q_keys.unsafe_ptr()
        var prev_q = -1
        for t in range(n):
            var key = qkp[unsafe_offset=t]
            var qe = key >> 32
            var orig_i = key & 0xFFFFFFFF
            if m_q == 0 or qe != prev_q:
                up[unsafe_offset=m_q] = qe
                prev_q = qe
                m_q += 1
            qrkp[unsafe_offset=orig_i] = m_q
        return _fenwick_dp[True](anchors, costs, is_infix, max_cost, m_q, scratch)

    # Fallback for >2 Gbp coordinates or >=2^31 anchors.
    scratch.q_pairs.clear()
    scratch.r_pairs.clear()
    scratch.q_pairs.reserve(n)
    scratch.r_pairs.reserve(n)
    for i in range(n):
        var a = ap[unsafe_offset=i]
        scratch.q_pairs.append((a.q + a.span, i))
        scratch.r_pairs.append((a.r + a.span, i))

    def by_first(a: Tuple[Int, Int], b: Tuple[Int, Int]) -> Bool:
        return a[0] < b[0] or (a[0] == b[0] and a[1] < b[1])

    sort(Span(scratch.q_pairs), by_first)
    sort(Span(scratch.r_pairs), by_first)
    var qpp = scratch.q_pairs.unsafe_ptr()
    var prev_q = -1
    for t in range(n):
        var pair = qpp[unsafe_offset=t]
        var qe = pair[0]
        var orig_i = pair[1]
        if m_q == 0 or qe != prev_q:
            up[unsafe_offset=m_q] = qe
            prev_q = qe
            m_q += 1
        qrkp[unsafe_offset=orig_i] = m_q
    return _fenwick_dp[False](anchors, costs, is_infix, max_cost, m_q, scratch)


def _merge_chain(anchors: List[_Anchor], mut scratch: SeededSpace, best_last: Int) -> List[_Anchor]:
    """Traces back from `best_last` via `scratch.pred`/`scratch.rev_idx`, trims overlaps, and merges abutting runs."""
    if best_last < 0:
        return List[_Anchor]()

    scratch.rev_idx.clear()
    var ap = anchors.unsafe_ptr()
    var pp = scratch.pred.unsafe_ptr()
    var cur = best_last
    while cur >= 0:
        scratch.rev_idx.append(cur)
        cur = pp[unsafe_offset=cur]

    var m = len(scratch.rev_idx)
    var rp = scratch.rev_idx.unsafe_ptr()
    var out = List[_Anchor](capacity=m)
    for k in range(m - 1, -1, -1):
        var a = ap[unsafe_offset=rp[unsafe_offset=k]]
        if len(out) > 0:
            var last = out[len(out) - 1]
            var r_end = last.r + last.span
            var q_end = last.q + last.span
            var ov = max(r_end - a.r, q_end - a.q)
            if ov > 0:
                a.r += ov
                a.q += ov
                a.span -= ov
            if a.span <= 0:
                continue
            if r_end == a.r and q_end == a.q:
                out[len(out) - 1] = _Anchor(last.r, last.q, last.span + a.span)
                continue
        out.append(a)
    return out^


def _append_runs(mut writer: CigarWriter, runs: List[UInt64]):
    for r in runs:
        writer.add(run_letter(r), run_length(r))


def _runs_to_string(runs: List[UInt64]) -> String:
    var w = CigarWriter(21 * len(runs) + 1)
    for r in runs:
        w.add(run_letter(r), run_length(r))
    return w^.finish()


def _sub_align(
    mut space: SearchSpace,
    reference: ImmSpan[UInt8, _],
    query: ImmSpan[UInt8, _],
    costs: Costs,
    mode: Mode,
    cap: Int,
    ties: Ties,
    eqx: Bool,
    max_cells: Int,
) raises AlignmentError -> Optional[Alignment]:
    var found = aligned_within(reference, query, costs, mode, Band(), cap, ties, eqx, max_cells, space, True)
    return optional(found^)


def _align_infix_overhang(
    mut space: SearchSpace,
    mut writer: CigarWriter,
    reference: ImmSpan[UInt8, _],
    query: ImmSpan[UInt8, _],
    ref_anchor: Int,
    qry_anchor: Int,
    is_leading: Bool,
    costs: Costs,
    max_gap_wfa: Int,
    max_cost: Int,
    mut total_cost: Int,
    ties: Ties,
    eqx: Bool,
    max_cells: Int,
    mut ref_edge: Int,
) raises AlignmentError -> Bool:
    """Aligns a leading (`Mode.SUFFIX`) or trailing (`Mode.PREFIX`) unseeded overhang in `Mode.INFIX`."""
    var rlen = len(reference)
    var qlen = len(query)
    var gap_q = qry_anchor if is_leading else (qlen - qry_anchor)
    var gap_r = ref_anchor if is_leading else (rlen - ref_anchor)
    if gap_q == 0:
        ref_edge = ref_anchor
        return True
    if gap_q <= max_gap_wfa and gap_r > 0:
        var pad = min(max_gap_wfa, max(256, gap_q // 2))
        var win_lo = max(0, ref_anchor - gap_q - pad) if is_leading else ref_anchor
        var win_hi = ref_anchor if is_leading else min(rlen, ref_anchor + gap_q + pad)
        var qry_lo = 0 if is_leading else qry_anchor
        var qry_hi = qry_anchor if is_leading else qlen
        var sub_mode = Mode.SUFFIX if is_leading else Mode.PREFIX
        var rem = (max_cost - total_cost) if max_cost >= 0 else Int.max
        var opt = _sub_align(
            space, reference[win_lo:win_hi], query[qry_lo:qry_hi], costs, sub_mode, rem, ties, eqx, max_cells
        )
        if not opt:
            return False
        var sub = opt.take()
        ref_edge = (win_lo + sub.reference_start) if is_leading else (ref_anchor + sub.reference_end)
        total_cost += sub.cost
        _append_runs(writer, sub.runs)
        return True
    var ins = _ins_cost(costs, gap_q)
    if max_cost >= 0 and total_cost + ins > max_cost:
        return False
    ref_edge = ref_anchor
    writer.add(UInt8(ord("I")), gap_q)
    total_cost += ins
    return True


def _emit_global_gap(
    mut space: SearchSpace,
    mut writer: CigarWriter,
    reference: ImmSpan[UInt8, _],
    query: ImmSpan[UInt8, _],
    r0: Int,
    r1: Int,
    q0: Int,
    q1: Int,
    costs: Costs,
    max_gap_wfa: Int,
    max_cost: Int,
    mut total_cost: Int,
    ties: Ties,
    eqx: Bool,
    match_op: UInt8,
    max_cells: Int,
) raises AlignmentError -> Bool:
    """Globally aligns reference[r0:r1] vs query[q0:q1] with exact common prefix/suffix extension before WFA or D+I."""
    var dr = r1 - r0
    var dq = q1 - q0
    if dr == 0 and dq == 0:
        return True
    var lim = min(dr, dq)
    var pref = _common_prefix_len(reference, query, r0, q0, lim)
    if pref > 0:
        writer.add(match_op, pref)
    var r_a = r0 + pref
    var q_a = q0 + pref
    var rem_r = r1 - r_a
    var rem_q = q1 - q_a
    var rem_lim = min(rem_r, rem_q)
    var suff = _common_suffix_len(reference, query, r1, q1, rem_lim)
    var r_b = r1 - suff
    var q_b = q1 - suff
    var mdr = r_b - r_a
    var mdq = q_b - q_a
    if max_cost >= 0 and total_cost + _min_gap_cost(costs, mdr, mdq) > max_cost:
        return False
    if mdr == 0 and mdq == 0:
        pass
    elif mdr == 0:
        writer.add(UInt8(ord("I")), mdq)
        total_cost += _ins_cost(costs, mdq)
    elif mdq == 0:
        writer.add(UInt8(ord("D")), mdr)
        total_cost += _del_cost(costs, mdr)
    elif mdr == 1 and mdq == 1 and costs.mismatch < _del_cost(costs, 1) + _ins_cost(costs, 1):
        writer.add(UInt8(ord("X")) if eqx else UInt8(ord("M")), 1)
        total_cost += costs.mismatch
    elif max(mdr, mdq) <= max_gap_wfa:
        var rem = (max_cost - total_cost) if max_cost >= 0 else Int.max
        var opt = _sub_align(space, reference[r_a:r_b], query[q_a:q_b], costs, Mode.GLOBAL, rem, ties, eqx, max_cells)
        if not opt:
            return False
        var sub = opt.take()
        total_cost += sub.cost
        _append_runs(writer, sub.runs)
    else:
        writer.add(UInt8(ord("D")), mdr)
        writer.add(UInt8(ord("I")), mdq)
        total_cost += _del_cost(costs, mdr) + _ins_cost(costs, mdq)
    if suff > 0:
        writer.add(match_op, suff)
    return max_cost < 0 or total_cost <= max_cost


def _extend_infix_ends(reference: ImmSpan[UInt8, _], query: ImmSpan[UInt8, _], mut chain: List[_Anchor]):
    """Greedily extends the first and last chained anchors outward in `Mode.INFIX`."""
    var rlen = len(reference)
    var qlen = len(query)
    var a0 = chain[0]
    var ext_l = _common_suffix_len(reference, query, a0.r, a0.q, min(a0.r, a0.q))
    if ext_l > 0:
        chain[0] = _Anchor(a0.r - ext_l, a0.q - ext_l, a0.span + ext_l)
    var last_i = len(chain) - 1
    var alast = chain[last_i]
    var r_end0 = alast.r + alast.span
    var q_end0 = alast.q + alast.span
    var ext_r = _common_prefix_len(reference, query, r_end0, q_end0, min(rlen - r_end0, qlen - q_end0))
    if ext_r > 0:
        chain[last_i] = _Anchor(alast.r, alast.q, alast.span + ext_r)


def _emit_overhang(
    mut space: SearchSpace,
    mut writer: CigarWriter,
    reference: ImmSpan[UInt8, _],
    query: ImmSpan[UInt8, _],
    r_anchor: Int,
    q_anchor: Int,
    is_leading: Bool,
    is_infix: Bool,
    costs: Costs,
    max_gap_wfa: Int,
    max_cost: Int,
    mut total_cost: Int,
    ties: Ties,
    eqx: Bool,
    match_op: UInt8,
    max_cells: Int,
    mut ref_edge: Int,
) raises AlignmentError -> Bool:
    """Emits a leading or trailing overhang in `Mode.INFIX` or `Mode.GLOBAL`."""
    if is_infix:
        return _align_infix_overhang(
            space,
            writer,
            reference,
            query,
            r_anchor,
            q_anchor,
            is_leading,
            costs,
            max_gap_wfa,
            max_cost,
            total_cost,
            ties,
            eqx,
            max_cells,
            ref_edge,
        )
    var r0 = 0 if is_leading else r_anchor
    var r1 = r_anchor if is_leading else len(reference)
    var q0 = 0 if is_leading else q_anchor
    var q1 = q_anchor if is_leading else len(query)
    ref_edge = 0 if is_leading else len(reference)
    return _emit_global_gap(
        space,
        writer,
        reference,
        query,
        r0,
        r1,
        q0,
        q1,
        costs,
        max_gap_wfa,
        max_cost,
        total_cost,
        ties,
        eqx,
        match_op,
        max_cells,
    )


def _emit_seeded_body(
    mut space: SearchSpace,
    reference: ImmSpan[UInt8, _],
    query: ImmSpan[UInt8, _],
    chain: List[_Anchor],
    costs: Costs,
    is_infix: Bool,
    max_gap_wfa: Int,
    max_cost: Int,
    ties: Ties,
    eqx: Bool,
    max_cells: Int,
    runs: Bool,
) raises AlignmentError -> Optional[Alignment]:
    """Emits overhangs, chained anchors, and inter-anchor gaps into the final `Alignment`."""
    var match_op = UInt8(ord("=")) if eqx else UInt8(ord("M"))
    var nc = len(chain)
    var writer = CigarWriter(0, binary=True, runs_capacity=4 * nc + 32)
    var total_cost = 0
    var ref_start = 0
    var ref_end = len(reference)

    # 1. Leading overhang before chain[0].
    if not _emit_overhang(
        space,
        writer,
        reference,
        query,
        chain[0].r,
        chain[0].q,
        True,
        is_infix,
        costs,
        max_gap_wfa,
        max_cost,
        total_cost,
        ties,
        eqx,
        match_op,
        max_cells,
        ref_start,
    ):
        return None
    if max_cost >= 0 and total_cost > max_cost:
        return None

    # 2. Anchors and inter-anchor gaps.
    for i in range(nc):
        var a = chain[i]
        writer.add(match_op, a.span)
        if i + 1 == nc:
            break
        var next_a = chain[i + 1]
        if not _emit_global_gap(
            space,
            writer,
            reference,
            query,
            a.r + a.span,
            next_a.r,
            a.q + a.span,
            next_a.q,
            costs,
            max_gap_wfa,
            max_cost,
            total_cost,
            ties,
            eqx,
            match_op,
            max_cells,
        ):
            return None
        if max_cost >= 0 and total_cost > max_cost:
            return None

    # 3. Trailing overhang after chain[nc - 1].
    var tail = chain[nc - 1]
    if not _emit_overhang(
        space,
        writer,
        reference,
        query,
        tail.r + tail.span,
        tail.q + tail.span,
        False,
        is_infix,
        costs,
        max_gap_wfa,
        max_cost,
        total_cost,
        ties,
        eqx,
        match_op,
        max_cells,
        ref_end,
    ):
        return None
    if max_cost >= 0 and total_cost > max_cost:
        return None

    var out_runs = writer^.finish_runs()
    if runs:
        return Alignment(total_cost, -total_cost, String(), ref_start, ref_end, 0, len(query), out_runs^)
    var cigar_str = _runs_to_string(out_runs)
    return Alignment(total_cost, -total_cost, cigar_str^, ref_start, ref_end, 0, len(query))


def seeded_align_impl(
    mut space: SearchSpace,
    reference: ImmSpan[UInt8, _],
    query: ImmSpan[UInt8, _],
    seeds: ImmSpan[Seed, _],
    costs: Costs,
    mode: Mode,
    max_gap_wfa: Int,
    max_cost: Int,
    band: Band,
    ties: Ties,
    eqx: Bool,
    max_memory: Int,
    runs: Bool,
) raises AlignmentError -> Optional[Alignment]:
    """Core implementation of `Aligner.align_seeded`."""
    if mode != Mode.GLOBAL and mode != Mode.INFIX:
        raise AlignmentError(ErrorKind.INVALID_ARGUMENT, "align_seeded supports Mode.GLOBAL and Mode.INFIX")
    if max_gap_wfa < 0:
        raise AlignmentError(ErrorKind.INVALID_ARGUMENT, "max_gap_wfa must be non-negative")
    _ = penalties_of(costs)
    _refuse_sentinels(reference, query)
    var rlen = len(reference)
    var qlen = len(query)
    var max_cells = max_memory // KEPT_BYTES
    var cap = max_cost if max_cost >= 0 else Int.max
    if rlen == 0 or qlen == 0 or not band.covers(rlen, qlen) or max(rlen, qlen) <= 1024:
        var found = aligned_within(reference, query, costs, mode, band, cap, ties, eqx, max_cells, space, runs)
        return optional(found^)

    var is_infix = mode == Mode.INFIX
    var anchors = _collect_verified_anchors(reference, query, seeds)
    var best_last = _fenwick_chain(anchors, costs, is_infix, max_cost, space.seeded)
    var chain = _merge_chain(anchors, space.seeded, best_last)
    if len(chain) == 0:
        var found = aligned_within(reference, query, costs, mode, band, cap, ties, eqx, max_cells, space, runs)
        return optional(found^)

    if is_infix:
        _extend_infix_ends(reference, query, chain)

    return _emit_seeded_body(
        space, reference, query, chain, costs, is_infix, max_gap_wfa, max_cost, ties, eqx, max_cells, runs
    )
