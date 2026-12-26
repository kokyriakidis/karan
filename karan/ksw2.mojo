"""
KSW2's dual-affine alignment, `ksw_extd2_sse` as minimap2 2.31 ships it (MIT, Heng Li), ported line for line:
the same scores, the same cells, the same choices among equal alignments, so the same CIGARs.

minimap2 fills the gaps between a chain's anchors and extends its ends with this one function, and what reads
minimap2's alignments, as dorado's HERRO does, learned its choices: of equally good alignments, the walk back
from the end takes the diagonal at every tie (a match or a mismatch), then a deletion, an insertion, the second
gap piece's deletion, its insertion, so gaps come as early and mismatches as late as the score allows (or, with
`RIGHT`, gaps as late, as minimap2 asks of its reversed left extension). A gap of `k` letters costs the less of
`q + k e` and `q2 + k e2`; a match earns `mat[0]`, a mismatch `mat[1]` (negative), the last symbol `m - 1` is a
wildcard; with `KSW_EZ_GENERIC_SC` every pair scores what `mat` holds for it.

The recurrence is Suzuki and Kasahara's, by anti-diagonal: each cell keeps its score less its neighbours' in
eight bits, `u` and `v` for the aligning layer, `x`, `y` and `x2`, `y2` for each gap piece's runs, and a code
byte for the walk back: which source gave the cell (`0` the diagonal, `1` and `3` a deletion of each piece, `2`
and `4` an insertion) and, in bits 3 to 6, whether the next cell's gap of each layer continues this one. As in
the C, a vector of `L` cells runs at a time in place, its first cell's left neighbour carried in from the
vector before, and the cells a vector holds past the band's edge are computed too, from whatever the arrays
hold; KSW2's own results at a band's edge depend on them, so this port keeps them, with `L = 16` matching it
byte for byte. With a band no narrower than the matrix every vector width gives the same.

Its band is KSW2's, `w` diagonals either side of the main one, and nothing else: in this representation a band
whose edge moves otherwise than KSW2's reads cells it never computed, and the scores inside it go wrong.
"""

from std.memory import unsafe_memcpy, unsafe_memset
from std.sys import simd_width_of

comptime KSW_NEG_INF = -0x40000000
comptime KSW_EZ_SCORE_ONLY = 0x01
comptime KSW_EZ_RIGHT = 0x02
comptime KSW_EZ_GENERIC_SC = 0x04
"""Every pair's score read from `mat` (`mat[target m + query]`) rather than a match and a mismatch score alone."""
comptime KSW_EZ_APPROX_MAX = 0x08
comptime KSW_EZ_APPROX_DROP = 0x10
comptime KSW_EZ_EXTZ_ONLY = 0x40
comptime KSW_EZ_REV_CIGAR = 0x80
comptime KSW_CIGAR_MATCH = 0
comptime KSW_CIGAR_INS = 1
comptime KSW_CIGAR_DEL = 2


struct KswResult(Movable):
    """`ksw_extz_t`: the best score `max` and its cell (`max_q`, `max_t`), the best reaching the query's end
    (`mqe` at `mqe_t`) and the target's (`mte` at `mte_q`), the score reaching both ends, whether the Z-drop
    gave up, whether an extension reaches the query's end, and the CIGAR as KSW2's (`length << 4 | op`)."""

    var max: Int
    var zdropped: Bool
    var max_q: Int
    var max_t: Int
    var mqe: Int
    var mqe_t: Int
    var mte: Int
    var mte_q: Int
    var score: Int
    var reach_end: Bool
    var cigar: List[UInt32]

    def __init__(out self):
        self.max = 0
        self.zdropped = False
        self.max_q = -1
        self.max_t = -1
        self.mqe = KSW_NEG_INF
        self.mqe_t = -1
        self.mte = KSW_NEG_INF
        self.mte_q = -1
        self.score = KSW_NEG_INF
        self.reach_end = False
        self.cigar = List[UInt32]()

    def reset(mut self):
        """`ksw_reset_extz`."""
        self.max_q = -1
        self.max_t = -1
        self.mqe_t = -1
        self.mte_q = -1
        self.max = 0
        self.score = KSW_NEG_INF
        self.mqe = KSW_NEG_INF
        self.mte = KSW_NEG_INF
        self.zdropped = False
        self.reach_end = False
        self.cigar.clear()


struct KswBuffers(Movable):
    """One thread's memory, kept from call to call: the difference arrays, the scores, the target and the
    reversed query laid one after the other as the C lays them, the exact maxima and the walk's codes."""

    var u: List[Int8]
    var v: List[Int8]
    var x: List[Int8]
    var y: List[Int8]
    var x2: List[Int8]
    var y2: List[Int8]
    var s: List[Int8]
    var sfqr: List[UInt8]
    var h: List[Int32]
    var p: List[UInt8]
    var off: List[Int]
    var off_end: List[Int]

    def __init__(out self):
        self.u = List[Int8]()
        self.v = List[Int8]()
        self.x = List[Int8]()
        self.y = List[Int8]()
        self.x2 = List[Int8]()
        self.y2 = List[Int8]()
        self.s = List[Int8]()
        self.sfqr = List[UInt8]()
        self.h = List[Int32]()
        self.p = List[UInt8]()
        self.off = List[Int]()
        self.off_end = List[Int]()


@always_inline
def _push_cigar(mut cigar: List[UInt32], op: Int, length: Int):
    """`ksw_push_cigar`."""
    if len(cigar) == 0 or Int(cigar[len(cigar) - 1] & 0xF) != op:
        cigar.append(UInt32(length << 4 | op))
    else:
        cigar[len(cigar) - 1] += UInt32(length << 4)


def _apply_zdrop(mut ez: KswResult, h: Int, r: Int, t: Int, zdrop: Int, e: Int) -> Bool:
    """`ksw_apply_zdrop` by anti-diagonal."""
    if h > ez.max:
        ez.max = h
        ez.max_t = t
        ez.max_q = r - t
    elif t >= ez.max_t and r - t >= ez.max_q:
        var tl = t - ez.max_t
        var ql = (r - t) - ez.max_q
        var l = tl - ql if tl > ql else ql - tl
        if zdrop >= 0 and ez.max - h > zdrop + l * e:
            ez.zdropped = True
            return True
    return False


def _backtrack(mut ez: KswResult, buf: KswBuffers, n_col: Int, i0: Int, j0: Int, is_rev: Bool):
    """`ksw_backtrack` by anti-diagonal (`is_rot`), no introns."""
    var i = i0
    var j = j0
    var state = 0
    ez.cigar.clear()
    var p_ptr = buf.p.unsafe_ptr().as_imm()
    var off_ptr = buf.off.unsafe_ptr().as_imm()
    var off_end_ptr = buf.off_end.unsafe_ptr().as_imm()
    var r = i + j
    var p_row = r * n_col
    var cur_op = -1
    var cur_len = 0
    while i >= 0 and j >= 0:
        var off_r = off_ptr[unsafe_offset=r]
        if i > off_end_ptr[unsafe_offset=r]:
            state = 1
        elif i < off_r:
            state = 2
        else:
            var tmp = Int(p_ptr[unsafe_offset=p_row + i - off_r])
            if state == 0:
                state = tmp & 7
            elif ((tmp >> (state + 2)) & 1) == 0:
                state = tmp & 7
        if state == 0:
            i -= 1
            j -= 1
            r -= 2
            p_row -= n_col * 2
            if cur_op == KSW_CIGAR_MATCH:
                cur_len += 1
            else:
                if cur_op >= 0:
                    ez.cigar.append(UInt32(cur_len << 4 | cur_op))
                cur_op = KSW_CIGAR_MATCH
                cur_len = 1
        elif state == 1 or state == 3:
            i -= 1
            r -= 1
            p_row -= n_col
            if cur_op == KSW_CIGAR_DEL:
                cur_len += 1
            else:
                if cur_op >= 0:
                    ez.cigar.append(UInt32(cur_len << 4 | cur_op))
                cur_op = KSW_CIGAR_DEL
                cur_len = 1
        else:
            j -= 1
            r -= 1
            p_row -= n_col
            if cur_op == KSW_CIGAR_INS:
                cur_len += 1
            else:
                if cur_op >= 0:
                    ez.cigar.append(UInt32(cur_len << 4 | cur_op))
                cur_op = KSW_CIGAR_INS
                cur_len = 1
    if cur_op >= 0:
        ez.cigar.append(UInt32(cur_len << 4 | cur_op))
    if i >= 0:
        _push_cigar(ez.cigar, KSW_CIGAR_DEL, i + 1)
    if j >= 0:
        _push_cigar(ez.cigar, KSW_CIGAR_INS, j + 1)
    if not is_rev:
        ez.cigar.reverse()


@always_inline
def _lanes_below[W: Int](count: Int) -> SIMD[DType.bool, W]:
    """The first `count` lanes of `W`."""
    var lanes = SIMD[DType.int32, W]()
    comptime for k in range(W):
        lanes[k] = Int32(k)
    return lanes.lt(SIMD[DType.int32, W](Int32(count)))


@always_inline
def _keep[L: Int, W: Int](computed: SIMD[DType.int8, W], old: SIMD[DType.int8, W], cells: Int) -> SIMD[DType.int8, W]:
    """A piece's new values in its first `cells` lanes, and past them what the arrays held: the cells an `L`-wide
    vector would not have reached keep their stale values, as in the C."""
    comptime if W == L:
        return computed
    else:
        if cells >= W:
            return computed
        return _lanes_below[W](cells).select(computed, old)


@always_inline
def _resize[T: Copyable & Deinitable](mut buf: List[T], n: Int, value: T):
    if len(buf) < n:
        buf.resize(n, value)


@always_inline
def _ksw_init_buffers[
    L: Int, W: Int
](
    query: Span[UInt8, _],
    target: Span[UInt8, _],
    q: Int,
    e: Int,
    q2: Int,
    e2: Int,
    approx_max: Bool,
    with_cigar: Bool,
    n_col_: Int,
    tlen_: Int,
    qlen_: Int,
    mut buf: KswBuffers,
):
    """Allocates and initializes KSW2 scratch buffers for one call."""
    var qlen = len(query)
    var tlen = len(target)
    # The arrays, a `W` vector past the last cell so a vector's tail may be loaded, and one before the first so the
    # cell before a range always exists (see `_ksw_core_loop`).
    var n = W + tlen_ * L + W
    _resize(buf.u, n, Int8(0))
    _resize(buf.v, n, Int8(0))
    _resize(buf.x, n, Int8(0))
    _resize(buf.y, n, Int8(0))
    _resize(buf.x2, n, Int8(0))
    _resize(buf.y2, n, Int8(0))
    _resize(buf.s, n, Int8(0))
    # Each array starts as one byte throughout.
    unsafe_memset(buf.u.unsafe_ptr(), UInt8(Int8(-q - e)), n)
    unsafe_memset(buf.v.unsafe_ptr(), UInt8(Int8(-q - e)), n)
    unsafe_memset(buf.x.unsafe_ptr(), UInt8(Int8(-q - e)), n)
    unsafe_memset(buf.y.unsafe_ptr(), UInt8(Int8(-q - e)), n)
    unsafe_memset(buf.x2.unsafe_ptr(), UInt8(Int8(-q2 - e2)), n)
    unsafe_memset(buf.y2.unsafe_ptr(), UInt8(Int8(-q2 - e2)), n)
    unsafe_memset(buf.s.unsafe_ptr(), 0, n)
    # The target, then the reversed query, zero past each, as the C's one zeroed block lays them.
    var sf_n = tlen_ * L
    var qr_n = (qlen_ + 1) * L
    _resize(buf.sfqr, sf_n + qr_n + W, UInt8(0))
    var sf = buf.sfqr.unsafe_ptr()
    if tlen > 0:
        unsafe_memcpy(dest=sf, src=target.unsafe_ptr(), count=tlen)
    if sf_n > tlen:
        unsafe_memset(sf.unsafe_offset(tlen), UInt8(0), sf_n - tlen)
    var qr = sf.unsafe_offset(sf_n)
    # The query back to front, 64 letters at a time.
    var qp = query.unsafe_ptr()
    var k = 0
    while k + 64 <= qlen:
        qr.unsafe_offset(qlen - k - 64).unsafe_store(qp.unsafe_offset(k).unsafe_load[width=64]().reversed())
        k += 64
    while k < qlen:
        qr[unsafe_offset=qlen - 1 - k] = qp[unsafe_offset=k]
        k += 1
    unsafe_memset(qr.unsafe_offset(qlen), UInt8(0), qr_n + W - qlen)
    if not approx_max:
        _resize(buf.h, tlen_ * L + 16, Int32(0))
        var h = buf.h.unsafe_ptr()
        var neg16 = SIMD[DType.int32, 16](Int32(KSW_NEG_INF))
        var hk = 0
        while hk + 16 <= tlen_ * L:
            h.unsafe_offset(hk).unsafe_store(neg16)
            hk += 16
        while hk < tlen_ * L:
            h[unsafe_offset=hk] = Int32(KSW_NEG_INF)
            hk += 1
    if with_cigar:
        _resize(buf.p, (qlen + tlen - 1) * n_col_ * L + W, UInt8(0))
        _resize(buf.off, qlen + tlen - 1, 0)
        _resize(buf.off_end, qlen + tlen - 1, 0)


struct _KswParams[W: Int](ImplicitlyCopyable, TrivialRegisterPassable):
    """Scalar and SIMD scoring constants shared across one `ksw_extd2` call."""

    var q: Int
    var e: Int
    var q2: Int
    var e2: Int
    var qe: Int
    var wl: Int
    var wr: Int
    var n_col_: Int
    var tlen_: Int
    var long_thres: Int
    var long_diff: Int
    var zdrop: Int
    var flag: Int
    var generic: Bool
    var approx_max: Bool
    var m1_: SIMD[DType.uint8, Self.W]
    var sc_mch_: SIMD[DType.int8, Self.W]
    var sc_mis_: SIMD[DType.int8, Self.W]
    var sc_n_: SIMD[DType.int8, Self.W]
    var q_: SIMD[DType.int8, Self.W]
    var q2_: SIMD[DType.int8, Self.W]
    var qe_: SIMD[DType.int8, Self.W]
    var qe2_: SIMD[DType.int8, Self.W]
    var zero_: SIMD[DType.int8, Self.W]

    def __init__(
        out self,
        q: Int,
        e: Int,
        q2: Int,
        e2: Int,
        qe: Int,
        w: Int,
        n_col_: Int,
        tlen_: Int,
        long_thres: Int,
        long_diff: Int,
        zdrop: Int,
        flag: Int,
        m: Int,
        mat: Span[Int8, _],
    ):
        comptime V = SIMD[DType.int8, Self.W]
        self.q = q
        self.e = e
        self.q2 = q2
        self.e2 = e2
        self.qe = qe
        self.wl = w
        self.wr = w
        self.n_col_ = n_col_
        self.tlen_ = tlen_
        self.long_thres = long_thres
        self.long_diff = long_diff
        self.zdrop = zdrop
        self.flag = flag
        self.generic = (flag & KSW_EZ_GENERIC_SC) != 0
        self.approx_max = (flag & KSW_EZ_APPROX_MAX) != 0
        self.m1_ = SIMD[DType.uint8, Self.W](UInt8(m - 1))
        self.sc_mch_ = V(Int8(mat[0]))
        self.sc_mis_ = V(Int8(mat[1]))
        self.sc_n_ = V(Int8(-e2) if mat[m * m - 1] == 0 else mat[m * m - 1])
        self.q_ = V(Int8(q))
        self.q2_ = V(Int8(q2))
        self.qe_ = V(Int8(q + e))
        self.qe2_ = V(Int8(q2 + e2))
        self.zero_ = V(0)


@always_inline
def _ksw_fill_scores[
    L: Int, W: Int
](
    params: _KswParams[W],
    m: Int,
    mat: Span[Int8, _],
    sf: ImmPointer[UInt8, _],
    qrr: ImmPointer[UInt8, _],
    s: MutPointer[Int8, _],
    st0: Int,
    en0: Int,
):
    """The scores for one anti-diagonal, from the first cell on in whole vectors, as the C stores them."""
    var s_end = st0 + ((en0 - st0) // L + 1) * L
    var t = st0 if not params.generic else s_end
    if params.generic:
        for cell in range(st0, en0 + 1):
            s[unsafe_offset=cell] = mat[Int(sf[unsafe_offset=cell]) * m + Int(qrr[unsafe_offset=cell])]
    while t < s_end:
        var sq = sf.unsafe_offset(t).unsafe_load[width=W]()
        var sr = qrr.unsafe_offset(t).unsafe_load[width=W]()
        var wild = sq.eq(params.m1_) | sr.eq(params.m1_)
        var sc = wild.select(params.sc_n_, sq.eq(sr).select(params.sc_mch_, params.sc_mis_))
        comptime if W > L:
            if s_end - t < W:
                sc = _lanes_below[W](s_end - t).select(sc, s.unsafe_offset(t).unsafe_load[width=W]())
        s.unsafe_offset(t).unsafe_store(sc)
        t += W


@always_inline
def _ksw_core_loop[
    L: Int, W: Int, with_cigar: Bool, right: Bool
](
    st: Int,
    en: Int,
    s: MutPointer[Int8, _],
    u: MutPointer[Int8, _],
    v: MutPointer[Int8, _],
    x: MutPointer[Int8, _],
    y: MutPointer[Int8, _],
    x2: MutPointer[Int8, _],
    y2: MutPointer[Int8, _],
    pr: MutPointer[UInt8, _],
    params: _KswParams[W],
):
    """Inner anti-diagonal SIMD loop with `with_cigar` and `right` specialized at compile time."""
    comptime V = SIMD[DType.int8, W]
    var zero_ = params.zero_
    var at = st + (en - st) // W * W
    while at >= st:
        var z = s.unsafe_offset(at).unsafe_load[width=W]()
        var xo = zero_
        var vo = zero_
        var x2o = zero_
        comptime if W > L:
            xo = x.unsafe_offset(at).unsafe_load[width=W]()
            vo = v.unsafe_offset(at).unsafe_load[width=W]()
            x2o = x2.unsafe_offset(at).unsafe_load[width=W]()
        var xt1 = x.unsafe_offset(at - 1).unsafe_load[width=W]()
        var vt1 = v.unsafe_offset(at - 1).unsafe_load[width=W]()
        var a = xt1 + vt1
        var ut = u.unsafe_offset(at).unsafe_load[width=W]()
        var yo = y.unsafe_offset(at).unsafe_load[width=W]()
        var b = yo + ut
        var x2t1 = x2.unsafe_offset(at - 1).unsafe_load[width=W]()
        var a2 = x2t1 + vt1
        var y2o = y2.unsafe_offset(at).unsafe_load[width=W]()
        var b2 = y2o + ut
        var cells = en - at + 1
        var d = V(0)
        comptime if not with_cigar:
            var zab = max(z, a)
            var z2 = max(b, a2)
            z = min(max(max(zab, z2), b2), params.sc_mch_)
        elif not right:
            var d1 = a.gt(z).select(V(1), V(0))
            var zab = max(z, a)
            var d2 = a2.gt(b).select(V(3), V(2))
            var z2 = max(b, a2)
            d = z2.gt(zab).select(d2, d1)
            var z0 = max(zab, z2)
            d = b2.gt(z0).select(V(4), d)
            z = min(max(z0, b2), params.sc_mch_)
        else:
            d = z.gt(a).select(V(0), V(1))
            z = max(z, a)
            d = z.gt(b).select(d, V(2))
            z = max(z, b)
            d = z.gt(a2).select(d, V(3))
            z = max(z, a2)
            d = z.gt(b2).select(d, V(4))
            z = max(z, b2)
            z = min(z, params.sc_mch_)
        # Save u and v; turn a, b, a2, b2 into what a run through each layer costs the next cell.
        u.unsafe_offset(at).unsafe_store(_keep[L](z - vt1, ut, cells))
        v.unsafe_offset(at).unsafe_store(_keep[L](z - ut, vo, cells))
        var tmp = z - params.q_
        a = a - tmp
        b = b - tmp
        tmp = z - params.q2_
        a2 = a2 - tmp
        b2 = b2 - tmp
        x.unsafe_offset(at).unsafe_store(_keep[L](max(a, zero_) - params.qe_, xo, cells))
        y.unsafe_offset(at).unsafe_store(_keep[L](max(b, zero_) - params.qe_, yo, cells))
        x2.unsafe_offset(at).unsafe_store(_keep[L](max(a2, zero_) - params.qe2_, x2o, cells))
        y2.unsafe_offset(at).unsafe_store(_keep[L](max(b2, zero_) - params.qe2_, y2o, cells))
        comptime if with_cigar and not right:
            var f0 = a.gt(zero_).select(V(0x08), zero_) | b.gt(zero_).select(V(0x10), zero_)
            var f1 = a2.gt(zero_).select(V(0x20), zero_) | b2.gt(zero_).select(V(0x40), zero_)
            d = (d | f0) | f1
        elif with_cigar:
            d = d | zero_.gt(a).select(zero_, V(0x08))
            d = d | zero_.gt(b).select(zero_, V(0x10))
            d = d | zero_.gt(a2).select(zero_, V(0x20))
            d = d | zero_.gt(b2).select(zero_, V(0x40))
        comptime if with_cigar:
            pr.unsafe_offset(at).unsafe_store(d.cast[DType.uint8]())
        at -= W


@always_inline
def _reduce_half[
    H: Int
](vals: SIMD[DType.int32, 2 * H], idxs: SIMD[DType.int32, 2 * H]) -> Tuple[SIMD[DType.int32, H], SIMD[DType.int32, H]]:
    """Halves `vals`/`idxs` lane-wise, keeping the greater score or the earlier index on a tie."""
    var lo = vals.slice[H, offset=0]()
    var hi = vals.slice[H, offset=H]()
    var lo_at = idxs.slice[H, offset=0]()
    var hi_at = idxs.slice[H, offset=H]()
    var take = hi.gt(lo) | (hi.eq(lo) & hi_at.lt(lo_at))
    return (take.select(hi, lo), take.select(hi_at, lo_at))


@always_inline
def _ksw_exact_max(
    r: Int,
    st0: Int,
    en0: Int,
    tlen: Int,
    qlen: Int,
    qe: Int,
    zdrop: Int,
    e2: Int,
    h: MutPointer[Int32, _],
    u8: ImmPointer[Int8, _],
    v8: ImmPointer[Int8, _],
    mut ez: KswResult,
) -> Bool:
    """The exact maximum, with the C's 32-bit array and its four-way reduction. Returns True on Z-drop."""
    var max_h: Int
    var max_t: Int
    if r > 0:
        var en1 = st0 + (en0 - st0) // 4 * 4
        if en0 > 0:
            h[unsafe_offset=en0] = h[unsafe_offset=en0 - 1] + Int32(u8[unsafe_offset=en0])
        else:
            h[unsafe_offset=en0] = h[unsafe_offset=en0] + Int32(v8[unsafe_offset=en0])
        max_h = Int(h[unsafe_offset=en0])
        max_t = en0
        # The C reduces four lanes, each the positions `st0 + i (mod 4)`, keeping each lane's first maximum, then
        # takes the lanes in order, a later one only when strictly greater. The same here sixteen at a time:
        # each of the sixteen lanes keeps its first maximum, the lanes of one residue mod 4 then give their
        # class's maximum at its first position.
        comptime M = max(4, 2 * simd_width_of[DType.int32]())
        var lanes = SIMD[DType.int32, M]()
        comptime for k in range(M):
            lanes[k] = Int32(k)
        var best = SIMD[DType.int32, M](Int32.min)
        var at_best = SIMD[DType.int32, M](0)
        var tk = st0
        while tk + M <= en1:
            var hv = (
                h.unsafe_offset(tk).unsafe_load[width=M]()
                + v8.unsafe_offset(tk).unsafe_load[width=M]().cast[DType.int32]()
            )
            h.unsafe_offset(tk).unsafe_store(hv)
            var gt = hv.gt(best)
            best = gt.select(hv, best)
            at_best = gt.select(lanes + Int32(tk), at_best)
            tk += M
        # Lanes of the same residue mod 4 reduce to their class maximum at its earliest position.
        var class_best: SIMD[DType.int32, 4]
        var class_at: SIMD[DType.int32, 4]
        comptime if M == 32:
            var r16 = _reduce_half[16](rebind[SIMD[DType.int32, 32]](best), rebind[SIMD[DType.int32, 32]](at_best))
            var r8 = _reduce_half[8](r16[0], r16[1])
            var r4 = _reduce_half[4](r8[0], r8[1])
            class_best = r4[0]
            class_at = r4[1]
        elif M == 16:
            var r8 = _reduce_half[8](rebind[SIMD[DType.int32, 16]](best), rebind[SIMD[DType.int32, 16]](at_best))
            var r4 = _reduce_half[4](r8[0], r8[1])
            class_best = r4[0]
            class_at = r4[1]
        elif M == 8:
            var r4 = _reduce_half[4](rebind[SIMD[DType.int32, 8]](best), rebind[SIMD[DType.int32, 8]](at_best))
            class_best = r4[0]
            class_at = r4[1]
        else:
            comptime assert M == 4, "M must be a power of two in {4, 8, 16, 32}"
            class_best = rebind[SIMD[DType.int32, 4]](best)
            class_at = rebind[SIMD[DType.int32, 4]](at_best)
        # The rest of the whole fours, after every position above.
        var lanes4 = lanes.slice[4, offset=0]()
        while tk < en1:
            var hv = (
                h.unsafe_offset(tk).unsafe_load[width=4]()
                + v8.unsafe_offset(tk).unsafe_load[width=4]().cast[DType.int32]()
            )
            h.unsafe_offset(tk).unsafe_store(hv)
            var gt = hv.gt(class_best)
            class_best = gt.select(hv, class_best)
            class_at = gt.select(lanes4 + Int32(tk), class_at)
            tk += 4
        comptime for i in range(4):
            if max_h < Int(class_best[i]):
                max_h = Int(class_best[i])
                max_t = Int(class_at[i])
        while tk < en0:
            h[unsafe_offset=tk] += Int32(v8[unsafe_offset=tk])
            if Int(h[unsafe_offset=tk]) > max_h:
                max_h = Int(h[unsafe_offset=tk])
                max_t = tk
            tk += 1
    else:
        h[unsafe_offset=0] = Int32(Int(v8[unsafe_offset=0]) - qe)
        max_h = Int(h[unsafe_offset=0])
        max_t = 0
    if en0 == tlen - 1 and Int(h[unsafe_offset=en0]) > ez.mte:
        ez.mte = Int(h[unsafe_offset=en0])
        ez.mte_q = r - en0
    if r - st0 == qlen - 1 and Int(h[unsafe_offset=st0]) > ez.mqe:
        ez.mqe = Int(h[unsafe_offset=st0])
        ez.mqe_t = st0
    if _apply_zdrop(ez, max_h, r, max_t, zdrop, e2):
        return True
    if r == qlen + tlen - 2 and en0 == tlen - 1:
        ez.score = Int(h[unsafe_offset=tlen - 1])
    return False


@always_inline
def _ksw_approx_max(
    r: Int,
    st0: Int,
    en0: Int,
    tlen: Int,
    qlen: Int,
    qe: Int,
    zdrop: Int,
    e2: Int,
    flag: Int,
    u8: ImmPointer[Int8, _],
    v8: ImmPointer[Int8, _],
    mut h0: Int,
    mut last_h0_t: Int,
    mut ez: KswResult,
) -> Bool:
    """The approximate maximum along one path; the Z-drop only with `APPROX_DROP`. Returns True on Z-drop."""
    if r > 0:
        if last_h0_t >= st0 and last_h0_t <= en0 and last_h0_t + 1 >= st0 and last_h0_t + 1 <= en0:
            var d0 = Int(v8[unsafe_offset=last_h0_t])
            var d1 = Int(u8[unsafe_offset=last_h0_t + 1])
            if d0 > d1:
                h0 += d0
            else:
                h0 += d1
                last_h0_t += 1
        elif last_h0_t >= st0 and last_h0_t <= en0:
            h0 += Int(v8[unsafe_offset=last_h0_t])
        else:
            last_h0_t += 1
            h0 += Int(u8[unsafe_offset=last_h0_t])
    else:
        h0 = Int(v8[unsafe_offset=0]) - qe
        last_h0_t = 0
    if (flag & KSW_EZ_APPROX_DROP) != 0 and _apply_zdrop(ez, h0, r, last_h0_t, zdrop, e2):
        return True
    if r == qlen + tlen - 2 and en0 == tlen - 1:
        ez.score = h0
    return False


@always_inline
def _ksw_run_diagonals[
    L: Int, W: Int, with_cigar: Bool, right: Bool
](qlen: Int, tlen: Int, m: Int, mat: Span[Int8, _], params: _KswParams[W], mut buf: KswBuffers, mut ez: KswResult):
    """Runs all anti-diagonals with `with_cigar` and `right` specialized once for the whole call."""
    var u = buf.u.unsafe_ptr().unsafe_offset(W)
    var v = buf.v.unsafe_ptr().unsafe_offset(W)
    var x = buf.x.unsafe_ptr().unsafe_offset(W)
    var y = buf.y.unsafe_ptr().unsafe_offset(W)
    var x2 = buf.x2.unsafe_ptr().unsafe_offset(W)
    var y2 = buf.y2.unsafe_ptr().unsafe_offset(W)
    var s = buf.s.unsafe_ptr().unsafe_offset(W)
    var sf = buf.sfqr.unsafe_ptr()
    var qr = sf.unsafe_offset(params.tlen_ * L)
    var h = buf.h.unsafe_ptr()
    var p = buf.p.unsafe_ptr()
    var off = buf.off.unsafe_ptr()
    var off_end = buf.off_end.unsafe_ptr()
    var h0 = 0
    var last_h0_t = 0
    var last_st = -1
    var last_en = -1
    for r in range(qlen + tlen - 1):
        var st = max(max(0, r - qlen + 1), (r - params.wr + 1) >> 1)
        var en = min(min(tlen - 1, r), (r + params.wl) >> 1)
        if st > en:
            ez.zdropped = True
            break
        var st0 = st
        var en0 = en
        st = st // L * L
        en = (en + L) // L * L - 1
        var x1 = Int8(-params.q - params.e)
        var x21 = Int8(-params.q2 - params.e2)
        var v1 = Int8(-params.q - params.e)
        if st > 0:
            if st - 1 >= last_st and st - 1 <= last_en:
                x1 = x[unsafe_offset=st - 1]
                x21 = x2[unsafe_offset=st - 1]
                v1 = v[unsafe_offset=st - 1]
        elif r != 0:
            v1 = Int8(-params.e) if r < params.long_thres else (
                Int8(params.long_diff) if r == params.long_thres else Int8(-params.e2)
            )
        if en >= r:
            y[unsafe_offset=r] = Int8(-params.q - params.e)
            y2[unsafe_offset=r] = Int8(-params.q2 - params.e2)
            u[unsafe_offset=r] = Int8(-params.q - params.e) if r == 0 else (
                Int8(-params.e) if r
                < params.long_thres else (Int8(params.long_diff) if r == params.long_thres else Int8(-params.e2))
            )
        _ksw_fill_scores[L, W](params, m, mat, sf, qr.unsafe_offset(qlen - 1 - r), s, st0, en0)
        var pr = p.unsafe_offset(r * params.n_col_ * L - st)
        comptime if with_cigar:
            off[unsafe_offset=r] = st
            off_end[unsafe_offset=r] = en
        var kept_x = x[unsafe_offset=st - 1]
        var kept_v = v[unsafe_offset=st - 1]
        var kept_x2 = x2[unsafe_offset=st - 1]
        x[unsafe_offset=st - 1] = x1
        v[unsafe_offset=st - 1] = v1
        x2[unsafe_offset=st - 1] = x21
        _ksw_core_loop[L, W, with_cigar, right](st, en, s, u, v, x, y, x2, y2, pr, params)
        x[unsafe_offset=st - 1] = kept_x
        v[unsafe_offset=st - 1] = kept_v
        x2[unsafe_offset=st - 1] = kept_x2
        if not params.approx_max:
            if _ksw_exact_max(r, st0, en0, tlen, qlen, params.qe, params.zdrop, params.e2, h, u, v, ez):
                break
        elif _ksw_approx_max(
            r, st0, en0, tlen, qlen, params.qe, params.zdrop, params.e2, params.flag, u, v, h0, last_h0_t, ez
        ):
            break
        last_st = st
        last_en = en


def _ksw_finish_cigar(mut ez: KswResult, buf: KswBuffers, n_col: Int, tlen: Int, qlen: Int, end_bonus: Int, flag: Int):
    """Walks back the optimal CIGAR after all anti-diagonals finish."""
    var rev_cigar = (flag & KSW_EZ_REV_CIGAR) != 0
    if not ez.zdropped and (flag & KSW_EZ_EXTZ_ONLY) == 0:
        _backtrack(ez, buf, n_col, tlen - 1, qlen - 1, rev_cigar)
    elif not ez.zdropped and (flag & KSW_EZ_EXTZ_ONLY) != 0 and ez.mqe + end_bonus > ez.max:
        ez.reach_end = True
        _backtrack(ez, buf, n_col, ez.mqe_t, qlen - 1, rev_cigar)
    elif ez.max_t >= 0 and ez.max_q >= 0:
        _backtrack(ez, buf, n_col, ez.max_t, ez.max_q, rev_cigar)


def ksw_extd2[
    L: Int = 16, W: Int = L
](
    query: Span[UInt8, _],
    target: Span[UInt8, _],
    m: Int,
    mat: Span[Int8, _],
    q_in: Int,
    e_in: Int,
    q2_in: Int,
    e2_in: Int,
    w_in: Int,
    zdrop: Int,
    end_bonus: Int,
    flag: Int,
    mut buf: KswBuffers,
    mut ez: KswResult,
):
    """`ksw_extd2_sse(km, qlen, query, tlen, target, m, mat, q, e, q2, e2, w, zdrop, end_bonus, flag, ez)`.

    `L` is the vector width the results follow: the cells an anti-diagonal computes past the band's edge are those of
    whole `L`-wide vectors, as the C's (16, SSE) are. `W`, a multiple of `L`, is how many cells one instruction
    computes: an anti-diagonal's cells depend only on the one before, so its `L`-rounded range runs `W` at a time, the
    last piece storing nothing past it; `ksw_extd2[16, 64]` gives the C's results at AVX-512's width."""
    comptime assert W % L == 0, "W computes whole L-wide vectors"
    ez.reset()
    var qlen = len(query)
    var tlen = len(target)
    if m <= 1 or qlen <= 0 or tlen <= 0:
        return
    var q = q_in
    var e = e_in
    var q2 = q2_in
    var e2 = e2_in
    if q2 + e2 < q + e:
        var tq = q
        q = q2
        q2 = tq
        var te = e
        e = e2
        e2 = te
    var qe = q_in + e_in  # the C sets qe before it swaps the pieces, and H[0] subtracts that one
    var with_cigar = (flag & KSW_EZ_SCORE_ONLY) == 0
    var right = (flag & KSW_EZ_RIGHT) != 0
    var w = w_in if w_in >= 0 else max(tlen, qlen)
    var tlen_ = (tlen + L - 1) // L
    var n_col_ = (min(min(qlen, tlen), w + 1) + L - 1) // L + 1
    var qlen_ = (qlen + L - 1) // L
    var min_sc = Int(mat[1])
    for k in range(1, m * m):
        min_sc = min(min_sc, Int(mat[k]))
    if -min_sc > 2 * (q + e):
        return
    var long_thres = (q2 - q) // (e - e2) - 1 if e != e2 else 0
    if q2 + e2 + long_thres * e2 > q + e + long_thres * e:
        long_thres += 1
    var long_diff = long_thres * (e - e2) - (q2 - q) - e2
    var params = _KswParams[W](q, e, q2, e2, qe, w, n_col_, tlen_, long_thres, long_diff, zdrop, flag, m, mat)
    _ksw_init_buffers[L, W](query, target, q, e, q2, e2, params.approx_max, with_cigar, n_col_, tlen_, qlen_, buf)
    if with_cigar:
        if right:
            _ksw_run_diagonals[L, W, True, True](qlen, tlen, m, mat, params, buf, ez)
        else:
            _ksw_run_diagonals[L, W, True, False](qlen, tlen, m, mat, params, buf, ez)
        _ksw_finish_cigar(ez, buf, n_col_ * L, tlen, qlen, end_bonus, flag)
    else:
        _ksw_run_diagonals[L, W, False, False](qlen, tlen, m, mat, params, buf, ez)


def ksw_extension_stop(
    query: Span[UInt8, _],
    target: Span[UInt8, _],
    m: Int,
    mat: Span[Int8, _],
    q: Int,
    e: Int,
    q2: Int,
    e2: Int,
    zdrop: Int,
    end_bonus: Int,
    generic: Bool,
) -> Optional[Tuple[Int, Int, Int]]:
    """Where minimap2's extension stops (`ksw_extd2` with `KSW_EZ_EXTZ_ONLY`, no band), with `generic` `mat` read
    whole (`KSW_EZ_GENERIC_SC`), else a match `mat[0]` and a mismatch `mat[1]`, as minimap2 runs each: its
    score and the target's and the query's letters it covers. The best cell, the first of an anti-diagonal's
    best by target letter, unless the Z-drop gave up, or the best reaching the query's end (the first by
    target letter) scores more with `end_bonus` added; nothing, scoring zero, when no cell scores above it or a
    side is empty. None where KSW2's eight-bit cells cannot hold the scores (a cell's step, `mat`'s best plus the
    dearest gap letter, past 127), where it aligns nothing because a mismatch costs more than two gap letters
    opened (`-min_sc > 2 (q + e)`), and for a `generic` table some letter's match scoring other than the best."""
    var best_score = Int(mat[0])
    var worst_score = Int(mat[0])
    for k in range(m * m):
        best_score = max(best_score, Int(mat[k]))
        worst_score = min(worst_score, Int(mat[k]))
    if best_score + max(q + e, q2 + e2) > 127 or -worst_score > 2 * min(q + e, q2 + e2):
        return None
    if generic:
        # Its recurrence holds for tables whose every match scores the best, the same for every letter, as
        # minimap2's do (a transition's score among the mismatches); on others it scores cells too low.
        for code in range(m):
            if Int(mat[code * m + code]) != best_score:
                return None
    if len(query) == 0 or len(target) == 0:
        return (0, 0, 0)
    var buf = KswBuffers()
    var ez = KswResult()
    var flag = KSW_EZ_SCORE_ONLY | KSW_EZ_EXTZ_ONLY | (KSW_EZ_GENERIC_SC if generic else 0)
    # With no band every vector width gives the same cells (see `ksw_extd2`): the machine's widest.
    comptime WIDE = max(16, simd_width_of[DType.int8]())
    ksw_extd2[16, WIDE](query, target, m, mat, q, e, q2, e2, -1, zdrop, end_bonus, flag, buf, ez)
    # As the C's walk back chooses its start (`ksw_extd2_sse`'s end).
    if not ez.zdropped and ez.mqe + end_bonus > ez.max:
        return (ez.mqe, ez.mqe_t + 1, len(query))
    if ez.max_t >= 0 and ez.max_q >= 0:
        return (ez.max, ez.max_t + 1, ez.max_q + 1)
    return (0, 0, 0)
