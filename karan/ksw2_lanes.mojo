"""
KSW2's global dual-affine alignment (`ksw_extd2` without a flag, as minimap2 fills the gaps between a chain's
anchors) for many pairs at once, a pair a lane of one SIMD register: the same cells, the same choice among equal
alignments, so the same CIGARs as `karan.ksw2` wherever the band holds the alignment.

`karan.ksw2` runs one pair along its anti-diagonals, a vector of cells a step, so every step pays its bounds,
boundary cells and score vector for the few dozen cells a narrow band holds. Here a batch of pairs runs row by
row (a target letter a row, a query letter a column) and each step is one cell of every pair: the per-step work is
shared by the whole batch, and every lane holds a cell.

Each cell keeps Gotoh's five scores as KSW2's difference recurrence implies them, absolute and in sixteen bits:
`H` the best, `E1`, `E2` ending in a deletion (target letters alone) of each gap piece, `F1`, `F2` in an insertion.
A gap of `k` letters costs `q + k e`, or `q2 + k e2`; a match earns `a`, a mismatch costs `b`, the wildcard (code 4)
`ambi`. Its code byte is KSW2's: which source gave `H`, the diagonal before a deletion before an insertion, the
first piece before the second, a later source only when strictly better; and in bits 3 to 6 whether the next cell's
gap of each layer continues this one, only when strictly better than one opened here. A cell keeps it as the eight
comparisons that make it, each a mask of the batch's lanes (`N` bits): building the bytes lane by lane took more
than the cell's scores. The walk back is `ksw_backtrack` over rows, each step reading its lane's code from the
masks.

The band is KSW2's, the diagonals `-w + 1 ..= w` of target letters less query letters, one `w` for the batch, or
each pair its own (`bands`, none wider than `w`): a pair's cells outside its own band are held at minus infinity,
as KSW2 run in that band alone holds them, so its alignment is the one its band gives whatever pairs share the
batch. Cells outside the band are lost, as KSW2's are when its band is the whole matrix: the two agree whenever the
alignment stays inside, which the caller checks (`touches_band`). Scores must stay within sixteen bits: pairs of up to
`MAX_LANE_LENGTH` letters whose scores in their band `scores_fit`; past it, cells below `NEG` are lost and the walk
back leaves the band.
"""

from std.memory import pack_bits

comptime MAX_LANE_LENGTH = 6000
"""The longest side a pair may have: its scores, a match or a gap letter at a time, stay inside sixteen bits."""
comptime NEG = Int16(-30000)


def scores_fit(
    target_length: Int, query_length: Int, band: Int, a: Int, b: Int, ambi: Int, q: Int, e: Int, q2: Int, e2: Int
) -> Bool:
    """Whether every cell of a pair in its band keeps its scores inside sixteen bits, above `NEG` with room for a gap
    opened below it: no cell in the band scores less than the path along the main diagonal, every letter a
    mismatch, then one gap of at most `band` letters, nor more than every letter a match. Large mismatch costs on long
    pairs (minimap2's asm5, `b` 19) pass it where `MAX_LANE_LENGTH` alone holds; such a pair belongs to `karan.ksw2`."""
    var diagonal = min(target_length, query_length)
    var substitution = max(b, ambi if ambi != 0 else max(e, e2))
    var gap = min(q + band * e, q2 + band * e2)
    var opening = max(q + e, q2 + e2)
    return diagonal * a < Int(Int16.max) and diagonal * substitution + gap + opening < -Int(NEG)


struct LaneBuffers[N: Int](Movable):
    """One thread's memory for batches of `N` pairs: the previous row's `H`, `E1`, `E2` by column, the letters
    by column (each pair's query letter in its lane), and the code bytes, a row's band at a time."""

    var h: List[SIMD[DType.int16, Self.N]]
    var e1: List[SIMD[DType.int16, Self.N]]
    var e2: List[SIMD[DType.int16, Self.N]]
    var query: List[SIMD[DType.uint8, Self.N]]
    var codes: List[SIMD[DType.uint8, Self.N]]

    def __init__(out self):
        self.h = List[SIMD[DType.int16, Self.N]]()
        self.e1 = List[SIMD[DType.int16, Self.N]]()
        self.e2 = List[SIMD[DType.int16, Self.N]]()
        self.query = List[SIMD[DType.uint8, Self.N]]()
        self.codes = List[SIMD[DType.uint8, Self.N]]()


@always_inline
def _mask_type[N: Int]() -> DType:
    """The unsigned integer of `N` bits, one a lane: a cell's eight comparison masks fill its `N` code bytes."""
    comptime assert N == 8 or N == 16 or N == 32 or N == 64, "a batch of 8, 16, 32 or 64 lanes"
    comptime if N == 8:
        return DType.uint8
    elif N == 16:
        return DType.uint16
    elif N == 32:
        return DType.uint32
    else:
        return DType.uint64


def _has_wildcard(letters: ImmPointer[UInt8, ImmUntrackedOrigin], length: Int) -> Bool:
    """Whether the letters hold the wildcard, code 4."""
    comptime W = 64
    var k = 0
    while k + W <= length:
        if letters.unsafe_offset(k).unsafe_load[width=W]().eq(4).reduce_or():
            return True
        k += W
    while k < length:
        if letters[unsafe_offset=k] == 4:
            return True
        k += 1
    return False


@always_inline
def _push(mut cigar: List[UInt32], op: Int, length: Int):
    if len(cigar) == 0 or Int(cigar[len(cigar) - 1] & 0xF) != op:
        cigar.append(UInt32(length << 4 | op))
    else:
        cigar[len(cigar) - 1] += UInt32(length << 4)


struct _LaneParams[N: Int](ImplicitlyCopyable, TrivialRegisterPassable):
    """Band and scoring vectors shared across all rows of one `ksw_lanes` batch."""

    var w: Int
    var narrowest: Int
    var width: Int
    var q: Int
    var e: Int
    var q2: Int
    var e2: Int
    var lane_w: SIMD[DType.int16, Self.N]
    var qe: SIMD[DType.int16, Self.N]
    var qe2: SIMD[DType.int16, Self.N]
    var ev: SIMD[DType.int16, Self.N]
    var e2v: SIMD[DType.int16, Self.N]
    var qv: SIMD[DType.int16, Self.N]
    var q2v: SIMD[DType.int16, Self.N]
    var match_: SIMD[DType.int16, Self.N]
    var mismatch: SIMD[DType.int16, Self.N]
    var wild: SIMD[DType.int16, Self.N]

    def __init__(
        out self,
        w: Int,
        narrowest: Int,
        width: Int,
        q: Int,
        e: Int,
        q2: Int,
        e2: Int,
        a: Int,
        b: Int,
        ambi: Int,
        lane_w: SIMD[DType.int16, Self.N],
    ):
        comptime V = SIMD[DType.int16, Self.N]
        self.w = w
        self.narrowest = narrowest
        self.width = width
        self.q = q
        self.e = e
        self.q2 = q2
        self.e2 = e2
        self.lane_w = lane_w
        self.qe = V(Int16(q + e))
        self.qe2 = V(Int16(q2 + e2))
        self.ev = V(Int16(e))
        self.e2v = V(Int16(e2))
        self.qv = V(Int16(q))
        self.q2v = V(Int16(q2))
        self.match_ = V(Int16(a))
        self.mismatch = V(Int16(-b))
        self.wild = V(Int16(-ambi if ambi != 0 else -e2))  # KSW2's: a wildcard scored zero scores -e2


@always_inline
def _lanes_prepare_buffers[
    N: Int
](
    lanes: Int,
    queries: List[ImmPointer[UInt8, ImmUntrackedOrigin]],
    query_lengths: List[Int],
    n: Int,
    m: Int,
    width: Int,
    w: Int,
    q: Int,
    e: Int,
    q2: Int,
    e2: Int,
    bands: List[Int],
    mut buf: LaneBuffers[N],
) -> Tuple[SIMD[DType.int16, N], Int]:
    """Prepares query columns, DP buffers, code buffer, per-lane bands, and initializes row 0."""
    comptime V = SIMD[DType.int16, N]
    comptime B = SIMD[DType.uint8, N]
    buf.query.resize(m + 1, B(0))
    for j in range(1, m + 1):
        var col = B(4)
        for l in range(lanes):
            if j - 1 < query_lengths[l]:
                col[l] = queries[l][unsafe_offset=j - 1]
        buf.query[j] = col
    buf.h.resize(m + 2, V(NEG))
    buf.e1.resize(m + 2, V(NEG))
    buf.e2.resize(m + 2, V(NEG))
    var cells = (n + 1) * width
    if buf.codes.capacity() < cells:
        buf.codes = List[B](capacity=cells)
    else:
        buf.codes.clear()
    buf.codes.resize(unsafe_uninit_length=cells)
    var lane_w = V(Int16(w))
    var narrowest = w
    for l in range(min(lanes, len(bands))):
        lane_w[l] = Int16(bands[l])
        narrowest = min(narrowest, bands[l])
    var neg = V(NEG)
    for j in range(m + 2):
        buf.h[j] = neg
        buf.e1[j] = neg
        buf.e2[j] = neg
    for j in range(0, min(m, w - 1) + 1):
        var h0 = V(Int16(0)) if j == 0 else V(Int16(-min(q + j * e, q2 + j * e2)))
        buf.h[j] = V(Int16(j)).le(lane_w - 1).select(h0, neg) if j > narrowest - 1 else h0
    return (lane_w, narrowest)


@always_inline
def _lanes_fill_row[
    N: Int, M: DType, checked: Bool
](
    i: Int,
    m: Int,
    tl: SIMD[DType.uint8, N],
    p: _LaneParams[N],
    h: MutPointer[SIMD[DType.int16, N], _],
    e1: MutPointer[SIMD[DType.int16, N], _],
    e2p: MutPointer[SIMD[DType.int16, N], _],
    qc: ImmPointer[SIMD[DType.uint8, N], _],
    codes: MutPointer[Scalar[M], _],
):
    """Fills one DP row across all `N` lanes, with `checked` specialized at compile time for wildcards."""
    comptime V = SIMD[DType.int16, N]
    comptime B = SIMD[DType.uint8, N]
    var neg = V(NEG)
    var lo = max(0, i - p.w)
    var hi = min(m, i + p.w - 1)
    var diag = h[unsafe_offset=lo - 1] if lo > 0 else neg
    var left = neg
    var f1 = neg
    var f2 = neg
    if lo == 0:
        var hv = V(Int16(-min(p.q + i * p.e, p.q2 + i * p.e2)))
        var d1 = max(max(h[unsafe_offset=0] - p.qe, e1[unsafe_offset=0] - p.ev), neg)
        var d2 = max(max(h[unsafe_offset=0] - p.qe2, e2p[unsafe_offset=0] - p.e2v), neg)
        diag = h[unsafe_offset=0]
        if i > p.narrowest:
            var inside = V(Int16(i)).le(p.lane_w)
            hv = inside.select(hv, neg)
            d1 = inside.select(d1, neg)
            d2 = inside.select(d2, neg)
        h[unsafe_offset=0] = hv
        e1[unsafe_offset=0] = d1
        e2p[unsafe_offset=0] = d2
        left = hv
    var row = codes.unsafe_offset(8 * i * p.width)
    for j in range(max(lo, 1), hi + 1):
        var up = h[unsafe_offset=j]
        var qj = qc[unsafe_offset=j]
        var sc = tl.eq(qj).select(p.match_, p.mismatch)
        comptime if checked:
            sc = (tl.eq(B(4)) | qj.eq(B(4))).select(p.wild, sc)
        var z = diag + sc
        var de1 = max(max(up - p.qe, e1[unsafe_offset=j] - p.ev), neg)
        var de2 = max(max(up - p.qe2, e2p[unsafe_offset=j] - p.e2v), neg)
        f1 = max(max(left - p.qe, f1 - p.ev), neg)
        f2 = max(max(left - p.qe2, f2 - p.e2v), neg)
        var from_e1 = de1.gt(z)
        z = max(z, de1)
        var from_f1 = f1.gt(z)
        z = max(z, f1)
        var from_e2 = de2.gt(z)
        z = max(z, de2)
        var from_f2 = f2.gt(z)
        z = max(z, f2)
        var cell = row.unsafe_offset(8 * (j - i + p.w))
        cell[unsafe_offset=0] = pack_bits[M](from_e1)
        cell[unsafe_offset=1] = pack_bits[M](from_f1)
        cell[unsafe_offset=2] = pack_bits[M](from_e2)
        cell[unsafe_offset=3] = pack_bits[M](from_f2)
        cell[unsafe_offset=4] = pack_bits[M](de1.gt(z - p.qv))
        cell[unsafe_offset=5] = pack_bits[M](f1.gt(z - p.qv))
        cell[unsafe_offset=6] = pack_bits[M](de2.gt(z - p.q2v))
        cell[unsafe_offset=7] = pack_bits[M](f2.gt(z - p.q2v))
        if j < i - p.narrowest or j > i + p.narrowest - 1:
            var inside = V(Int16(j)).ge(V(Int16(i)) - p.lane_w) & V(Int16(j)).le(V(Int16(i)) + p.lane_w - 1)
            z = inside.select(z, neg)
            de1 = inside.select(de1, neg)
            de2 = inside.select(de2, neg)
            f1 = inside.select(f1, neg)
            f2 = inside.select(f2, neg)
        diag = up
        h[unsafe_offset=j] = z
        e1[unsafe_offset=j] = de1
        e2p[unsafe_offset=j] = de2
        left = z
    if hi + 1 <= m:
        h[unsafe_offset=hi + 1] = neg
        e1[unsafe_offset=hi + 1] = neg
        e2p[unsafe_offset=hi + 1] = neg


def _lanes_backtrack[
    N: Int, M: DType
](
    lanes: Int,
    target_lengths: List[Int],
    query_lengths: List[Int],
    width: Int,
    w: Int,
    lane_w: SIMD[DType.int16, N],
    codes: ImmPointer[Scalar[M], _],
    mut cigars: List[List[UInt32]],
):
    """Each pair's walk back, `ksw_backtrack` by rows, from its last cell."""
    cigars.resize(lanes, List[UInt32]())
    for l in range(lanes):
        ref cigar = cigars[l]
        cigar.clear()
        var i = target_lengths[l]
        var j = query_lengths[l]
        var band = Int(lane_w[l])
        var bit = Scalar[M](1) << Scalar[M](l)
        var state = 0
        while i > 0 and j > 0:
            var force_state = -1
            if j < max(1, i - band):
                force_state = 2
            if j > i + band - 1:
                force_state = 1
            if force_state >= 0:
                state = force_state
            else:
                # The lane's code, read from the cell's masks as far as the step needs it: whether the gap being
                # walked goes on (its flag), and only off a gap the last source that won.
                var cell = codes.unsafe_offset(8 * (i * width + j - i + w))
                if state != 0 and (cell[unsafe_offset=3 + state] & bit) == 0:
                    state = 0
                if state == 0:
                    if (cell[unsafe_offset=3] & bit) != 0:
                        state = 4
                    elif (cell[unsafe_offset=2] & bit) != 0:
                        state = 3
                    elif (cell[unsafe_offset=1] & bit) != 0:
                        state = 2
                    elif (cell[unsafe_offset=0] & bit) != 0:
                        state = 1
            if state == 0:
                _push(cigar, 0, 1)
                i -= 1
                j -= 1
            elif state == 1 or state == 3:
                _push(cigar, 2, 1)
                i -= 1
            else:
                _push(cigar, 1, 1)
                j -= 1
        if i > 0:
            _push(cigar, 2, i)
        if j > 0:
            _push(cigar, 1, j)
        cigar.reverse()


def _lanes_fill_rows[
    N: Int, M: DType, checked: Bool
](
    lanes: Int,
    n: Int,
    m: Int,
    targets: List[ImmPointer[UInt8, ImmUntrackedOrigin]],
    target_lengths: List[Int],
    p: _LaneParams[N],
    mut buf: LaneBuffers[N],
):
    """Runs all DP rows for one batch, with wildcard checking specialized at compile time."""
    comptime B = SIMD[DType.uint8, N]
    var h = buf.h.unsafe_ptr()
    var e1 = buf.e1.unsafe_ptr()
    var e2p = buf.e2.unsafe_ptr()
    var qc = buf.query.unsafe_ptr()
    var codes = buf.codes.unsafe_ptr().unsafe_bitcast[Scalar[M]]()
    for i in range(1, n + 1):
        var tl = B(4)
        for l in range(lanes):
            if i - 1 < target_lengths[l]:
                tl[l] = targets[l][unsafe_offset=i - 1]
        _lanes_fill_row[N, M, checked](i, m, tl, p, h, e1, e2p, qc, codes)


def ksw_lanes[
    N: Int
](
    targets: List[ImmPointer[UInt8, ImmUntrackedOrigin]],
    target_lengths: List[Int],
    queries: List[ImmPointer[UInt8, ImmUntrackedOrigin]],
    query_lengths: List[Int],
    a: Int,
    b: Int,
    ambi: Int,
    q_in: Int,
    e_in: Int,
    q2_in: Int,
    e2_in: Int,
    w: Int,
    mut buf: LaneBuffers[N],
    mut cigars: List[List[UInt32]],
    bands: List[Int] = List[Int](),
):
    """Aligns up to `N` pairs (the `target_lengths[l]` letters at `targets[l]` against the `query_lengths[l]` at
    `queries[l]`, codes 0 to 3 and the wildcard 4; the pointers are untracked, so the caller keeps the letters
    alive past the call) end to end,
    each its CIGAR into `cigars[l]` as KSW2's (`length << 4 | op`, `M` `I` `D`), all in the band `w`, or each in
    its own band `bands[l]` (at most `w`) when `bands` are given."""
    comptime M = _mask_type[N]()
    var lanes = len(targets)
    for lane in range(lanes):
        debug_assert(
            scores_fit(
                target_lengths[lane],
                query_lengths[lane],
                bands[lane] if len(bands) > 0 else w,
                a,
                b,
                ambi,
                q_in,
                e_in,
                q2_in,
                e2_in,
            ),
            "ksw_lanes: a pair's scores pass sixteen bits in its band (see scores_fit)",
        )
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
    var n = 0
    var m = 0
    for l in range(lanes):
        n = max(n, target_lengths[l])
        m = max(m, query_lengths[l])
    var width = 2 * w + 1
    var band_info = _lanes_prepare_buffers[N](lanes, queries, query_lengths, n, m, width, w, q, e, q2, e2, bands, buf)
    var params = _LaneParams[N](w, band_info[1], width, q, e, q2, e2, a, b, ambi, band_info[0])
    var wildcards = False
    for l in range(lanes):
        wildcards = (
            wildcards or _has_wildcard(targets[l], target_lengths[l]) or _has_wildcard(queries[l], query_lengths[l])
        )
    if wildcards:
        _lanes_fill_rows[N, M, True](lanes, n, m, targets, target_lengths, params, buf)
    else:
        _lanes_fill_rows[N, M, False](lanes, n, m, targets, target_lengths, params, buf)
    var codes = buf.codes.unsafe_ptr().unsafe_bitcast[Scalar[M]]()
    _lanes_backtrack[N, M](lanes, target_lengths, query_lengths, width, w, params.lane_w, codes, cigars)


def touches_band(cigar: List[UInt32], w: Int, margin: Int) -> Bool:
    """Whether an alignment (KSW2's CIGAR) comes within `margin` diagonals of the band `w`'s edge."""
    var i = 0
    var j = 0
    for c in cigar:
        var op = Int(c & 0xF)
        var k = Int(c >> 4)
        if op != 1:
            i += k
        if op != 2:
            j += k
        if i - j >= w - margin or j - i >= w - 1 - margin:
            return True
    return False
