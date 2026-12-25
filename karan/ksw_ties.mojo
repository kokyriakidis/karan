"""
KSW2's rule for equal alignments over karan's costs (`Ties.KSW2`): of the alignments of a stretch that cost the
least, the one minimap2's KSW2 writes, the rule plegma's graph alignment follows too.

KSW2 walks back from the end of the stretch and at every cell takes, of the moves into it that give its best
score, the diagonal (a match or a substitution), then a deletion of the first gap piece (a reference letter
alone), an insertion of it (a query letter alone), a deletion of the second piece, an insertion of it: gaps come
as early as the cost allows and substitutions as late. Inside a gap it keeps to the gap while the gap's run into
the cell costs strictly less than one opened there. A rule of cells, it needs the costs of the cells
about the path. The edit and wavefront searches walk it themselves through the fronts they keep
(`traceback.ksw2_diagonal_into`, `gap_affine.ksw2_trace`); a path any other way found, by a full sweep, a split
pair, the lanes, free ends or an extension, is written again here by Gotoh's recurrence (`ksw_cigar`).

Costs and scores choose alike. A score with a match reward, as KSW2 maximizes, is at a cell `(i, j)` the reward's
`(i + j) / 2` less half a cost (a substitution `2 (b + a)`, a gap of `k` letters `2 q + (2 e + a) k`), the same
for every move into that cell: so its moves tie, and its gaps run on, exactly where these costs' do. The first
gap piece is the one cheaper to open and extend once, as KSW2 orders them.

The cells swept are those that can lie on an alignment of least cost: a cell is kept while its cost so far, in
any layer, and the least the letters left can cost (their gap, from the difference in letters left) come to no
more than the path given costs. Every cell of every alignment of least cost passes, and its cost is exact, as the
cells it is reached from pass too; a cell dropped costs without bound, never less than it does. KSW2's walk reads
only the cells of alignments of least cost, so it is the whole matrix's, at about the cost of the cells a
wavefront search visits.
"""


from .modes import Costs
from .penalties import reduced_costs

comptime INF = Int32(1 << 29)

comptime _MATCH = UInt8(ord("="))
comptime _MISMATCH = UInt8(ord("X"))
comptime _INSERTION = UInt8(ord("I"))
comptime _DELETION = UInt8(ord("D"))

comptime LANES = 16
"""Cells of an anti-diagonal a vector holds: 32-bit costs in a 512-bit register."""

comptime _V = SIMD[DType.int32, LANES]
comptime _B = SIMD[DType.uint8, LANES]


@fieldwise_init
struct _Piece(ImplicitlyCopyable, TrivialRegisterPassable):
    var opening: Int32
    var extension: Int32


@always_inline
def _ordered(a: _Piece, b: _Piece) -> Tuple[_Piece, _Piece]:
    """The two pieces with the cheaper first letter first, as KSW2 orders them (`q2 + e2 < q + e` swaps)."""
    if b.opening + b.extension < a.opening + a.extension:
        return (b, a)
    return (a, b)


@fieldwise_init
struct _OrderedCosts(ImplicitlyCopyable, TrivialRegisterPassable):
    """Mismatch cost and insertion/deletion pieces ordered by cheaper first letter."""

    var two: Bool
    var x: Int32
    var i1: _Piece
    var i2: _Piece
    var d1: _Piece
    var d2: _Piece

    @staticmethod
    @always_inline
    def of(costs: Costs, two: Bool) -> Self:
        var ins = _ordered(
            _Piece(Int32(costs.opening), Int32(costs.extension)),
            _Piece(Int32(costs.opening2), Int32(costs.extension2)),
        ) if two else (_Piece(Int32(costs.opening), Int32(costs.extension)), _Piece(INF, 0))
        var dels = _ordered(
            _Piece(Int32(costs.deletion_opening), Int32(costs.deletion_extension)),
            _Piece(Int32(costs.deletion_opening2), Int32(costs.deletion_extension2)),
        ) if two else (_Piece(Int32(costs.deletion_opening), Int32(costs.deletion_extension)), _Piece(INF, 0))
        return Self(two, Int32(costs.mismatch), ins[0], ins[1], dels[0], dels[1])


@fieldwise_init
struct _DiagWindow(ImplicitlyCopyable, TrivialRegisterPassable):
    var clo: Int
    var chi: Int
    var top_live: Bool
    var top_cost: Int32
    var side_live: Bool
    var side_cost: Int32


@fieldwise_init
struct _ShapedVecs(ImplicitlyCopyable, TrivialRegisterPassable):
    """Broadcast vector constants for the anti-diagonal sweep loop."""

    var lane: _V
    var inf: _V
    var xv: _V
    var d1oe: _V
    var d1e: _V
    var d1o: _V
    var i1oe: _V
    var i1e: _V
    var i1o: _V
    var d2oe: _V
    var d2e: _V
    var d2o: _V
    var i2oe: _V
    var i2e: _V
    var i2o: _V
    var del_least: _V
    var ins_least: _V
    var ceiling: _V
    var zero: _V
    var longest: _V

    @staticmethod
    @always_inline
    def of(oc: _OrderedCosts, bound: Int32) -> Self:
        var lane = _V(0)
        for k in range(LANES):
            lane[k] = Int32(k)
        # The least the letters left can cost: their difference as one gap, or inside a gap of that kind already,
        # as its letters at the cheaper extension.
        var del_least = _V(min(oc.d1.extension, oc.d2.extension) if oc.two else oc.d1.extension)
        var ins_least = _V(min(oc.i1.extension, oc.i2.extension) if oc.two else oc.i1.extension)
        return Self(
            lane,
            _V(INF),
            _V(oc.x),
            _V(oc.d1.opening + oc.d1.extension),
            _V(oc.d1.extension),
            _V(oc.d1.opening),
            _V(oc.i1.opening + oc.i1.extension),
            _V(oc.i1.extension),
            _V(oc.i1.opening),
            _V(oc.d2.opening + oc.d2.extension),
            _V(oc.d2.extension),
            _V(oc.d2.opening),
            _V(oc.i2.opening + oc.i2.extension),
            _V(oc.i2.extension),
            _V(oc.i2.opening),
            del_least,
            ins_least,
            _V(bound),
            _V(0),
            # Letters left past this many count as no more, a bound still under their cost, kept clear of overflow.
            _V(1 << 16),
        )


struct TieBuffers(Movable):
    """One thread's memory for `ksw_cigar`: the cells' rows of costs, code bytes, and traceback scratch."""

    var lo: List[Int]
    var hi: List[Int]
    var offset: List[Int]
    var h: List[Int32]
    var e1: List[Int32]
    var e2: List[Int32]
    var codes: List[UInt8]
    # The anti-diagonal sweep's: three rows of H, two of each gap layer, by reference letter; each
    # anti-diagonal's reference range and code offset; the letters padded for whole vectors.
    var hd: List[Int32]
    var gl: List[Int32]
    var ilo: List[Int]
    var ihi: List[Int]
    var vstart: List[Int]
    var coff: List[Int]
    var rpad: List[UInt8]
    var qpad: List[UInt8]
    # Reusable traceback buffer so walks do not allocate a fresh list on every call.
    var back: List[UInt64]

    def __init__(out self):
        self.lo = List[Int]()
        self.hi = List[Int]()
        self.offset = List[Int]()
        self.h = List[Int32]()
        self.e1 = List[Int32]()
        self.e2 = List[Int32]()
        self.codes = List[UInt8]()
        self.hd = List[Int32]()
        self.gl = List[Int32]()
        self.ilo = List[Int]()
        self.ihi = List[Int]()
        self.vstart = List[Int]()
        self.coff = List[Int]()
        self.rpad = List[UInt8]()
        self.qpad = List[UInt8]()
        self.back = List[UInt64]()


@always_inline
def _push(mut runs: List[UInt64], letter: UInt8, length: Int):
    if len(runs) > 0 and UInt8(runs[len(runs) - 1] & 0xFF) == letter:
        runs[len(runs) - 1] += UInt64(length) << 8
    else:
        runs.append((UInt64(length) << 8) | UInt64(letter))


@always_inline
def _step_back(
    mut back: List[UInt64],
    reference: Span[UInt8, _],
    query: Span[UInt8, _],
    mut i: Int,
    mut j: Int,
    mut state: Int,
    tmp: Int,
    force: Int = -1,
):
    """One KSW2 backtrack transition at cell `(i, j)` with code byte `tmp`."""
    if state == 0:
        state = tmp & 7
    elif ((tmp >> (state + 2)) & 1) == 0:
        state = 0
    if state == 0:
        state = tmp & 7
    if force >= 0:
        state = force
    if state == 0:
        _push(back, _MATCH if reference[i - 1] == query[j - 1] else _MISMATCH, 1)
        i -= 1
        j -= 1
    elif state == 1 or state == 3:
        _push(back, _DELETION, 1)
        i -= 1
    else:
        _push(back, _INSERTION, 1)
        j -= 1


@always_inline
def _finish_walk(mut back: List[UInt64], i: Int, j: Int, mut runs: List[UInt64]):
    """Close any remaining edge gap and reverse `back` into `runs`."""
    if i > 0:
        _push(back, _DELETION, i)
    if j > 0:
        _push(back, _INSERTION, j)
    runs.clear()
    for k in range(len(back) - 1, -1, -1):
        _push(runs, UInt8(back[k] & 0xFF), Int(back[k] >> 8))


def _rows_band(n: Int, m: Int, low: Int, high: Int, mut buf: TieBuffers) -> Bool:
    """For each reference row `0 ..= n`, the query columns inside the diagonals `low ..= high` (reference letters
    less query letters); whether they join the start to the end."""
    buf.lo.resize(n + 1, 0)
    buf.hi.resize(n + 1, 0)
    for r in range(n + 1):
        buf.lo[r] = max(0, r - high)
        buf.hi[r] = min(m, r - low)
    if buf.lo[0] != 0 or buf.hi[n] != m:
        return False
    for r in range(n + 1):
        if buf.lo[r] > buf.hi[r]:
            return False
        if r > 0 and buf.lo[r] > buf.hi[r - 1] + 1:
            return False
    return True


def _gap(k: Int32, a: _Piece, b: _Piece, two: Bool) -> Int32:
    var one = a.opening + a.extension * k
    if two:
        return min(one, b.opening + b.extension * k)
    return one


@always_inline
def _fill_row_band(
    i: Int,
    lo: Int,
    hi: Int,
    prev_hi: Int,
    reference: Span[UInt8, _],
    query: Span[UInt8, _],
    oc: _OrderedCosts,
    h: MutPointer[Int32, _],
    e1: MutPointer[Int32, _],
    e2: MutPointer[Int32, _],
    codes: MutPointer[UInt8, _],
    row_offset: Int,
):
    """Fill row `i` across columns `lo ..= hi` with Gotoh costs and KSW2 code bytes."""
    # Columns new to the band hold nothing from the row above.
    for j in range(prev_hi + 1, hi + 1):
        h[unsafe_offset=j] = INF
        e1[unsafe_offset=j] = INF
        e2[unsafe_offset=j] = INF
    var diag = h[unsafe_offset=lo - 1] if lo > 0 else INF
    var left = INF
    var f1 = INF
    var f2 = INF
    var start = lo
    if lo == 0:
        diag = h[unsafe_offset=0]
        var u = h[unsafe_offset=0]
        e1[unsafe_offset=0] = min(u + oc.d1.opening + oc.d1.extension, e1[unsafe_offset=0] + oc.d1.extension)
        if oc.two:
            e2[unsafe_offset=0] = min(u + oc.d2.opening + oc.d2.extension, e2[unsafe_offset=0] + oc.d2.extension)
        h[unsafe_offset=0] = _gap(Int32(i), oc.d1, oc.d2, oc.two)
        left = h[unsafe_offset=0]
        start = 1
    var base = row_offset - lo
    var t = reference[i - 1]
    for j in range(start, hi + 1):
        var up = h[unsafe_offset=j]
        var z = diag + (Int32(0) if t == query[j - 1] else oc.x)
        var de1 = min(up + oc.d1.opening + oc.d1.extension, e1[unsafe_offset=j] + oc.d1.extension)
        f1 = min(left + oc.i1.opening + oc.i1.extension, f1 + oc.i1.extension)
        var de2 = INF
        if oc.two:
            de2 = min(up + oc.d2.opening + oc.d2.extension, e2[unsafe_offset=j] + oc.d2.extension)
            f2 = min(left + oc.i2.opening + oc.i2.extension, f2 + oc.i2.extension)
        var d = UInt8(0)
        if de1 < z:
            z = de1
            d = 1
        if f1 < z:
            z = f1
            d = 2
        if oc.two:
            if de2 < z:
                z = de2
                d = 3
            if f2 < z:
                z = f2
                d = 4
        # Whether the next cell's gap of each layer runs on from this one, strictly cheaper than opening.
        if de1 < z + oc.d1.opening:
            d |= 0x08
        if f1 < z + oc.i1.opening:
            d |= 0x10
        if oc.two:
            if de2 < z + oc.d2.opening:
                d |= 0x20
            if f2 < z + oc.i2.opening:
                d |= 0x40
        codes[unsafe_offset=base + j] = d
        diag = up
        h[unsafe_offset=j] = min(z, INF)
        e1[unsafe_offset=j] = min(de1, INF)
        e2[unsafe_offset=j] = min(de2, INF)
        left = z
    if lo > 0:
        h[unsafe_offset=lo - 1] = INF
        e1[unsafe_offset=lo - 1] = INF
        e2[unsafe_offset=lo - 1] = INF


def _walk_rows(reference: Span[UInt8, _], query: Span[UInt8, _], mut buf: TieBuffers, mut runs: List[UInt64]):
    """`ksw_backtrack` by rows from `(n, m)` into `runs`."""
    var codes = buf.codes.unsafe_ptr()
    buf.back.clear()
    var i = len(reference)
    var j = len(query)
    var state = 0
    while i > 0 and j > 0:
        var lo = buf.lo[i]
        var hi = buf.hi[i]
        var force = -1
        if j < max(lo, 1):
            force = 2
        if j > hi:
            force = 1
        var tmp = 0 if force >= 0 else Int(codes[unsafe_offset=buf.offset[i] - lo + j])
        _step_back(buf.back, reference, query, i, j, state, tmp, force)
    _finish_walk(buf.back, i, j, runs)


def _fill_and_walk_rows(
    reference: Span[UInt8, _], query: Span[UInt8, _], costs: Costs, mut buf: TieBuffers, mut runs: List[UInt64]
) -> Bool:
    """Gotoh's recurrence over every cell of the rows `buf.lo`, `buf.hi` give, with KSW2's code bytes, then KSW2's
    walk back from the last cell: the reference the swept cells are held to. Returns whether the last cell was
    reached."""
    var n = len(reference)
    var m = len(query)
    var oc = _OrderedCosts.of(costs, costs.pieces() == 2)
    buf.offset.resize(unsafe_uninit_length=n + 1)
    var total = 0
    for r in range(n + 1):
        buf.offset[r] = total
        total += buf.hi[r] - buf.lo[r] + 1
    buf.codes.resize(total, 0)
    buf.h.resize(unsafe_uninit_length=m + 2)
    buf.e1.resize(unsafe_uninit_length=m + 2)
    buf.e2.resize(unsafe_uninit_length=m + 2)
    var h = buf.h.unsafe_ptr()
    var e1 = buf.e1.unsafe_ptr()
    var e2 = buf.e2.unsafe_ptr()
    var codes = buf.codes.unsafe_ptr()
    for j in range(m + 2):
        h[unsafe_offset=j] = INF
        e1[unsafe_offset=j] = INF
        e2[unsafe_offset=j] = INF
    for j in range(buf.lo[0], buf.hi[0] + 1):
        h[unsafe_offset=j] = Int32(0) if j == 0 else _gap(Int32(j), oc.i1, oc.i2, oc.two)
    var prev_hi = buf.hi[0]
    for i in range(1, n + 1):
        var lo = buf.lo[i]
        var hi = buf.hi[i]
        _fill_row_band(i, lo, hi, prev_hi, reference, query, oc, h, e1, e2, codes, buf.offset[i])
        prev_hi = hi
    if h[unsafe_offset=m] >= INF:
        return False
    _walk_rows(reference, query, buf, runs)
    return True


@always_inline
def _fill(p: MutPointer[Int32, _], n: Int, value: Int32):
    """`n` values at `p` set to `value`, a vector at a time."""
    var k = 0
    while k + LANES <= n:
        p.unsafe_offset(k).unsafe_store(_V(value))
        k += LANES
    while k < n:
        p[unsafe_offset=k] = value
        k += 1


@always_inline
def _prepare_shaped_buffers[
    shape: Int
](reference: Span[UInt8, _], query: Span[UInt8, _], nd: Int, stride: Int, mut buf: TieBuffers):
    """Ensure and initialize scratch arrays for the anti-diagonal sweep."""
    var n = len(reference)
    var m = len(query)
    buf.ilo.resize(unsafe_uninit_length=nd)
    buf.ihi.resize(unsafe_uninit_length=nd)
    buf.vstart.resize(unsafe_uninit_length=nd)
    buf.coff.resize(unsafe_uninit_length=nd + 1)
    if len(buf.codes) < 1 << 16:
        buf.codes.resize(1 << 16, 0)
    # Three anti-diagonals of H, two of each gap layer, offset by `LANES` so `i - 1` reads at `i = 0`; outside
    # the stretch each last wrote, every one holds no finite cost.
    buf.hd.resize(unsafe_uninit_length=3 * stride)
    _fill(buf.hd.unsafe_ptr(), 3 * stride, INF)
    comptime if shape > 0:
        buf.gl.resize(unsafe_uninit_length=8 * stride)
        _fill(buf.gl.unsafe_ptr(), 8 * stride, INF)
    # The letters: the reference by `i - 1`, the query reversed so `query[d - i - 1]` runs forward with `i`.
    buf.rpad.resize(n + 3 * LANES, 0)
    buf.qpad.resize(m + 3 * LANES, 0)
    var rw = buf.rpad.unsafe_ptr()
    var qw = buf.qpad.unsafe_ptr()
    for k in range(n):
        rw[unsafe_offset=LANES + k] = reference[k]
    for k in range(m):
        qw[unsafe_offset=LANES + k] = query[m - 1 - k]
    # Letters past an end differ from any real one, so they never pair as a match.
    for k in range(LANES):
        rw[unsafe_offset=k] = 254
        rw[unsafe_offset=LANES + n + k] = 254
        qw[unsafe_offset=k] = 255
        qw[unsafe_offset=LANES + m + k] = 255


@always_inline
def _diag_window(
    d: Int,
    n: Int,
    m: Int,
    low: Int,
    high: Int,
    lo1: Int,
    hi1: Int,
    lo2: Int,
    hi2: Int,
    oc: _OrderedCosts,
    del_least: Int32,
    ins_least: Int32,
    bound: Int32,
) -> _DiagWindow:
    """Rows to sweep on anti-diagonal `d` and whether its top/side edge cells stay live within `bound`."""
    # Next to a cell either anti-diagonal before kept, and an edge cell that may lie on an alignment of least cost;
    # inside the matrix and the caller's diagonals (`2 i - d`).
    var clo = Int.max
    var chi = -1
    if lo1 <= hi1:
        clo = min(clo, lo1)
        chi = max(chi, hi1 + 1)
    if lo2 <= hi2:
        clo = min(clo, lo2 + 1)
        chi = max(chi, hi2 + 1)
    var top_cost = Int32(0) if d == 0 else _gap(Int32(min(d, m)), oc.i1, oc.i2, oc.two)
    var top_live = d <= m and top_cost + _least_left(n - m + d, del_least, ins_least) <= bound
    var side_cost = _gap(Int32(min(d, n)), oc.d1, oc.d2, oc.two)
    var side_live = d > 0 and d <= n and side_cost + _least_left(n - m - d, del_least, ins_least) <= bound
    if top_live:
        clo = 0
        chi = max(chi, 0)
    if side_live:
        clo = min(clo, d)
        chi = d
    clo = max(clo, max(0, d - m), -((-(d + low)) // 2))
    chi = min(chi, min(n, d), (d + high) // 2)
    return _DiagWindow(clo, chi, top_live, top_cost, side_live, side_cost)


@always_inline
def _sweep_diagonal_cells[
    shape: Int
](
    d: Int,
    n: Int,
    m: Int,
    vs: Int,
    clo: Int,
    chi: Int,
    hs: Int,
    gs: Int,
    ps: Int,
    stride: Int,
    v: _ShapedVecs,
    hp: MutPointer[Int32, _],
    gp: MutPointer[Int32, _],
    rp: MutPointer[UInt8, _],
    qp: MutPointer[UInt8, _],
    cp: MutPointer[UInt8, _],
) -> Tuple[Int, Int, Int]:
    """Vectorized sweep across interior cells `clo ..= chi` of anti-diagonal `d`; returns `(at, nlo, nhi)`."""
    var h0 = hp.unsafe_offset(hs * stride + LANES)
    var h1 = hp.unsafe_offset(((d + 2) % 3) * stride + LANES)
    var h2 = hp.unsafe_offset(((d + 1) % 3) * stride + LANES)
    var e1c = gp.unsafe_offset((gs + 0) * stride + LANES)
    var e2c = gp.unsafe_offset((gs + 1) * stride + LANES)
    var f1c = gp.unsafe_offset((gs + 2) * stride + LANES)
    var f2c = gp.unsafe_offset((gs + 3) * stride + LANES)
    var e1p = gp.unsafe_offset((ps + 0) * stride + LANES)
    var e2p = gp.unsafe_offset((ps + 1) * stride + LANES)
    var f1p = gp.unsafe_offset((ps + 2) * stride + LANES)
    var f2p = gp.unsafe_offset((ps + 3) * stride + LANES)
    var at = vs
    var first = _V(Int32(max(clo, 1)))
    var last = _V(Int32(min(chi, d - 1)))
    var left_of = _V(Int32(n - m + d))
    var live_lo = _V(Int32.max)
    var live_hi = _V(-1)
    while at <= chi:
        var iv = _V(Int32(at)) + v.lane
        var inside = iv.ge(first) & iv.le(last)
        var diag = h2.unsafe_offset(at - 1).unsafe_load[width=LANES]()
        var up = h1.unsafe_offset(at - 1).unsafe_load[width=LANES]()
        var left = h1.unsafe_offset(at).unsafe_load[width=LANES]()
        var rl = rp.unsafe_offset(LANES + at - 1).unsafe_load[width=LANES]()
        var ql = qp.unsafe_offset(LANES + m - d + at).unsafe_load[width=LANES]()
        var z = diag + rl.eq(ql).select(v.zero, v.xv)
        var de1: _V
        var f1: _V
        comptime if shape == 0:
            de1 = up + v.d1e
            f1 = left + v.i1e
        else:
            de1 = min(up + v.d1oe, e1p.unsafe_offset(at - 1).unsafe_load[width=LANES]() + v.d1e)
            f1 = min(left + v.i1oe, f1p.unsafe_offset(at).unsafe_load[width=LANES]() + v.i1e)
        var dcode = _B(0)
        var t1 = de1.lt(z)
        z = t1.select(de1, z)
        dcode = t1.select(_B(1), dcode)
        var t2 = f1.lt(z)
        z = t2.select(f1, z)
        dcode = t2.select(_B(2), dcode)
        var de2 = v.inf
        var f2 = v.inf
        comptime if shape == 2:
            de2 = min(up + v.d2oe, e2p.unsafe_offset(at - 1).unsafe_load[width=LANES]() + v.d2e)
            f2 = min(left + v.i2oe, f2p.unsafe_offset(at).unsafe_load[width=LANES]() + v.i2e)
            var t3 = de2.lt(z)
            z = t3.select(de2, z)
            dcode = t3.select(_B(3), dcode)
            var t4 = f2.lt(z)
            z = t4.select(f2, z)
            dcode = t4.select(_B(4), dcode)
        # Whether the next cell's gap of each layer runs on from this one, strictly cheaper than opening.
        comptime if shape > 0:
            dcode = dcode | de1.lt(z + v.d1o).select(_B(0x08), _B(0))
            dcode = dcode | f1.lt(z + v.i1o).select(_B(0x10), _B(0))
        comptime if shape == 2:
            dcode = dcode | de2.lt(z + v.d2o).select(_B(0x20), _B(0))
            dcode = dcode | f2.lt(z + v.i2o).select(_B(0x40), _B(0))
        # A cell is kept while its least layer, H, and the least its letters left can cost fit the bound.
        var over = left_of - iv - iv
        var least_left = (
            min(max(over, v.zero), v.longest) * v.del_least + min(max(v.zero - over, v.zero), v.longest) * v.ins_least
        )
        var any = inside & (z + least_left).le(v.ceiling)
        h0.unsafe_offset(at).unsafe_store(inside.select(min(z, v.inf), v.inf))
        comptime if shape > 0:
            e1c.unsafe_offset(at).unsafe_store(inside.select(min(de1, v.inf), v.inf))
            f1c.unsafe_offset(at).unsafe_store(inside.select(min(f1, v.inf), v.inf))
        comptime if shape == 2:
            e2c.unsafe_offset(at).unsafe_store(inside.select(min(de2, v.inf), v.inf))
            f2c.unsafe_offset(at).unsafe_store(inside.select(min(f2, v.inf), v.inf))
        live_lo = min(live_lo, any.select(iv, _V(Int32.max)))
        live_hi = max(live_hi, any.select(iv, _V(-1)))
        cp.unsafe_offset(at).unsafe_store(dcode)
        at += LANES
    return (at, Int(live_lo.reduce_min()), Int(live_hi.reduce_max()))


@always_inline
def _apply_diagonal_edges[
    shape: Int
](
    d: Int,
    hs: Int,
    gs: Int,
    stride: Int,
    win: _DiagWindow,
    oc: _OrderedCosts,
    hp: MutPointer[Int32, _],
    gp: MutPointer[Int32, _],
    mut nlo: Int,
    mut nhi: Int,
):
    """Write live row-0 (insertions alone) and column-0 (deletions alone) boundary cells."""
    var h0 = hp.unsafe_offset(hs * stride + LANES)
    var e1c = gp.unsafe_offset((gs + 0) * stride + LANES)
    var e2c = gp.unsafe_offset((gs + 1) * stride + LANES)
    var f1c = gp.unsafe_offset((gs + 2) * stride + LANES)
    var f2c = gp.unsafe_offset((gs + 3) * stride + LANES)
    if win.top_live and win.clo == 0:
        h0[unsafe_offset=0] = win.top_cost
        comptime if shape > 0:
            f1c[unsafe_offset=0] = oc.i1.opening + oc.i1.extension * Int32(d) if d > 0 else INF
        comptime if shape == 2:
            f2c[unsafe_offset=0] = oc.i2.opening + oc.i2.extension * Int32(d) if d > 0 else INF
        nlo = 0
        nhi = max(nhi, 0)
    if win.side_live and win.chi == d:
        h0[unsafe_offset=d] = win.side_cost
        comptime if shape > 0:
            e1c[unsafe_offset=d] = oc.d1.opening + oc.d1.extension * Int32(d)
        comptime if shape == 2:
            e2c[unsafe_offset=d] = oc.d2.opening + oc.d2.extension * Int32(d)
        nlo = min(nlo, d)
        nhi = d


@always_inline
def _forget_diagonal[
    shape: Int
](
    hp: MutPointer[Int32, _],
    gp: MutPointer[Int32, _],
    hs: Int,
    gs: Int,
    stride: Int,
    mut written: Array[Int, 22],
    vs: Int,
    at: Int,
):
    """Clear previously written stretches outside `[vs, at)` for anti-diagonal `d`'s slots."""
    _forget(hp.unsafe_offset(hs * stride + LANES), written, hs, vs, at)
    comptime if shape > 0:
        _forget(gp.unsafe_offset((gs + 0) * stride + LANES), written, 3 + gs + 0, vs, at)
        _forget(gp.unsafe_offset((gs + 2) * stride + LANES), written, 3 + gs + 2, vs, at)
    comptime if shape == 2:
        _forget(gp.unsafe_offset((gs + 1) * stride + LANES), written, 3 + gs + 1, vs, at)
        _forget(gp.unsafe_offset((gs + 3) * stride + LANES), written, 3 + gs + 3, vs, at)


def _walk_diagonals(
    reference: Span[UInt8, _], query: Span[UInt8, _], mut buf: TieBuffers, mut runs: List[UInt64]
) -> Bool:
    """`ksw_backtrack` by anti-diagonal from `(n, m)` into `runs`."""
    var cp = buf.codes.unsafe_ptr()
    buf.back.clear()
    var i = len(reference)
    var j = len(query)
    var state = 0
    while i > 0 and j > 0:
        var dd = i + j
        if i < buf.ilo[dd] or i > buf.ihi[dd]:
            return False
        var tmp = Int(cp[unsafe_offset=buf.coff[dd] + i - buf.vstart[dd]])
        _step_back(buf.back, reference, query, i, j, state, tmp)
    _finish_walk(buf.back, i, j, runs)
    return True


def _fill_and_walk_shaped[
    shape: Int
](
    reference: Span[UInt8, _],
    query: Span[UInt8, _],
    costs: Costs,
    bound: Int32,
    low: Int,
    high: Int,
    max_cells: Int,
    mut buf: TieBuffers,
    mut runs: List[UInt64],
) -> Bool:
    """Gotoh's recurrence with KSW2's code bytes swept by anti-diagonal, `LANES` cells at once, then KSW2's walk
    back from the last cell, for one shape of costs: `shape` 0 linear, 1 one gap piece, 2 two. Returns whether
    the last cell was reached within `bound`, and the walk with it; false too once the cells' code bytes would
    pass `max_cells`."""
    var n = len(reference)
    var m = len(query)
    var oc = _OrderedCosts.of(costs, shape == 2)
    var nd = n + m + 1
    var stride = n + 3 * LANES
    _prepare_shaped_buffers[shape](reference, query, nd, stride, buf)
    var written = Array[Int, 22](fill=0)
    var hp = buf.hd.unsafe_ptr()
    var gp = buf.gl.unsafe_ptr()
    var rp = buf.rpad.unsafe_ptr()
    var qp = buf.qpad.unsafe_ptr()
    var v = _ShapedVecs.of(oc, bound)
    var lo1 = 1
    var hi1 = 0
    var lo2 = 1
    var hi2 = 0
    var total = 0
    for d in range(nd):
        var hs = d % 3
        var gs = (d % 2) * 4
        var ps = ((d + 1) % 2) * 4
        var win = _diag_window(d, n, m, low, high, lo1, hi1, lo2, hi2, oc, v.del_least[0], v.ins_least[0], bound)
        var vs = 0
        var at = 0
        var nlo = Int.max
        var nhi = -1
        buf.coff[d] = total
        if win.clo <= win.chi:
            vs = win.clo // LANES * LANES
            var need = total + (win.chi - vs) // LANES * LANES + 2 * LANES
            if need > max_cells:
                return False
            if need > len(buf.codes):
                buf.codes.resize(max(2 * len(buf.codes), need), 0)
            var cp = buf.codes.unsafe_ptr().unsafe_offset(total - vs)
            var swept = _sweep_diagonal_cells[shape](
                d, n, m, vs, win.clo, win.chi, hs, gs, ps, stride, v, hp, gp, rp, qp, cp
            )
            at = swept[0]
            nlo = swept[1]
            nhi = swept[2]
            _apply_diagonal_edges[shape](d, hs, gs, stride, win, oc, hp, gp, nlo, nhi)
            total += at - vs
        buf.ilo[d] = win.clo
        buf.ihi[d] = win.chi
        buf.vstart[d] = vs
        _forget_diagonal[shape](hp, gp, hs, gs, stride, written, vs, at)
        lo2 = lo1
        hi2 = hi1
        lo1 = nlo if nlo <= nhi else 1
        hi1 = nhi if nlo <= nhi else 0
    buf.coff[nd] = total
    var last_d = nd - 1
    if n < buf.ilo[last_d] or n > buf.ihi[last_d] or hp[unsafe_offset=(last_d % 3) * stride + LANES + n] > bound:
        return False
    return _walk_diagonals(reference, query, buf, runs)


@always_inline
def _least_left(over: Int, del_least: Int32, ins_least: Int32) -> Int32:
    """The least the letters left can cost in any layer, `over` more of the reference's than the query's: each of
    those at the cheaper extension of its kind."""
    var k = Int32(min(abs(over), 1 << 16))
    return k * (del_least if over > 0 else ins_least)


@always_inline
def _forget(row: MutPointer[Int32, _], mut written: Array[Int, 22], slot: Int, start: Int, end: Int):
    """A row of costs that held `written`'s stretch for `slot` and now holds `start ..< end`: the rest of the
    old stretch set to no finite cost, and the new one recorded."""
    var old_start = written[2 * slot]
    var old_end = written[2 * slot + 1]
    if old_start < old_end:
        var a = min(old_end, start) if start < end else old_end
        if a > old_start:
            _fill(row.unsafe_offset(old_start), a - old_start, INF)
        if start < end and old_end > end:
            var b = max(old_start, end)
            _fill(row.unsafe_offset(b), old_end - b, INF)
    written[2 * slot] = start
    written[2 * slot + 1] = end


def _fill_and_walk(
    reference: Span[UInt8, _],
    query: Span[UInt8, _],
    costs: Costs,
    bound: Int32,
    low: Int,
    high: Int,
    max_cells: Int,
    mut buf: TieBuffers,
    mut runs: List[UInt64],
) -> Bool:
    """`_fill_and_walk_shaped` for these costs' shape."""
    if costs.pieces() == 2:
        return _fill_and_walk_shaped[2](reference, query, costs, bound, low, high, max_cells, buf, runs)
    if costs.opening == 0 and costs.deletion_opening == 0:
        return _fill_and_walk_shaped[0](reference, query, costs, bound, low, high, max_cells, buf, runs)
    return _fill_and_walk_shaped[1](reference, query, costs, bound, low, high, max_cells, buf, runs)


def _spelled(guide: Span[UInt64, _], reference: Span[UInt8, _], query: Span[UInt8, _]) -> List[UInt64]:
    """The guide's runs with `M` told into `=` and `X`."""
    var out = List[UInt64]()
    var i = 0
    var j = 0
    for run in guide:
        var letter = UInt8(run & 0xFF)
        var k = Int(run >> 8)
        if letter == _INSERTION:
            _push(out, _INSERTION, k)
            j += k
        elif letter == _DELETION:
            _push(out, _DELETION, k)
            i += k
        else:
            for x in range(k):
                _push(out, _MATCH if reference[i + x] == query[j + x] else _MISMATCH, 1)
            i += k
            j += k
    return out^


def _spans(guide: Span[UInt64, _], n: Int, m: Int) -> Bool:
    """Whether `guide` runs over exactly `n` reference letters and `m` query letters."""
    var i = 0
    var j = 0
    for run in guide:
        var letter = UInt8(run & 0xFF)
        var k = Int(run >> 8)
        if letter != _INSERTION:
            i += k
        if letter != _DELETION:
            j += k
    return i == n and j == m


def _guide_cost(guide: Span[UInt64, _], reference: Span[UInt8, _], query: Span[UInt8, _], costs: Costs) -> Int32:
    """What the path `guide` costs, as `ksw_cigar` counts costs; past what it can count, or a path that does not
    span both, no bound at all."""
    var two = costs.pieces() == 2
    var ins1 = _Piece(Int32(costs.opening), Int32(costs.extension))
    var ins2 = _Piece(Int32(costs.opening2), Int32(costs.extension2)) if two else _Piece(INF, 0)
    var del1 = _Piece(Int32(costs.deletion_opening), Int32(costs.deletion_extension))
    var del2 = _Piece(Int32(costs.deletion_opening2), Int32(costs.deletion_extension2)) if two else _Piece(INF, 0)
    var n = len(reference)
    var m = len(query)
    var total = 0
    var i = 0
    var j = 0
    for run in guide:
        var letter = UInt8(run & 0xFF)
        var k = Int(run >> 8)
        if letter == _INSERTION:
            if j + k > m:
                return INF - 1
            total += Int(_gap(Int32(k), ins1, ins2, two))
            j += k
        elif letter == _DELETION:
            if i + k > n:
                return INF - 1
            total += Int(_gap(Int32(k), del1, del2, two))
            i += k
        else:
            if i + k > n or j + k > m:
                return INF - 1
            for t in range(k):
                if reference[i + t] != query[j + t]:
                    total += costs.mismatch
            i += k
            j += k
        if total >= Int(INF - 1):
            return INF - 1
    if i != n or j != m:
        return INF - 1
    return Int32(total)


def ksw_cigar(
    reference: Span[UInt8, _],
    query: Span[UInt8, _],
    costs: Costs,
    guide: Span[UInt64, _],
    mut buf: TieBuffers,
    low: Int = -(1 << 40),
    high: Int = 1 << 40,
    by_rows: Bool = False,
    max_bytes: Int = Int.max,
) -> List[UInt64]:
    """The alignment of all of `reference` to all of `query` at least cost that KSW2's rule picks, as runs
    (`cigar.run_of`, `=` `X` `I` `D`), inside the diagonals `low ..= high` (reference letters less query letters).
    `guide`, an alignment of the two inside them as runs, bounds the cost: the cells swept are those that can lie
    on an alignment no costlier (see the module's note), so the cheaper `guide`, the fewer; an alignment of least
    cost sweeps about what a wavefront search did. With `by_rows`, every cell inside the diagonals is swept by
    rows instead, the reference the bounded sweep is held to. No alignment inside the diagonals, or cells
    whose code bytes would pass `max_bytes`: `guide` as it stands, the same cost by another rule."""
    var runs = List[UInt64]()
    var n = len(reference)
    var m = len(query)
    # The cells count costs in 32 bits below `INF`, a gap's whole run on top of a cell's: costs reduced to their
    # common factor first (the same alignments by the same rule), and a pair whose gap could still wrap, or whose
    # guide already costs past `INF`, keeps its guide, the same cost by WFA's rule.
    var reduced = reduced_costs(costs)
    if reduced.dearest_step() >= (Int(Int32.max) // 2) // (max(n, m) + 1) or (
        _guide_cost(guide, reference, query, reduced) >= INF - 1 and _spans(guide, n, m)
    ):
        return _spelled(guide, reference, query)
    if by_rows:
        if _rows_band(n, m, low, high, buf) and _fill_and_walk_rows(reference, query, reduced, buf, runs):
            return runs^
        return _spelled(guide, reference, query)
    var bound = _guide_cost(guide, reference, query, reduced)
    if _fill_and_walk(reference, query, reduced, bound, low, high, max_bytes, buf, runs):
        return runs^
    # A guide cheaper than any alignment inside the diagonals, which no true path is: every cell they hold.
    if bound < INF - 1 and _fill_and_walk(reference, query, reduced, INF - 1, low, high, max_bytes, buf, runs):
        return runs^
    return _spelled(guide, reference, query)
