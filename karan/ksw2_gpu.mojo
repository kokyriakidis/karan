"""
KSW2's global dual-affine alignment, as `ksw2_lanes` runs it, on a GPU: the same cells, the same choice among
equal alignments and the same walk back, so for every pair the CIGAR `ksw_lanes` gives it alone in its band.

A warp aligns one pair, along its anti-diagonals: each lane holds a block of `GPU_MAX_BAND / WARP_SIZE` of the
pair's own band's diagonals (the band `-w + 1 ..= w` of target letters less query letters, as `ksw2_lanes`), each
diagonal's latest cell in registers: its best score `H`, its deletion scores `E1`, `E2` and its insertion scores
`F1`, `F2`. A cell needs the cell before it on its diagonal, the cell above (the next diagonal) and the cell to its
left (the previous one), both on the previous anti-diagonal; the cells of one anti-diagonal are independent, so a
step updates every other diagonal, a lane reading its neighbours' edge diagonals by warp shuffle. Each cell's code
byte (which source gave `H`, and which gaps go on) goes to device memory, indexed by anti-diagonal; one lane then
walks back, and only the CIGARs come home. Scores are 32-bit, clamped at `NEG` as `ksw2_lanes` clamps its 16-bit
ones, so pairs of up to `MAX_LANE_LENGTH` letters whose scores in their band `scores_fit` align identically.
"""

from std.atomic import Atomic
from std.math import ceildiv
from std.utils.numerics import neg_inf
from std.sys import is_defined, stderr

from max.gpu import WARP_SIZE, block_idx, lane_id, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import warp
from max.gpu.sync import syncwarp

from .ksw2_lanes import MAX_LANE_LENGTH, NEG, scores_fit

comptime GPU_MAX_BAND = 384
"""The most diagonals (`2 w`) a pair's band may span on the GPU; wider bands stay on the CPU. Wide bands take many
registers a lane and few warps run; on herro2's chr19 alignments 384 balanced the GPU and the CPU best (256 left the
CPU the wide bands, 512 made the GPU the slower)."""
comptime _WARPS = 4
"""Warps of a block."""
comptime PAIR_LANES = 32
"""Lanes a pair takes. 32 measured best on an RTX 2070: with 16 a lane held more diagonals (6 for a typical band of
70 to 90) and the extra registers cost more warps than the busier lanes gained."""
comptime _SLOT_CHOICES = 8
"""Diagonals a lane may hold: 2, 4, ..., 16 (even, so a lane's diagonals start even); up to 12 within
`GPU_MAX_BAND`."""
comptime CODE_BUDGET = 1 << 30
"""Bytes of codes on the GPU at once: the pairs of one `submit` run in rounds that fit it."""
comptime _SHAPE = 6
"""Each pair's numbers: target letters' offset and count, query letters' offset and count, band `w`, CIGAR offset."""


@always_inline
def _store_codes[K: Int](dest: MutPointer[UInt8, MutAnyOrigin], pending: Array[UInt8, K]):
    """A lane's `K` codes in power-of-two pieces (`K` even), each with the alignment its block has: `K`'s lowest bit."""
    comptime P = 2 if K <= 2 else (4 if K <= 4 else (8 if K <= 8 else 16))
    comptime align = K & -K
    var v = SIMD[DType.uint8, P](0)
    comptime for s in range(K):
        v[s] = pending[s]
    comptime at8 = K & 16
    comptime at4 = at8 + (K & 8)
    comptime at2 = at4 + (K & 4)
    comptime if (K & 16) != 0:
        dest.unsafe_store[alignment=align](v.slice[16 if P >= 16 else 2, offset=0]())
    comptime if (K & 8) != 0:
        dest.unsafe_offset(at8).unsafe_store[alignment=align](v.slice[8 if P >= 8 else 2, offset=at8]())
    comptime if (K & 4) != 0:
        dest.unsafe_offset(at4).unsafe_store[alignment=align](v.slice[4 if P >= 4 else 2, offset=at4]())
    comptime if (K & 2) != 0:
        dest.unsafe_offset(at2).unsafe_store[alignment=align](v.slice[2, offset=at2]())


@always_inline
def _int_cell_update(
    tc: UInt8,
    qc: UInt8,
    h_cur: Int32,
    up_h: Int32,
    up_e1: Int32,
    up_e2: Int32,
    left_h: Int32,
    left_f1: Int32,
    left_f2: Int32,
    a: Int32,
    b: Int32,
    ambi: Int32,
    q: Int32,
    e: Int32,
    q2: Int32,
    e2: Int32,
    qe: Int32,
    qe2: Int32,
    neg: Int32,
) -> Tuple[Int32, Int32, Int32, Int32, Int32, UInt8]:
    """One cell's dual-affine recurrence and traceback code byte in 32-bit scores."""
    var sc = a if tc == qc else -b
    if tc == 4 or qc == 4:
        sc = -ambi
    var z = h_cur + sc
    var de1 = max(max(up_h - qe, up_e1 - e), neg)
    var de2 = max(max(up_h - qe2, up_e2 - e2), neg)
    var df1 = max(max(left_h - qe, left_f1 - e), neg)
    var df2 = max(max(left_h - qe2, left_f2 - e2), neg)
    var c = UInt8(0)
    if de1 > z:
        c = 1
    z = max(z, de1)
    if df1 > z:
        c = 2
    z = max(z, df1)
    if de2 > z:
        c = 3
    z = max(z, de2)
    if df2 > z:
        c = 4
    z = max(z, df2)
    # Whether the next cell's gap of each layer continues this one.
    if de1 > z - q:
        c |= 0x08
    if df1 > z - q:
        c |= 0x10
    if de2 > z - q2:
        c |= 0x20
    if df2 > z - q2:
        c |= 0x40
    return (z, de1, de2, df1, df2, c)


@always_inline
def _int_step[
    K: Int
](
    r: Int,
    lane: Int,
    base: Int,
    n: Int,
    m: Int,
    w: Int,
    stride: Int,
    target: ImmPointer[UInt8, MutAnyOrigin],
    query: ImmPointer[UInt8, MutAnyOrigin],
    code: MutPointer[UInt8, MutAnyOrigin],
    mut h: Array[Int32, K],
    mut e1: Array[Int32, K],
    mut e2v: Array[Int32, K],
    mut f1: Array[Int32, K],
    mut f2: Array[Int32, K],
    mut pending: Array[UInt8, K],
    a: Int32,
    b: Int32,
    ambi: Int32,
    q: Int32,
    e: Int32,
    q2: Int32,
    e2: Int32,
    qe: Int32,
    qe2: Int32,
    neg: Int32,
):
    """Updates one anti-diagonal `r` across all lanes of the warp and stores completed odd rows of codes."""
    # The edge diagonals of the lanes either side, from the previous anti-diagonal.
    var one: UInt32 = 1
    var next_h = warp.shuffle_down(h[0], one)
    var next_e1 = warp.shuffle_down(e1[0], one)
    var next_e2 = warp.shuffle_down(e2v[0], one)
    var prev_h = warp.shuffle_up(h[K - 1], one)
    var prev_f1 = warp.shuffle_up(f1[K - 1], one)
    var prev_f2 = warp.shuffle_up(f2[K - 1], one)
    if lane == PAIR_LANES - 1:
        next_h = neg
        next_e1 = neg
        next_e2 = neg
    if lane == 0:
        prev_h = neg
        prev_f1 = neg
        prev_f2 = neg
    var parity = (r + w) & 1
    comptime for s in range(K):
        if (s & 1) == parity:
            var t = base + s
            var d = t - w
            var i = (r - d) >> 1
            var j = r - i
            if t < 2 * w and i >= 1 and i <= n and j >= 1 and j <= m:
                var up_h = h[s + 1] if s + 1 < K else next_h
                var up_e1 = e1[s + 1] if s + 1 < K else next_e1
                var up_e2 = e2v[s + 1] if s + 1 < K else next_e2
                var left_h = h[s - 1] if s > 0 else prev_h
                var left_f1 = f1[s - 1] if s > 0 else prev_f1
                var left_f2 = f2[s - 1] if s > 0 else prev_f2
                var z, de1, de2, df1, df2, c = _int_cell_update(
                    target[unsafe_offset=i - 1],
                    query[unsafe_offset=j - 1],
                    h[s],
                    up_h,
                    up_e1,
                    up_e2,
                    left_h,
                    left_f1,
                    left_f2,
                    a,
                    b,
                    ambi,
                    q,
                    e,
                    q2,
                    e2,
                    qe,
                    qe2,
                    neg,
                )
                pending[s] = c
                h[s] = z
                e1[s] = de1
                e2v[s] = de2
                f1[s] = df1
                f2[s] = df2
    if (r & 1) == 1 and r <= n + m + 1 and base < 2 * w:
        _store_codes[K](code.unsafe_offset((r >> 1) * stride + base), pending)


def _gpu_kernel[
    K: Int
](
    pair_ids: ImmPointer[Int32, MutAnyOrigin],
    group: Int32,
    targets: ImmPointer[UInt8, MutAnyOrigin],
    queries: ImmPointer[UInt8, MutAnyOrigin],
    shapes: ImmPointer[Int32, MutAnyOrigin],
    code_offsets: ImmPointer[Int64, MutAnyOrigin],
    codes: MutPointer[UInt8, MutAnyOrigin],
    scratch: MutPointer[UInt32, MutAnyOrigin],
    cigars: MutPointer[UInt32, MutAnyOrigin],
    cigar_places: MutPointer[Int32, MutAnyOrigin],
    used: MutPointer[Int32, MutAnyOrigin],
    a: Int32,
    b: Int32,
    ambi: Int32,
    q: Int32,
    e: Int32,
    q2: Int32,
    e2: Int32,
    room: Int32,
    capacity: Int32,
):
    """One pair a warp, `K` of its band's diagonals a lane: its cells along anti-diagonals, then its walk back by lane
    0 into `scratch`, copied to the next free place in `cigars` (`used` counts them), its place and length to
    `cigar_places` (see the module's notes). The warps take the pairs `pair_ids[0 ..< group]`."""
    comptime assert K % 2 == 0, "a lane's diagonals start even, so its active ones follow the step's parity"
    comptime V = Array[Int32, K]
    # A warp holds `WARP_SIZE / PAIR_LANES` pairs; a lane past the last pair idles but keeps step for the shuffles.
    var slot = Int(block_idx.x) * (_WARPS * WARP_SIZE // PAIR_LANES) + Int(thread_idx.x) // PAIR_LANES
    var active = slot < Int(group)
    var pair = Int(pair_ids[unsafe_offset=slot]) if active else 0
    var lane = Int(thread_idx.x) % PAIR_LANES
    var shape = shapes.unsafe_offset(pair * _SHAPE)
    var target = targets.unsafe_offset(Int(shape[unsafe_offset=0]))
    var n = Int(shape[unsafe_offset=1]) if active else 0
    var query = queries.unsafe_offset(Int(shape[unsafe_offset=2]))
    var m = Int(shape[unsafe_offset=3]) if active else 0
    var w = Int(shape[unsafe_offset=4]) if active else 1
    var code = codes.unsafe_offset(Int(code_offsets[unsafe_offset=pair]))
    # The warp steps through its longest pair's anti-diagonals, every lane in step for the shuffles.
    var steps = Int(warp.max(Int32(n + m)))
    var stride = code_stride(w, K)
    var neg = Int32(NEG)
    var qe = q + e
    var qe2 = q2 + e2
    # Each diagonal's latest cell: its boundary cell first, in row 0 or column 0.
    var h = V(fill=neg)
    var e1 = V(fill=neg)
    var e2v = V(fill=neg)
    var f1 = V(fill=neg)
    var f2 = V(fill=neg)
    var base = lane * K
    # This lane's codes of the current pair of anti-diagonals (`2 R`, `2 R + 1`: one parity of diagonals each),
    # written as one `K`-byte store once both are done.
    var pending = Array[UInt8, K](fill=0)
    comptime for s in range(K):
        var t = base + s
        if t < 2 * w:
            var d = t - w
            var gap = Int32(abs(d))
            h[s] = Int32(0) if d == 0 else -min(q + gap * e, q2 + gap * e2)
    for r in range(2, steps + 1):
        _int_step[K](
            r,
            lane,
            base,
            n,
            m,
            w,
            stride,
            target,
            query,
            code,
            h,
            e1,
            e2v,
            f1,
            f2,
            pending,
            a,
            b,
            ambi,
            q,
            e,
            q2,
            e2,
            qe,
            qe2,
            neg,
        )
    # A pair whose last anti-diagonal is even and the warp's last: its last row is not stored yet.
    if active and ((n + m) & 1) == 0 and n + m == steps and base < 2 * w:
        _store_codes[K](code.unsafe_offset(((n + m) >> 1) * stride + base), pending)
    syncwarp()
    if lane != 0 or not active:
        return
    _walk_back(
        code,
        stride,
        n,
        m,
        w,
        scratch.unsafe_offset(Int(shape[unsafe_offset=5])),
        cigars,
        cigar_places,
        used,
        pair,
        Int(room),
        Int(capacity),
    )


@always_inline
def _put[direct: Bool](runs: MutPointer[UInt32, _], count: Int, room: Int, total: Int, word: UInt32):
    """Run `count` of a walk back (they come last to first): into `runs[count]` while it has room, or, `direct`, into
    `runs[total - 1 - count]`, the CIGAR's place in order."""
    comptime if direct:
        runs[unsafe_offset=total - 1 - count] = word
    else:
        if count < room:
            runs[unsafe_offset=count] = word


@always_inline
def _walk[
    direct: Bool
](
    code: MutPointer[UInt8, MutAnyOrigin],
    stride: Int,
    n: Int,
    m: Int,
    w: Int,
    runs: MutPointer[UInt32, MutAnyOrigin],
    room: Int,
    total: Int,
) -> Int:
    """A pair's walk back from its codes, `ksw_backtrack` by rows as `ksw2_lanes` walks it, the runs merged as they
    come and stored by `_put`; gives how many runs. The run being extended stays in registers and is stored when the
    next one starts: read back from global memory, each step waited on the one before."""
    var count = 0
    var run_op = -1
    var run_length = 0

    var runs_ptr = runs.unsafe_origin_cast[MutUntrackedOrigin]()

    @always_inline
    def push(op: Int, length: Int) {mut count, mut run_op, mut run_length, imm runs_ptr, imm room, imm total}:
        if op == run_op:
            run_length += length
        else:
            if run_op >= 0:
                _put[direct](runs_ptr, count, room, total, UInt32(run_length << 4 | run_op))
                count += 1
            run_op = op
            run_length = length

    var i = n
    var j = m
    var state = 0
    while i > 0 and j > 0:
        var force_state = -1
        if j < max(1, i - w):
            force_state = 2
        if j > i + w - 1:
            force_state = 1
        var tmp = 0
        if force_state < 0:
            tmp = Int(code[unsafe_offset=((i + j) >> 1) * stride + (j - i + w)])
        if state == 0:
            state = tmp & 7
        elif ((tmp >> (state + 2)) & 1) == 0:
            state = 0
        if state == 0:
            state = tmp & 7
        if force_state >= 0:
            state = force_state
        if state == 0:
            push(0, 1)
            i -= 1
            j -= 1
        elif state == 1 or state == 3:
            push(2, 1)
            i -= 1
        else:
            push(1, 1)
            j -= 1
    if i > 0:
        push(2, i)
    if j > 0:
        push(1, j)
    if run_op >= 0:
        _put[direct](runs, count, room, total, UInt32(run_length << 4 | run_op))
        count += 1
    return count


@always_inline
def _walk_back(
    code: MutPointer[UInt8, MutAnyOrigin],
    stride: Int,
    n: Int,
    m: Int,
    w: Int,
    runs: MutPointer[UInt32, MutAnyOrigin],
    cigars: MutPointer[UInt32, MutAnyOrigin],
    cigar_places: MutPointer[Int32, MutAnyOrigin],
    used: MutPointer[Int32, MutAnyOrigin],
    pair: Int,
    room: Int,
    capacity: Int,
):
    """A pair's walk back into `runs` (up to `room` of them), then reversed into the next free place of the compact
    CIGARs (`used` counts them, `capacity` hold). A pair with more runs than `room` takes its place for all of them
    and walks back again, straight into it in order; if the compact CIGARs are full, it is marked (its count -1) for
    `collect` to launch again."""
    var count = _walk[False](code, stride, n, m, w, runs, room, 0)
    var place = Int(Atomic.fetch_add(used, Int32(count)))
    if place + count > capacity:
        cigar_places[unsafe_offset=2 * pair] = 0
        cigar_places[unsafe_offset=2 * pair + 1] = -1
        return
    if count <= room:
        for k in range(count):
            cigars[unsafe_offset=place + k] = runs[unsafe_offset=count - 1 - k]
    else:
        _ = _walk[True](code, stride, n, m, w, cigars.unsafe_offset(place), room, count)
    cigar_places[unsafe_offset=2 * pair] = Int32(place)
    cigar_places[unsafe_offset=2 * pair + 1] = Int32(count)


comptime _RECENTRE = 32
"""Anti-diagonals between the half kernel's re-centrings of its scores."""


@fieldwise_init
struct _HalfCosts(ImplicitlyCopyable, TrivialRegisterPassable):
    """Dual-affine scoring parameters cached in fp16 for `_half_kernel`."""

    var ninf: Float16
    var match_score: Float16
    var mismatch: Float16
    var wild: Float16
    var qh: Float16
    var q2h: Float16
    var eh: Float16
    var e2h: Float16
    var qe: Float16
    var qe2: Float16

    @always_inline
    def __init__(out self, a: Int32, b: Int32, ambi: Int32, q: Int32, e: Int32, q2: Int32, e2: Int32):
        self.ninf = neg_inf[DType.float16]()
        self.match_score = Float16(a)
        self.mismatch = Float16(-b)
        self.wild = Float16(-ambi)
        self.qh = Float16(q)
        self.q2h = Float16(q2)
        self.eh = Float16(e)
        self.e2h = Float16(e2)
        self.qe = Float16(q + e)
        self.qe2 = Float16(q2 + e2)


@fieldwise_init
struct _HalfState[KH: Int](ImplicitlyCopyable, TrivialRegisterPassable):
    """A lane's even and odd diagonal vectors of `H`, `E1`, `E2`, `F1`, `F2` in fp16."""

    var h_even: SIMD[DType.float16, Self.KH]
    var h_odd: SIMD[DType.float16, Self.KH]
    var e1_even: SIMD[DType.float16, Self.KH]
    var e1_odd: SIMD[DType.float16, Self.KH]
    var e2_even: SIMD[DType.float16, Self.KH]
    var e2_odd: SIMD[DType.float16, Self.KH]
    var f1_even: SIMD[DType.float16, Self.KH]
    var f1_odd: SIMD[DType.float16, Self.KH]
    var f2_even: SIMD[DType.float16, Self.KH]
    var f2_odd: SIMD[DType.float16, Self.KH]

    @always_inline
    def __init__(out self, ninf: Float16, base: Int, w: Int, q: Int32, e: Int32, q2: Int32, e2: Int32):
        comptime H = SIMD[DType.float16, Self.KH]
        self.h_even = H(ninf)
        self.h_odd = H(ninf)
        self.e1_even = H(ninf)
        self.e1_odd = H(ninf)
        self.e2_even = H(ninf)
        self.e2_odd = H(ninf)
        self.f1_even = H(ninf)
        self.f1_odd = H(ninf)
        self.f2_even = H(ninf)
        self.f2_odd = H(ninf)
        comptime for k in range(Self.KH):
            comptime for p in range(2):
                var t = base + 2 * k + p
                if t < 2 * w:
                    var d = t - w
                    var gap = Int32(abs(d))
                    var value = Float16(0) if d == 0 else Float16(-min(q + gap * e, q2 + gap * e2))
                    if p == 0:
                        self.h_even[k] = value
                    else:
                        self.h_odd[k] = value


@always_inline
def _half_neighbors[
    KH: Int
](
    state: _HalfState[KH],
    parity: Int,
    lane: Int,
    ninf: Float16,
    mut up_h: SIMD[DType.float16, KH],
    mut up_e1: SIMD[DType.float16, KH],
    mut up_e2: SIMD[DType.float16, KH],
    mut left_h: SIMD[DType.float16, KH],
    mut left_f1: SIMD[DType.float16, KH],
    mut left_f2: SIMD[DType.float16, KH],
    mut diag: SIMD[DType.float16, KH],
):
    """Gathers the previous anti-diagonal's upper, left, and diagonal neighbors via warp shuffles."""
    var one: UInt32 = 1
    if parity == 0:
        var from_h = warp.shuffle_up(state.h_odd[KH - 1], one)
        var from_f1 = warp.shuffle_up(state.f1_odd[KH - 1], one)
        var from_f2 = warp.shuffle_up(state.f2_odd[KH - 1], one)
        if lane == 0:
            from_h = ninf
            from_f1 = ninf
            from_f2 = ninf
        up_h = state.h_odd
        up_e1 = state.e1_odd
        up_e2 = state.e2_odd
        left_h = state.h_odd.shift_right[1]()
        left_f1 = state.f1_odd.shift_right[1]()
        left_f2 = state.f2_odd.shift_right[1]()
        left_h[0] = from_h
        left_f1[0] = from_f1
        left_f2[0] = from_f2
        diag = state.h_even
    else:
        var from_h = warp.shuffle_down(state.h_even[0], one)
        var from_e1 = warp.shuffle_down(state.e1_even[0], one)
        var from_e2 = warp.shuffle_down(state.e2_even[0], one)
        if lane == PAIR_LANES - 1:
            from_h = ninf
            from_e1 = ninf
            from_e2 = ninf
        up_h = state.h_even.shift_left[1]()
        up_e1 = state.e1_even.shift_left[1]()
        up_e2 = state.e2_even.shift_left[1]()
        up_h[KH - 1] = from_h
        up_e1[KH - 1] = from_e1
        up_e2[KH - 1] = from_e2
        left_h = state.h_even
        left_f1 = state.f1_even
        left_f2 = state.f2_even
        diag = state.h_odd


@always_inline
def _half_recentre[
    KH: Int
](mut state: _HalfState[KH], valid: SIMD[DType.bool, KH], z: SIMD[DType.float16, KH], ninf: Float16):
    """Shifts the warp's highest score of this step's cells to zero; minus infinity stays minus infinity.
    (Diagonals past the matrix keep stale scores, which may drift out of fp16's exact range; no cell reads them.)"""
    var top = valid.select(z, SIMD[DType.float16, KH](ninf)).reduce_max()
    var high = Int32(top) if top > Float16(-30000) else Int32(-30000)
    comptime for delta_shift in range(5):
        high = max(high, warp.shuffle_xor(high, UInt32(1 << delta_shift)))
    if high != 0 and high != -30000:
        var shift = SIMD[DType.float16, KH](Float16(high))
        state.h_even -= shift
        state.h_odd -= shift
        state.e1_even -= shift
        state.e1_odd -= shift
        state.e2_even -= shift
        state.e2_odd -= shift
        state.f1_even -= shift
        state.f1_odd -= shift
        state.f2_even -= shift
        state.f2_odd -= shift


@always_inline
def _half_step[
    K: Int, KH: Int
](
    r: Int,
    lane: Int,
    base: Int,
    n: Int,
    m: Int,
    w: Int,
    stride: Int,
    offsets: SIMD[DType.int32, KH],
    target: ImmPointer[UInt8, MutAnyOrigin],
    query: ImmPointer[UInt8, MutAnyOrigin],
    code: MutPointer[UInt8, MutAnyOrigin],
    costs: _HalfCosts,
    mut state: _HalfState[KH],
    mut pending: Array[UInt8, K],
):
    """Computes one fp16 anti-diagonal `r`, stores completed odd code rows, and re-centres every `_RECENTRE`."""
    comptime H = SIMD[DType.float16, KH]
    comptime I = SIMD[DType.int32, KH]
    comptime U = SIMD[DType.uint8, KH]
    var parity = (r + w) & 1
    var t = I(Int32(base + parity)) + offsets
    var i = (I(Int32(r)) - (t - Int32(w))) >> 1
    var j = I(Int32(r)) - i
    var valid = t.lt(Int32(2 * w)) & i.ge(1) & i.le(Int32(n)) & j.ge(1) & j.le(Int32(m))
    var tc = U(0)
    var qc = U(0)
    comptime for k in range(KH):
        if valid[k]:
            tc[k] = target[unsafe_offset=Int(i[k]) - 1]
            qc[k] = query[unsafe_offset=Int(j[k]) - 1]
    var sc = (tc.eq(4) | qc.eq(4)).select(H(costs.wild), tc.eq(qc).select(H(costs.match_score), H(costs.mismatch)))
    var up_h = H(0)
    var up_e1 = H(0)
    var up_e2 = H(0)
    var left_h = H(0)
    var left_f1 = H(0)
    var left_f2 = H(0)
    var diag = H(0)
    _half_neighbors[KH](state, parity, lane, costs.ninf, up_h, up_e1, up_e2, left_h, left_f1, left_f2, diag)
    var z = diag + sc
    var de1 = max(up_h - costs.qe, up_e1 - costs.eh)
    var de2 = max(up_h - costs.qe2, up_e2 - costs.e2h)
    var df1 = max(left_h - costs.qe, left_f1 - costs.eh)
    var df2 = max(left_h - costs.qe2, left_f2 - costs.e2h)
    var c = de1.gt(z).select(U(1), U(0))
    z = max(z, de1)
    c = df1.gt(z).select(U(2), c)
    z = max(z, df1)
    c = de2.gt(z).select(U(3), c)
    z = max(z, de2)
    c = df2.gt(z).select(U(4), c)
    z = max(z, df2)
    c |= de1.gt(z - costs.qh).select(U(0x08), U(0))
    c |= df1.gt(z - costs.qh).select(U(0x10), U(0))
    c |= de2.gt(z - costs.q2h).select(U(0x20), U(0))
    c |= df2.gt(z - costs.q2h).select(U(0x40), U(0))
    comptime for k in range(KH):
        if parity == 0:
            pending[2 * k] = c[k]
        else:
            pending[2 * k + 1] = c[k]
    if parity == 0:
        state.h_even = valid.select(z, state.h_even)
        state.e1_even = valid.select(de1, state.e1_even)
        state.e2_even = valid.select(de2, state.e2_even)
        state.f1_even = valid.select(df1, state.f1_even)
        state.f2_even = valid.select(df2, state.f2_even)
    else:
        state.h_odd = valid.select(z, state.h_odd)
        state.e1_odd = valid.select(de1, state.e1_odd)
        state.e2_odd = valid.select(de2, state.e2_odd)
        state.f1_odd = valid.select(df1, state.f1_odd)
        state.f2_odd = valid.select(df2, state.f2_odd)
    if (r & 1) == 1 and r <= n + m + 1 and base < 2 * w:
        _store_codes[K](code.unsafe_offset((r >> 1) * stride + base), pending)
    if r % _RECENTRE == 0:
        _half_recentre[KH](state, valid, z, costs.ninf)


def _half_kernel[
    K: Int
](
    pair_ids: ImmPointer[Int32, MutAnyOrigin],
    group: Int32,
    targets: ImmPointer[UInt8, MutAnyOrigin],
    queries: ImmPointer[UInt8, MutAnyOrigin],
    shapes: ImmPointer[Int32, MutAnyOrigin],
    code_offsets: ImmPointer[Int64, MutAnyOrigin],
    codes: MutPointer[UInt8, MutAnyOrigin],
    scratch: MutPointer[UInt32, MutAnyOrigin],
    cigars: MutPointer[UInt32, MutAnyOrigin],
    cigar_places: MutPointer[Int32, MutAnyOrigin],
    used: MutPointer[Int32, MutAnyOrigin],
    a: Int32,
    b: Int32,
    ambi: Int32,
    q: Int32,
    e: Int32,
    q2: Int32,
    e2: Int32,
    room: Int32,
    capacity: Int32,
):
    """`_gpu_kernel` with its scores in fp16, two cells an instruction: a lane's diagonals as two vectors of `K / 2`,
    the even and the odd ones (a step's cells are all of one parity, so a step is one vector operation a formula), the
    scores relative to the warp's highest of a step, re-centred every `_RECENTRE` anti-diagonals. Within a band of 512
    diagonals the scores then stay within a few hundred of each other, integers fp16 holds exactly, so every sum and
    comparison, and so every code, is `_gpu_kernel`'s; minus infinity stands for its clamp at `NEG`, which no real
    score ever reaches."""
    comptime assert K % 4 == 0, "two vectors of an even width"
    comptime KH = K // 2
    var slot = Int(block_idx.x) * (_WARPS * WARP_SIZE // PAIR_LANES) + Int(thread_idx.x) // PAIR_LANES
    var active = slot < Int(group)
    var pair = Int(pair_ids[unsafe_offset=slot]) if active else 0
    var lane = Int(thread_idx.x) % PAIR_LANES
    var shape = shapes.unsafe_offset(pair * _SHAPE)
    var target = targets.unsafe_offset(Int(shape[unsafe_offset=0]))
    var n = Int(shape[unsafe_offset=1]) if active else 0
    var query = queries.unsafe_offset(Int(shape[unsafe_offset=2]))
    var m = Int(shape[unsafe_offset=3]) if active else 0
    var w = Int(shape[unsafe_offset=4]) if active else 1
    var code = codes.unsafe_offset(Int(code_offsets[unsafe_offset=pair]))
    var steps = Int(warp.max(Int32(n + m)))
    var stride = code_stride(w, K)
    var base = lane * K
    var costs = _HalfCosts(a, b, ambi, q, e, q2, e2)
    var state = _HalfState[KH](costs.ninf, base, w, q, e, q2, e2)
    var pending = Array[UInt8, K](fill=0)
    var offsets = SIMD[DType.int32, KH](0)
    comptime for k in range(KH):
        offsets[k] = Int32(2 * k)
    for r in range(2, steps + 1):
        _half_step[K, KH](r, lane, base, n, m, w, stride, offsets, target, query, code, costs, state, pending)
    if active and ((n + m) & 1) == 0 and n + m == steps and base < 2 * w:
        _store_codes[K](code.unsafe_offset(((n + m) >> 1) * stride + base), pending)
    syncwarp()
    if lane != 0 or not active:
        return
    _walk_back(
        code,
        stride,
        n,
        m,
        w,
        scratch.unsafe_offset(Int(shape[unsafe_offset=5])),
        cigars,
        cigar_places,
        used,
        pair,
        Int(room),
        Int(capacity),
    )


@always_inline
def code_stride(w: Int, slots: Int) -> Int:
    """Bytes of codes a pair of anti-diagonals takes: the band's `2 w` diagonals in whole blocks of `slots`, so each
    lane's block is one aligned store."""
    return (2 * w + slots - 1) // slots * slots


@always_inline
def _slots_for(w: Int) -> Int:
    """Diagonals a lane holds for a band `w`: the fewest even number that spans it over `PAIR_LANES` lanes."""
    var needed = (2 * w + PAIR_LANES - 1) // PAIR_LANES
    return max(2, needed + (needed & 1))


@always_inline
def _group_of(w: Int, half: Bool) -> Int:
    """A band's kernel group: diagonals a lane `2 (g + 1)` for `_gpu_kernel`, `4 << g` (4, 8, 16) for `_half_kernel`."""
    if not half:
        return _slots_for(w) // 2 - 1
    var needed = (2 * w + PAIR_LANES - 1) // PAIR_LANES
    return 0 if needed <= 4 else (1 if needed <= 8 else 2)


@always_inline
def _group_slots(g: Int, half: Bool) -> Int:
    return (4 << g) if half else 2 * (g + 1)


def gpu_fits(target_length: Int, query_length: Int, band: Int) -> Bool:
    """Whether `ksw_lanes_gpu` takes a pair: both sides within `MAX_LANE_LENGTH` and its band's `2 w` diagonals within
    `GPU_MAX_BAND`."""
    return (
        target_length <= MAX_LANE_LENGTH and query_length <= MAX_LANE_LENGTH and 1 <= band and 2 * band <= GPU_MAX_BAND
    )


def half_fits(w: Int, a: Int, b: Int, ambi: Int, q: Int, e: Int, q2: Int, e2: Int) -> Bool:
    """Whether `_half_kernel` keeps every band cell strictly inside fp16's exact integer range `[-2048, +2048]`
    between re-centrings."""
    var step = max(a, max(b, max(ambi, max(e, e2))))
    var border = min(q + w * e, q2 + w * e2)
    return border + _RECENTRE * step <= 2000 and max(q + e, q2 + e2) <= 2000


struct LanesGpu(Movable):
    """A GPU for `ksw_lanes_gpu`, its buffers kept and grown from call to call."""

    var context: DeviceContext[]
    var targets: DeviceBuffer[DType.uint8]
    var queries: DeviceBuffer[DType.uint8]
    var shapes: DeviceBuffer[DType.int32]
    var code_offsets: DeviceBuffer[DType.int64]
    var codes: DeviceBuffer[DType.uint8]
    var scratch: DeviceBuffer[DType.uint32]
    var cigars: DeviceBuffer[DType.uint32]
    var cigar_places: DeviceBuffer[DType.int32]
    var pair_ids: DeviceBuffer[DType.int32]
    var used: DeviceBuffer[DType.int32]
    var submitted: Int
    """Pairs submitted and not yet collected."""
    var host_shapes: List[Int32]
    """The submitted pairs' numbers (`_SHAPE` a pair), kept for `collect` to launch some again."""
    var host_code_offsets: List[Int64]
    var host_pair_ids: List[Int32]
    var host_targets: List[UInt8]
    var host_queries: List[UInt8]
    var scores: List[Int]
    """The submitted pairs' scores: a, b, ambi, q, e, q2, e2 (the cheaper gap piece first)."""
    var run_room: Int
    """Runs a pair's walk back may write when first launched (`RUN_ROOM`; a test may make it tiny)."""
    var code_budget: Int
    """Bytes of codes on the GPU at once (`CODE_BUDGET` by default): a submit's pairs run in rounds that fit it."""
    var half: Bool
    """Whether the cells are computed two an instruction in fp16 (`_half_kernel`), or one in 32 bits (the
    default). Both give the same CIGARs. On an RTX 2070 the fp16 kernel is slower (0.06-0.08 s against 0.05 s for
    60,000 stretches of 1 kbp): PTX 6.3, which Mojo emits for sm_75, has no fp16 `max`, so every max goes through
    fp32. On an Apple M2 it is slower too (2.0 s against 1.1 s). It may pay where fp16x2 `max` is native (sm_80
    on)."""

    def __init__(out self, gpu: Int = 0, code_budget: Int = CODE_BUDGET) raises:
        self.context = DeviceContext(device_id=gpu)
        self.code_budget = code_budget
        self.targets = self.context.enqueue_create_buffer[DType.uint8](1)
        self.queries = self.context.enqueue_create_buffer[DType.uint8](1)
        self.shapes = self.context.enqueue_create_buffer[DType.int32](1)
        self.code_offsets = self.context.enqueue_create_buffer[DType.int64](1)
        self.codes = self.context.enqueue_create_buffer[DType.uint8](1)
        self.scratch = self.context.enqueue_create_buffer[DType.uint32](1)
        self.cigars = self.context.enqueue_create_buffer[DType.uint32](1)
        self.cigar_places = self.context.enqueue_create_buffer[DType.int32](2)
        self.pair_ids = self.context.enqueue_create_buffer[DType.int32](1)
        self.used = self.context.enqueue_create_buffer[DType.int32](1)
        self.submitted = 0
        self.host_shapes = List[Int32]()
        self.host_code_offsets = List[Int64]()
        self.host_pair_ids = List[Int32]()
        self.host_targets = List[UInt8]()
        self.host_queries = List[UInt8]()
        self.scores = List[Int]()
        self.run_room = RUN_ROOM
        self.half = False


struct GpuSegment(Movable, Sized):
    """Pairs for `LanesGpu.submit`, packed by one caller thread: their target and query letters end to end and per pair
    `t_offset, n, q_offset, m, w` (offsets into this segment's letters, `w` its band, each pair `gpu_fits`)."""

    var targets: List[UInt8]
    var queries: List[UInt8]
    var shapes: List[Int32]

    def __init__(out self):
        self.targets = List[UInt8]()
        self.queries = List[UInt8]()
        self.shapes = List[Int32]()

    def add(mut self, target: ImmPointer[UInt8, _], n: Int, query: ImmPointer[UInt8, _], m: Int, band: Int) raises:
        """A pair: `n` target letters, `m` query letters, in band `band`."""
        if not gpu_fits(n, m, band):
            raise Error(t"GpuSegment: a pair of {n} x {m} in band {band} does not fit")
        self.shapes.append(Int32(len(self.targets)))
        self.shapes.append(Int32(n))
        self.shapes.append(Int32(len(self.queries)))
        self.shapes.append(Int32(m))
        self.shapes.append(Int32(band))
        self.targets.extend(Span(unsafe_ptr=target, length=n))
        self.queries.extend(Span(unsafe_ptr=query, length=m))

    def reserve(mut self, target_letters: Int, query_letters: Int, pairs: Int):
        """Room for `pairs` more pairs of these many letters in all, so `add` does not grow the segment piecemeal."""
        self.targets.reserve(len(self.targets) + target_letters)
        self.queries.reserve(len(self.queries) + query_letters)
        self.shapes.reserve(len(self.shapes) + 5 * pairs)

    def __len__(self) -> Int:
        return len(self.shapes) // 5


comptime RUN_ROOM = 256
"""Runs a pair's walk back holds before it reverses them into the compact CIGARs: a CIGAR almost always fits
(herro2's stretches take about 21), so the walk back's and the CIGARs' buffers hold this much a pair, not a run a
letter (a wave's 1.3 GB became tens of MB). A pair with more walks back a second time, straight into the compact
CIGARs, which the short ones leave mostly free; only when those are full is it launched again by `collect`."""


def submit(
    mut gpu: LanesGpu,
    segments: ImmSpan[GpuSegment, _],
    a: Int,
    b: Int,
    ambi: Int,
    q_in: Int,
    e_in: Int,
    q2_in: Int,
    e2_in: Int,
) raises:
    """Starts the pairs of `segments` on the GPU, in order, and returns: `collect` gives their CIGARs. Call it with
    nothing submitted (after a `collect`): the GPU is then idle, so the uploads, from pageable memory, do not wait.
    Raises on a pair whose scores do not fit sixteen bits in its band (`scores_fit`), which would align off it."""
    for index in range(len(segments)):
        ref shapes = segments[index].shapes
        for pair in range(len(shapes) // 5):
            var n = Int(shapes[5 * pair + 1])
            var m = Int(shapes[5 * pair + 3])
            var band = Int(shapes[5 * pair + 4])
            if not scores_fit(n, m, band, a, b, ambi, q_in, e_in, q2_in, e2_in):
                raise Error(t"submit: a pair of {n} x {m} in band {band} passes sixteen bits at these scores")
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
    gpu.scores = [a, b, ambi if ambi != 0 else e2, q, e, q2, e2]  # KSW2's: a wildcard scored zero scores -e2
    var count = 0
    var t_total = 0
    var q_total = 0
    for si in range(len(segments)):
        ref seg = segments[si]
        count += len(seg)
        t_total += len(seg.targets)
        q_total += len(seg.queries)
    gpu.submitted = count
    if count == 0:
        return
    if t_total > Int(Int32.max) or q_total > Int(Int32.max):
        raise Error("submit: combined target or query bytes pass Int32.max")
    # Stage segments into LanesGpu-owned host buffers so async H2D copies remain valid even if the caller drops
    # `segments` before `collect`, and coalesce transfers into two contiguous copies.
    gpu.host_shapes.clear()
    gpu.host_shapes.reserve(count * _SHAPE)
    gpu.host_targets.clear()
    gpu.host_targets.reserve(t_total)
    gpu.host_queries.clear()
    gpu.host_queries.reserve(q_total)
    var t_base = 0
    var q_base = 0
    for si in range(len(segments)):
        ref seg = segments[si]
        for p in range(len(seg)):
            gpu.host_shapes.append(Int32(t_base) + seg.shapes[5 * p])
            gpu.host_shapes.append(seg.shapes[5 * p + 1])
            gpu.host_shapes.append(Int32(q_base) + seg.shapes[5 * p + 2])
            gpu.host_shapes.append(seg.shapes[5 * p + 3])
            gpu.host_shapes.append(seg.shapes[5 * p + 4])
            gpu.host_shapes.append(0)
        gpu.host_targets.extend(Span(seg.targets))
        gpu.host_queries.extend(Span(seg.queries))
        t_base += len(seg.targets)
        q_base += len(seg.queries)
    gpu.host_code_offsets = List[Int64](length=count, fill=0)
    if len(gpu.targets) < t_total:
        gpu.targets = gpu.context.enqueue_create_buffer[DType.uint8](_grown(len(gpu.targets), t_total))
    if len(gpu.queries) < q_total:
        gpu.queries = gpu.context.enqueue_create_buffer[DType.uint8](_grown(len(gpu.queries), q_total))
    if len(gpu.shapes) < count * _SHAPE:
        var pairs = _grown(len(gpu.shapes) // _SHAPE, count)
        gpu.shapes = gpu.context.enqueue_create_buffer[DType.int32](pairs * _SHAPE)
        gpu.code_offsets = gpu.context.enqueue_create_buffer[DType.int64](pairs)
        gpu.cigar_places = gpu.context.enqueue_create_buffer[DType.int32](2 * pairs)
        gpu.pair_ids = gpu.context.enqueue_create_buffer[DType.int32](pairs)
    ref ctx = gpu.context
    if t_total > 0:
        ctx.enqueue_copy(gpu.targets.create_sub_buffer[DType.uint8](0, t_total), gpu.host_targets.unsafe_ptr())
    if q_total > 0:
        ctx.enqueue_copy(gpu.queries.create_sub_buffer[DType.uint8](0, q_total), gpu.host_queries.unsafe_ptr())
    var all = List[Int](capacity=count)
    for l in range(count):
        all.append(l)
    _launch(gpu, all, gpu.run_room)


def _grown(have: Int, need: Int) -> Int:
    """A buffer's new length when it must hold `need`: half as much again as it had, if that is more."""
    return max(need, have + have // 2)


def _enqueue_group[g: Int, half: Bool](ctx: DeviceContext, gpu: LanesGpu, start: Int, group: Int, room: Int) raises:
    """Launches one band-width group on `ctx` with `gpu`'s device buffers and score parameters."""
    comptime kernel = _half_kernel[4 << min(g, 2)] if half else _gpu_kernel[2 * (g + 1)]
    ctx.enqueue_function[kernel](
        gpu.pair_ids.unsafe_ptr().unsafe_offset(start).unsafe_origin_cast[MutAnyOrigin](),
        Int32(group),
        gpu.targets.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        gpu.queries.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        gpu.shapes.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        gpu.code_offsets.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        gpu.codes.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        gpu.scratch.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        gpu.cigars.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        gpu.cigar_places.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        gpu.used.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        Int32(gpu.scores[0]),
        Int32(gpu.scores[1]),
        Int32(gpu.scores[2]),
        Int32(gpu.scores[3]),
        Int32(gpu.scores[4]),
        Int32(gpu.scores[5]),
        Int32(gpu.scores[6]),
        Int32(room),
        Int32(len(gpu.cigars)),
        grid_dim=ceildiv(group, _WARPS * WARP_SIZE // PAIR_LANES),
        block_dim=_WARPS * WARP_SIZE,
    )


def _launch(mut gpu: LanesGpu, pairs: List[Int], room: Int) raises:
    """Launches the submitted pairs `pairs` (indices into what `submit` was given): their codes in rounds within the
    budget, each round's pairs by how many diagonals a lane holds, each pair's walk back with room for the less of
    `room` runs and one a letter."""
    var count = len(pairs)
    var use_half = gpu.half
    if use_half:
        var max_w = 0
        for k in range(count):
            max_w = max(max_w, Int(gpu.host_shapes[_SHAPE * pairs[k] + 4]))
        use_half = half_fits(
            max_w,
            gpu.scores[0],
            gpu.scores[1],
            gpu.scores[2],
            gpu.scores[3],
            gpu.scores[4],
            gpu.scores[5],
            gpu.scores[6],
        )
    var code_total = 0
    var code_round = 0
    var round_ends = List[Int]()
    var cigar_total = 0
    for k in range(count):
        var l = pairs[k]
        var n = Int(gpu.host_shapes[_SHAPE * l + 1])
        var m = Int(gpu.host_shapes[_SHAPE * l + 3])
        var w = Int(gpu.host_shapes[_SHAPE * l + 4])
        # Each pair's codes 16-byte aligned, for its lanes' stores of up to 16; a new round when they would pass the
        # budget, its codes from the start of the buffer again.
        var size = ((n + m) // 2 + 2) * code_stride(w, _group_slots(_group_of(w, use_half), use_half))
        code_round = (code_round + 15) // 16 * 16
        if code_round + size > gpu.code_budget and code_round > 0:
            round_ends.append(k)  # this pair starts the next round
            code_round = 0
        gpu.host_code_offsets[l] = Int64(code_round)
        code_round += size
        code_total = max(code_total, code_round)
        gpu.host_shapes[_SHAPE * l + 5] = Int32(cigar_total)
        cigar_total += min(n + m + 1, room)
    round_ends.append(count)
    # The codes at the whole budget at once (a wave's rounds fill it), the rest grown by half again: a buffer
    # replaced stays with the allocator, so growing wave by wave to each one's need would keep every size it had.
    if len(gpu.codes) < code_total:
        gpu.codes = gpu.context.enqueue_create_buffer[DType.uint8](max(code_total, gpu.code_budget))
    if len(gpu.scratch) < cigar_total:
        var words = _grown(len(gpu.scratch), cigar_total)
        gpu.scratch = gpu.context.enqueue_create_buffer[DType.uint32](words)
        gpu.cigars = gpu.context.enqueue_create_buffer[DType.uint32](words)
    comptime if is_defined["KARAN_GPU_MEM"]():
        print(
            "[karan] launch: pairs",
            count,
            "room",
            room,
            "codes MB",
            Float64(code_total) / 1e6,
            "run words",
            cigar_total,
            "held MB",
            Float64(len(gpu.targets) + len(gpu.queries) + len(gpu.codes) + 8 * len(gpu.scratch)) / 1e6,
            "GPU free MB",
            Int(gpu.context.get_memory_info()[0]) // 1000000,
            file=stderr,
        )
    # Round by round, the pairs by how many diagonals a lane holds: the fewest that span its band.
    gpu.host_pair_ids.clear()
    gpu.host_pair_ids.reserve(count)
    var group_ends = List[Int]()
    var round_start = 0
    for rnd in range(len(round_ends)):
        comptime for g in range(_SLOT_CHOICES):
            var keys = List[Int]()
            for k in range(round_start, round_ends[rnd]):
                var l = pairs[k]
                if _group_of(Int(gpu.host_shapes[_SHAPE * l + 4]), use_half) == g:
                    var steps = Int(gpu.host_shapes[_SHAPE * l + 1]) + Int(gpu.host_shapes[_SHAPE * l + 3])
                    keys.append((steps << 32) | l)
            sort(keys)
            for key in keys:
                gpu.host_pair_ids.append(Int32(key & ((1 << 32) - 1)))
            group_ends.append(len(gpu.host_pair_ids))
        round_start = round_ends[rnd]
    ref ctx = gpu.context
    ctx.enqueue_copy(gpu.shapes.create_sub_buffer[DType.int32](0, len(gpu.host_shapes)), gpu.host_shapes.unsafe_ptr())
    ctx.enqueue_copy(
        gpu.code_offsets.create_sub_buffer[DType.int64](0, len(gpu.host_code_offsets)),
        gpu.host_code_offsets.unsafe_ptr(),
    )
    ctx.enqueue_copy(gpu.pair_ids.create_sub_buffer[DType.int32](0, count), gpu.host_pair_ids.unsafe_ptr())
    ctx.enqueue_memset(gpu.used, Int32(0))
    # The rounds one after another on the stream, each reusing the codes buffer.
    var start = 0
    for rnd in range(len(round_ends)):
        comptime for g in range(_SLOT_CHOICES):
            var end = group_ends[rnd * _SLOT_CHOICES + g]
            var group = end - start
            if group > 0:
                if use_half:
                    _enqueue_group[g, True](ctx, gpu, start, group, room)
                else:
                    _enqueue_group[g, False](ctx, gpu, start, group, room)
            start = end


def collect(mut gpu: LanesGpu, mut cigars: List[List[UInt32]]) raises:
    """Waits for the pairs `submit` started and gives their CIGARs (`length << 4 | op`, `M` `I` `D`), in order. A pair
    whose CIGAR did not fit in the compact buffer is launched again, with room for all its runs, and waited for too."""
    var count = gpu.submitted
    cigars.resize(count, List[UInt32]())
    if count == 0:
        return
    var places = List[Int32](length=2 * count, fill=-2)
    var again = List[Int]()
    _gather(gpu, places, cigars, count, again)
    if len(again) > 0:
        var pairs = again.copy()
        _launch(gpu, pairs, Int(Int32.max))
        again.clear()
        _gather(gpu, places, cigars, count, again)
        if len(again) > 0:
            raise Error("ksw2_gpu: a walk back ran out of room with room for every letter")
    gpu.submitted = 0


def _gather(
    mut gpu: LanesGpu, mut places: List[Int32], mut cigars: List[List[UInt32]], count: Int, mut again: List[Int]
) raises:
    """Waits for the launched pairs and takes their CIGARs out of the compact buffer; the pairs marked out of room
    go to `again`. A pair not launched this time keeps the CIGAR it has."""
    ref ctx = gpu.context
    var total = List[Int32](length=1, fill=0)
    var fresh = List[Int32](length=2 * count, fill=-2)
    ctx.enqueue_copy(total.unsafe_ptr(), gpu.used.create_sub_buffer[DType.int32](0, 1))
    ctx.enqueue_copy(fresh.unsafe_ptr(), gpu.cigar_places.create_sub_buffer[DType.int32](0, 2 * count))
    ctx.synchronize()
    comptime if is_defined["KARAN_GPU_MEM"]():
        print("[karan] collect: pairs", count, "compact words used", Int(total[0]), "of", len(gpu.cigars), file=stderr)
    # `used` counts the places the pairs that did not fit asked for too.
    var words = max(min(Int(total[0]), len(gpu.cigars)), 1)
    var ops = List[UInt32](length=words, fill=0)
    ctx.enqueue_copy(ops.unsafe_ptr(), gpu.cigars.create_sub_buffer[DType.uint32](0, words))
    ctx.synchronize()
    for l in range(count):
        if places[2 * l + 1] >= 0 and fresh[2 * l + 1] == places[2 * l + 1] and fresh[2 * l] == places[2 * l]:
            continue
        places[2 * l] = fresh[2 * l]
        places[2 * l + 1] = fresh[2 * l + 1]
        if fresh[2 * l + 1] < 0:
            again.append(l)
            continue
        ref cigar = cigars[l]
        cigar.clear()
        var at = Int(fresh[2 * l])
        cigar.extend(Span(ops)[at : at + Int(fresh[2 * l + 1])])


def ksw_lanes_gpu(
    mut gpu: LanesGpu,
    targets: ImmSpan[ImmPointer[UInt8, ImmUntrackedOrigin], _],
    target_lengths: ImmSpan[Int, _],
    queries: ImmSpan[ImmPointer[UInt8, ImmUntrackedOrigin], _],
    query_lengths: ImmSpan[Int, _],
    bands: ImmSpan[Int, _],
    a: Int,
    b: Int,
    ambi: Int,
    q: Int,
    e: Int,
    q2: Int,
    e2: Int,
    mut cigars: List[List[UInt32]],
) raises:
    """`ksw_lanes` for any number of pairs, each in its own band (`bands`, each pair `gpu_fits`), on the GPU: pair
    `l`'s CIGAR into `cigars[l]` (`length << 4 | op`, `M` `I` `D`), the one `ksw_lanes` gives it alone in its band.
    `submit` and `collect` in one, the pairs packed here."""
    var segments = List[GpuSegment]()
    segments.append(GpuSegment())
    for l in range(len(targets)):
        segments[0].add(targets[l], target_lengths[l], queries[l], query_lengths[l], bands[l])
    submit(gpu, Span(segments), a, b, ambi, q, e, q2, e2)
    collect(gpu, cigars)
