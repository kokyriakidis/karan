"""
Colinear chaining of seeds as minimap2 2.28 chains them (`lchain.c`, MIT, Heng Li), ported for its results:
`mg_lchain_dp`, the dynamic programming over at most `max_iter` predecessors that minimap2 runs for reads, and
`mg_lchain_rmq`, the range-maximum chaining it runs for assemblies and for the long joins of reads, then
`mg_chain_backtrack` cutting chains from the best ends and `compact_a` laying them out by reference position.

An anchor is minimap2's `mm128_t`: `x` the strand in bit 63 and the last reference position of the match in the
low 32 bits (one reference, so no sequence id), `y` the flags in bits 40 to 43, the match's span in bits 32 to 39 and
the last query position, on the strand that matches the reference, in the low 32 bits. Keeping minimap2's packing
keeps its orders and the hashes that break its ties.

`mg_lchain_rmq` keeps its active anchors in AVL trees (`krmq.h`) ordered by query position; here a segment tree
over the same order answers the same range-minimum queries (an anchor's priority its score plus half the gap penalty
of its diagonal sum) and a tree of 64-bit words walks the same predecessors back, a few word operations a step. They
differ from the AVL tree only where two active anchors have equal priority, the same score on the same
anti-diagonal: the segment tree takes the one earlier in query order, the AVL tree one its shape picks.
"""


from std.bit import count_leading_zeros
from std.memory import bitcast, unsafe_memcpy, unsafe_memset

comptime SEED_LONG_JOIN = UInt64(1) << 40
"""Set by the alignment on an anchor that closes a gap two of minimap2's filters found joined colinear chains."""
comptime SEED_IGNORE = UInt64(1) << 41
"""Set by the alignment on an anchor inside a stretch of disagreeing gaps: the gap filling steps over it."""
comptime SEED_TANDEM = UInt64(1) << 42
"""The anchor's query minimizer repeats next to itself (a tandem seed): the gap filling never ends a piece on it."""
comptime NO_SCORE = Int32.min
"""`comput_sc`'s answer for a predecessor that cannot precede."""


@fieldwise_init
struct Packed(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    """Minimap2's `mm128_t`: an anchor's two words."""

    var x: UInt64
    var y: UInt64

    @always_inline
    def reference_end(self) -> Int32:
        """The match's last reference position, `(int32_t)x`."""
        return self.x.cast[DType.int32]()

    @always_inline
    def query_end(self) -> Int32:
        """The match's last query position on the matching strand, `(int32_t)y`."""
        return self.y.cast[DType.int32]()

    @always_inline
    def span(self) -> Int32:
        """The match's length."""
        return ((self.y >> 32) & 0xFF).cast[DType.int32]()

    @always_inline
    def reverse(self) -> Bool:
        """Whether the query's reverse complement matches."""
        return (self.x >> 63) != 0


@always_inline
def mg_log2(x: Float32) -> Float32:
    """Minimap2's fast `log2` (for `x >= 2`): the exponent's bits and a quadratic in the mantissa, so chain scores
    round as minimap2's do."""
    var bits = bitcast[DType.uint32](x)
    var log_2 = Float32(Int((bits >> 23) & 255) - 128)
    bits &= ~(UInt32(255) << 23)
    bits += UInt32(127) << 23
    var z = bitcast[DType.float32](bits)
    log_2 += (Float32(-0.34484843) * z + Float32(2.02466578)) * z - Float32(0.67487759)
    return log_2


@always_inline
def gap_penalty(dd: Int32, dg: Int32, pen_gap: Float32, pen_skip: Float32) -> Int32:
    """The chaining penalty of a gap difference `dd` over `dg` letters: linear and half a logarithm, truncated."""
    var lin_pen = pen_gap * Float32(dd) + pen_skip * Float32(dg)
    var log_pen = mg_log2(Float32(dd + 1)) if dd >= 1 else Float32(0)
    return Int32(Int(lin_pen + Float32(0.5) * log_pen))


@always_inline
def comput_sc(
    ai: Packed, aj: Packed, max_dist_x: Int32, max_dist_y: Int32, bw: Int32, pen_gap: Float32, pen_skip: Float32
) -> Int32:
    """What anchor `aj` before `ai` adds to a chain (`comput_sc` for one segment, not spliced), `NO_SCORE` where it
    cannot precede it: the smaller of `aj`'s span and the smaller gap, less the gap's penalty."""
    var dq = ai.query_end() - aj.query_end()
    if dq <= 0 or dq > max_dist_x:
        return NO_SCORE
    var dr = (ai.x - aj.x).cast[DType.int32]()
    if dr == 0 or dq > max_dist_y:
        return NO_SCORE
    var dd = abs(dr - dq)
    if dd > bw:
        return NO_SCORE
    var dg = min(dr, dq)
    var q_span = aj.span()
    var sc = min(q_span, dg)
    if dd != 0 or dg > q_span:
        sc -= gap_penalty(dd, dg, pen_gap, pen_skip)
    return sc


@always_inline
def comput_sc_simple(ai: Packed, aj: Packed, pen_gap: Float32, pen_skip: Float32) -> Tuple[Int32, Bool, Int32]:
    """`comput_sc_simple`: the score `aj` adds before `ai` with no range checks, whether the two lie on one diagonal
    with no gap (`exact`), and the gap difference (`width`)."""
    var dq = ai.query_end() - aj.query_end()
    var dr = (ai.x - aj.x).cast[DType.int32]()
    var dd = abs(dr - dq)
    var dg = min(dr, dq)
    var q_span = aj.span()
    var sc = min(q_span, dg)
    var exact = dd == 0 and dg <= q_span
    if dd != 0 or dq > q_span:
        sc -= gap_penalty(dd, dg, pen_gap, pen_skip)
    return (sc, exact, dd)


@fieldwise_init
struct ChainSet(Movable):
    """Chains as `mg_lchain_*` returns them: the anchors of every chain one after another, each chain's in reference
    order and the chains in order of their first anchor, and `u`, each chain's `score << 32 | anchors`."""

    var a: List[Packed]
    var u: List[UInt64]

    def anchors(deinit self) -> List[Packed]:
        """The anchors, the chains given up."""
        return self.a^


comptime RS_MIN_SIZE = 64
"""The `RS_MIN_SIZE` of klib: a range this short or shorter is insertion-sorted, which keeps equal keys in order."""
comptime RS_MAX_BITS = 8
"""The `RS_MAX_BITS` of klib: a byte of the key a pass."""
comptime RS_BUCKET_SIZE = 1 << RS_MAX_BITS
"""The number of buckets per radix pass (256 for 8-bit passes)."""


def _rs_insertsort(a: MutPointer[Packed, _], beg: Int, end: Int):
    """klib's `rs_insertsort` over `a[beg:end]` by `x`."""
    for i in range(beg + 1, end):
        if a[unsafe_offset=i].x < a[unsafe_offset=i - 1].x:
            var tmp = a[unsafe_offset=i]
            var j = i
            while j > beg and tmp.x < a[unsafe_offset=j - 1].x:
                a[unsafe_offset=j] = a[unsafe_offset=j - 1]
                j -= 1
            a[unsafe_offset=j] = tmp


def _rs_sort(a: MutPointer[Packed, _], beg: Int, end: Int, shift: Int):
    """klib's `rs_sort`: an in-place most-significant-digit radix sort of `a[beg:end]` by `x`, `RS_MAX_BITS` a pass
    from bit `shift` down, each bucket's elements moved by cycles of swaps, which leaves equal keys in an order
    of its own, then each bucket past `RS_MIN_SIZE` sorted on the next byte and each shorter one by insertion."""
    comptime size = RS_BUCKET_SIZE
    comptime m = UInt64(size - 1)
    var bucket_begin = Array[Int, size](fill=beg)
    var bucket_end = Array[Int, size](fill=beg)
    var shifted = UInt64(shift)
    for i in range(beg, end):
        bucket_end[Int((a[unsafe_offset=i].x >> shifted) & m)] += 1
    for k in range(1, size):
        bucket_end[k] += bucket_end[k - 1] - beg
        bucket_begin[k] = bucket_end[k - 1]
    var k = 0
    while k != size:
        if bucket_begin[k] != bucket_end[k]:
            var l = Int((a[unsafe_offset=bucket_begin[k]].x >> shifted) & m)
            if l != k:
                var tmp = a[unsafe_offset=bucket_begin[k]]
                while True:
                    var swap = tmp
                    tmp = a[unsafe_offset=bucket_begin[l]]
                    a[unsafe_offset=bucket_begin[l]] = swap
                    bucket_begin[l] += 1
                    l = Int((tmp.x >> shifted) & m)
                    if l == k:
                        break
                a[unsafe_offset=bucket_begin[k]] = tmp
                bucket_begin[k] += 1
            else:
                bucket_begin[k] += 1
        else:
            k += 1
    bucket_begin[0] = beg
    for k2 in range(1, size):
        bucket_begin[k2] = bucket_end[k2 - 1]
    if shift > 0:
        var next = shift - RS_MAX_BITS if shift > RS_MAX_BITS else 0
        for k2 in range(size):
            var count = bucket_end[k2] - bucket_begin[k2]
            if count > RS_MIN_SIZE:
                _rs_sort(a, bucket_begin[k2], bucket_end[k2], next)
            elif count > 1:
                _rs_insertsort(a, bucket_begin[k2], bucket_end[k2])


def radix_sort_128x(mut a: List[Packed]):
    """The `radix_sort_128x` of minimap2 (klib's `KRADIX_SORT_INIT(128x, mm128_t, sort_key_128x, 8)`): `a` by `x`, equal
    keys in the order minimap2 leaves them, which is not their order past `RS_MIN_SIZE` elements."""
    var at = a.unsafe_ptr()
    if len(a) <= RS_MIN_SIZE:
        _rs_insertsort(at, 0, len(a))
    else:
        _rs_sort(at, 0, len(a), 7 * RS_MAX_BITS)


def chain_backtrack_into(
    f: List[Int32],
    p: List[Int],
    mut t: List[Int32],
    min_cnt: Int,
    min_sc: Int32,
    max_drop: Int32,
    mut u: List[UInt64],
    mut v: List[Int],
    mut z: List[Packed],
):
    """`mg_chain_backtrack` writing into caller-provided buffers: chains cut from the best-scoring ends down, each
    anchor in one chain, a chain stopped where its score has fallen `max_drop` below its best (`mg_chain_bk_end`) and
    kept with `min_cnt` anchors and `min_sc`. Each chain's `score << 32 | anchors` goes into `u` and its anchors'
    indices, last first, into `v`."""
    var n = len(f)
    u.clear()
    v.clear()
    z.clear()
    for i in range(n):
        if f[i] >= min_sc:
            z.append(Packed(UInt64(Int(f[i])), UInt64(i)))
    if len(z) == 0:
        return

    radix_sort_128x(z)
    unsafe_memset(t.unsafe_ptr(), UInt8(0), n)
    for k in range(len(z) - 1, -1, -1):
        var top = Int(z[k].y)
        if t[top] != 0:
            continue
        var n_v0 = len(v)
        # mg_chain_bk_end: where the chain from z[k] should stop.
        var end_i: Int
        var max_i = top
        var max_s = Int32(0)
        var i = top
        while True:
            t[i] = 2
            i = p[i]
            end_i = i
            var s = Int32(Int(z[k].x)) if i < 0 else Int32(Int(z[k].x)) - f[i]
            if s > max_s:
                max_s = s
                max_i = i
            elif max_s - s > max_drop:
                break
            if i < 0 or t[i] != 0:
                break
        i = top
        while i >= 0 and i != end_i:
            t[i] = 0
            i = p[i]
        end_i = max_i
        i = top
        while i != end_i:
            v.append(i)
            t[i] = 1
            i = p[i]
        var sc = Int32(Int(z[k].x)) if i < 0 else Int32(Int(z[k].x)) - f[i]
        var count = len(v) - n_v0
        if sc >= min_sc and count > 0 and count >= min_cnt:
            u.append(UInt64(Int(sc)) << 32 | UInt64(count))
        else:
            v.shrink(n_v0)


def chain_backtrack(
    f: List[Int32], p: List[Int], mut t: List[Int32], min_cnt: Int, min_sc: Int32, max_drop: Int32
) -> Tuple[List[UInt64], List[Int]]:
    """`mg_chain_backtrack`: chains cut from the best-scoring ends down, each anchor in one chain, a chain stopped where
    its score has fallen `max_drop` below its best (`mg_chain_bk_end`) and kept with `min_cnt` anchors and `min_sc`.
    Each chain's `score << 32 | anchors` and its anchors' indices, last first."""
    var u = List[UInt64]()
    var v = List[Int]()
    var z = List[Packed]()
    chain_backtrack_into(f, p, t, min_cnt, min_sc, max_drop, u, v, z)
    return (u^, v^)


def compact_into(
    u: List[UInt64],
    v: List[Int],
    a: List[Packed],
    mut b: List[Packed],
    mut starts: List[Int],
    mut w: List[Packed],
    mut out_a: List[Packed],
    mut out_u: List[UInt64],
):
    """`compact_a` writing into caller-provided buffers: each chain's anchors in reference order, the chains ordered by
    their first anchor's `x` (ties in backtrack order)."""
    out_a.clear()
    out_u.clear()
    var n_u = len(u)
    var n_v = len(v)
    b.resize(unsafe_uninit_length=n_v)
    starts.resize(unsafe_uninit_length=n_u)
    var b_ptr = b.unsafe_ptr()
    var starts_ptr = starts.unsafe_ptr()
    var u_ptr = u.unsafe_ptr()
    var v_ptr = v.unsafe_ptr()
    var a_ptr = a.unsafe_ptr()
    var k = 0
    for i in range(n_u):
        var ni = Int(u_ptr[unsafe_offset=i] & 0xFFFFFFFF)
        starts_ptr[unsafe_offset=i] = k
        for j in range(ni):
            b_ptr[unsafe_offset=k + j] = a_ptr[unsafe_offset=v_ptr[unsafe_offset=k + (ni - j - 1)]]
        k += ni
    w.resize(unsafe_uninit_length=n_u)
    var w_ptr = w.unsafe_ptr()
    for i in range(n_u):
        var s = starts_ptr[unsafe_offset=i]
        w_ptr[unsafe_offset=i] = Packed(b_ptr[unsafe_offset=s].x, UInt64(s) << 32 | UInt64(i))

    radix_sort_128x(w)
    var w_sorted = w.unsafe_ptr()
    out_a.resize(unsafe_uninit_length=k)
    out_u.resize(unsafe_uninit_length=n_u)
    var out_a_ptr = out_a.unsafe_ptr()
    var out_u_ptr = out_u.unsafe_ptr()
    var out_off = 0
    for idx in range(n_u):
        var j = Int(w_sorted[unsafe_offset=idx].y & 0xFFFFFFFF)
        var uj = u_ptr[unsafe_offset=j]
        out_u_ptr[unsafe_offset=idx] = uj
        var ni = Int(uj & 0xFFFFFFFF)
        var s = starts_ptr[unsafe_offset=j]
        if ni > 0:
            unsafe_memcpy(dest=out_a_ptr.unsafe_offset(out_off), src=b_ptr.unsafe_offset(s), count=ni)
        out_off += ni


def compact(u: List[UInt64], v: List[Int], a: List[Packed]) -> ChainSet:
    """`compact_a`: each chain's anchors in reference order, the chains ordered by their first anchor's `x` (ties
    in backtrack order)."""
    var b = List[Packed]()
    var starts = List[Int]()
    var w = List[Packed]()
    var out_a = List[Packed]()
    var out_u = List[UInt64]()
    compact_into(u, v, a, b, starts, w, out_a, out_u)
    return ChainSet(out_a^, out_u^)


struct ChainSpace(Movable):
    """Reusable scratch buffers for `chain_dp_into` and `chain_rmq_into`, avoiding per-query allocations."""

    var f: List[Int32]
    var p: List[Int]
    var t: List[Int32]
    var u: List[UInt64]
    var v: List[Int]
    var z: List[Packed]
    var b: List[Packed]
    var starts: List[Int]
    var w: List[Packed]
    var order: List[Tuple[Int32, Int]]
    var leaf_of: List[Int]
    var leaf_y: List[Int32]
    var leaf_x: List[Int32]
    var leaf_span: List[Int32]
    var leaf_i: List[Int]
    var leaf_f: List[Int32]
    var leaf_p: List[Int]
    var leaf_t: List[Int32]
    var root: RangeMin
    var in_root: Presence
    var inner: Presence

    def __init__(out self):
        self.f = List[Int32]()
        self.p = List[Int]()
        self.t = List[Int32]()
        self.u = List[UInt64]()
        self.v = List[Int]()
        self.z = List[Packed]()
        self.b = List[Packed]()
        self.starts = List[Int]()
        self.w = List[Packed]()
        self.order = List[Tuple[Int32, Int]]()
        self.leaf_of = List[Int]()
        self.leaf_y = List[Int32]()
        self.leaf_x = List[Int32]()
        self.leaf_span = List[Int32]()
        self.leaf_i = List[Int]()
        self.leaf_f = List[Int32]()
        self.leaf_p = List[Int]()
        self.leaf_t = List[Int32]()
        self.root = RangeMin()
        self.in_root = Presence()
        self.inner = Presence()


def chain_dp_into(
    max_dist_x_in: Int32,
    max_dist_y_in: Int32,
    bw: Int32,
    max_skip: Int,
    max_iter: Int,
    min_cnt: Int,
    min_sc: Int32,
    pen_gap: Float32,
    pen_skip: Float32,
    a: List[Packed],
    mut space: ChainSpace,
    mut out_a: List[Packed],
    mut out_u: List[UInt64],
):
    """`mg_lchain_dp` for one segment, not spliced, reusing `space` and writing results into `out_a` and `out_u`.
    `out_a` must not alias `a`. `a` must be sorted by `x` (`radix_sort_128x`)."""
    out_a.clear()
    out_u.clear()
    var n = len(a)
    if n == 0:
        return
    var max_dist_x = max(max_dist_x_in, bw)
    var max_dist_y = max(max_dist_y_in, bw)
    var max_drop = bw
    space.f.resize(unsafe_uninit_length=n)
    space.p.resize(unsafe_uninit_length=n)
    space.t.resize(unsafe_uninit_length=n)
    unsafe_memset(space.f.unsafe_ptr(), UInt8(0), n)
    unsafe_memset(space.p.unsafe_ptr(), UInt8(0xFF), n)
    unsafe_memset(space.t.unsafe_ptr(), UInt8(0), n)
    var f_ptr = space.f.unsafe_ptr()
    var p_ptr = space.p.unsafe_ptr()
    var t_ptr = space.t.unsafe_ptr()
    var a_ptr = a.unsafe_ptr()
    var st = 0
    var max_ii = -1
    for i in range(n):
        var ai = a_ptr[unsafe_offset=i]
        var max_j = -1
        var max_f = ai.span()
        var n_skip = 0
        while st < i and (
            ai.x >> 32 != a_ptr[unsafe_offset=st].x >> 32 or ai.x > a_ptr[unsafe_offset=st].x + UInt64(Int(max_dist_x))
        ):
            st += 1
        if i - st > max_iter:
            st = i - max_iter
        var j = i - 1
        while j >= st:
            var sc = comput_sc(ai, a_ptr[unsafe_offset=j], max_dist_x, max_dist_y, bw, pen_gap, pen_skip)
            if sc == NO_SCORE:
                j -= 1
                continue
            sc += f_ptr[unsafe_offset=j]
            if sc > max_f:
                max_f = sc
                max_j = j
                if n_skip > 0:
                    n_skip -= 1
            elif t_ptr[unsafe_offset=j] == Int32(i):
                n_skip += 1
                if n_skip > max_skip:
                    break
            var pj = p_ptr[unsafe_offset=j]
            if pj >= 0:
                t_ptr[unsafe_offset=pj] = Int32(i)
            j -= 1
        var end_j = j
        if max_ii < 0 or ai.x - a_ptr[unsafe_offset=max_ii].x > UInt64(Int(max_dist_x)):
            var best = Int32.min
            max_ii = -1
            for k in range(i - 1, st - 1, -1):
                if best < f_ptr[unsafe_offset=k]:
                    best = f_ptr[unsafe_offset=k]
                    max_ii = k
        if max_ii >= 0 and max_ii < end_j:
            var tmp = comput_sc(ai, a_ptr[unsafe_offset=max_ii], max_dist_x, max_dist_y, bw, pen_gap, pen_skip)
            if tmp != NO_SCORE and max_f < tmp + f_ptr[unsafe_offset=max_ii]:
                max_f = tmp + f_ptr[unsafe_offset=max_ii]
                max_j = max_ii
        f_ptr[unsafe_offset=i] = max_f
        p_ptr[unsafe_offset=i] = max_j
        if max_ii < 0 or (
            ai.x - a_ptr[unsafe_offset=max_ii].x <= UInt64(Int(max_dist_x))
            and f_ptr[unsafe_offset=max_ii] < f_ptr[unsafe_offset=i]
        ):
            max_ii = i
    chain_backtrack_into(space.f, space.p, space.t, min_cnt, min_sc, max_drop, space.u, space.v, space.z)
    if len(space.u) == 0:
        return
    compact_into(space.u, space.v, a, space.b, space.starts, space.w, out_a, out_u)


def chain_dp(
    max_dist_x_in: Int32,
    max_dist_y_in: Int32,
    bw: Int32,
    max_skip: Int,
    max_iter: Int,
    min_cnt: Int,
    min_sc: Int32,
    pen_gap: Float32,
    pen_skip: Float32,
    a: List[Packed],
) -> ChainSet:
    """`mg_lchain_dp` for one segment, not spliced: each anchor's best predecessor among the `max_iter` before it
    within `max_dist_x` on the reference, the look stopped after `max_skip` that only rejoin a chain already reaching
    this anchor, and the best-scoring anchor in range tried as well; then the chains backtracked and compacted.
    `a` must be sorted by `x` (`radix_sort_128x`)."""
    var space = ChainSpace()
    var out_a = List[Packed]()
    var out_u = List[UInt64]()
    chain_dp_into(
        max_dist_x_in, max_dist_y_in, bw, max_skip, max_iter, min_cnt, min_sc, pen_gap, pen_skip, a, space, out_a, out_u
    )
    return ChainSet(out_a^, out_u^)


struct Presence(Movable):
    """Present leaves as a tree of 64-bit words, each bit of a word above saying whether a word below has any:
    insert, erase and the last present leaf at or before one, each a few word operations a level (four levels hold
    16 million leaves)."""

    var levels: List[List[UInt64]]
    var num_levels: Int
    var count: Int

    def __init__(out self):
        self.levels = List[List[UInt64]]()
        self.num_levels = 0
        self.count = 0

    def __init__(out self, leaves: Int):
        self.levels = List[List[UInt64]]()
        self.num_levels = 0
        self.count = 0
        self.reset(leaves)

    def reset(mut self, leaves: Int):
        """Reset all bits to absent for `leaves` leaves, reusing existing level storage."""
        self.count = 0
        var words = max((leaves + 63) >> 6, 1)
        var h = 0
        while True:
            if h < len(self.levels):
                self.levels[h].resize(unsafe_uninit_length=words)
                unsafe_memset(self.levels[h].unsafe_ptr(), UInt8(0), words)
            else:
                self.levels.append(List[UInt64](length=words, fill=0))
            h += 1
            if words == 1:
                break
            words = (words + 63) >> 6
        self.num_levels = h

    @always_inline
    def contains(self, leaf: Int) -> Bool:
        return (self.levels[0][leaf >> 6] >> UInt64(leaf & 63)) & 1 != 0

    def insert(mut self, leaf: Int):
        """`leaf` present (it must not be)."""
        self.count += 1
        var p = leaf
        for h in range(self.num_levels):
            var w = p >> 6
            var was = self.levels[h][w]
            self.levels[h][w] = was | (UInt64(1) << UInt64(p & 63))
            if was != 0:
                return
            p = w

    def erase(mut self, leaf: Int):
        """`leaf` absent (it must be present)."""
        self.count -= 1
        var p = leaf
        for h in range(self.num_levels):
            var w = p >> 6
            var now = self.levels[h][w] & ~(UInt64(1) << UInt64(p & 63))
            self.levels[h][w] = now
            if now != 0:
                return
            p = w

    def last_at_most(self, leaf: Int) -> Int:
        """The last present leaf at or before `leaf`, -1 if none."""
        var h = 0
        var p = leaf
        while True:
            if p < 0:
                return -1
            var w = p >> 6
            var word = self.levels[h][w] & (UInt64.max >> UInt64(63 - (p & 63)))
            if word != 0:
                p = (w << 6) + 63 - Int(count_leading_zeros(word))
                break
            if h + 1 == self.num_levels:
                return -1
            p = w - 1
            h += 1
        while h > 0:
            h -= 1
            p = (p << 6) + 63 - Int(count_leading_zeros(self.levels[h][p]))
        return p


struct RangeMin(Movable):
    """The least priority over any range of leaves, of those present: a segment tree, a power of two leaves, each
    node its range's least priority and the leaf holding it, the leftmost of equals. An update climbs only while it
    changes a node."""

    var size: Int
    var best: List[Float64]
    var arg: List[Int32]

    def __init__(out self):
        self.size = 0
        self.best = List[Float64]()
        self.arg = List[Int32]()

    def __init__(out self, leaves: Int):
        self.size = 0
        self.best = List[Float64]()
        self.arg = List[Int32]()
        self.reset(leaves)

    def reset(mut self, leaves: Int):
        """Reset all nodes to absent for `leaves` leaves, reusing existing storage."""
        self.size = 1
        while self.size < max(leaves, 1):
            self.size <<= 1
        var total = 2 * self.size
        self.best.resize(unsafe_uninit_length=total)
        self.arg.resize(unsafe_uninit_length=total)
        var best_ptr = self.best.unsafe_ptr()
        for i in range(total):
            best_ptr[unsafe_offset=i] = Float64.max
        unsafe_memset(self.arg.unsafe_ptr(), UInt8(0xFF), total)

    @always_inline
    def _climb(mut self, leaf: Int):
        var node = (leaf + self.size) >> 1
        while node >= 1:
            var left = 2 * node
            var right = left + 1
            var best: Float64
            var arg: Int32
            if self.best[right] < self.best[left]:
                best = self.best[right]
                arg = self.arg[right]
            else:
                best = self.best[left]
                arg = self.arg[left]
            if best == self.best[node] and arg == self.arg[node]:
                return
            self.best[node] = best
            self.arg[node] = arg
            node >>= 1

    def insert(mut self, leaf: Int, priority: Float64):
        """`leaf` present at `priority`."""
        self.best[leaf + self.size] = priority
        self.arg[leaf + self.size] = Int32(leaf)
        self._climb(leaf)

    def erase(mut self, leaf: Int):
        """`leaf` absent."""
        self.best[leaf + self.size] = Float64.max
        self.arg[leaf + self.size] = -1
        self._climb(leaf)

    def least(self, first: Int, last: Int) -> Int:
        """The present leaf of least priority in `first..last` (closed), the leftmost of equals; -1 if none."""
        if first > last:
            return -1
        var lo = first + self.size
        var hi = last + self.size + 1
        var left_best = Float64.max
        var left_arg = Int32(-1)
        var right_best = Float64.max
        var right_arg = Int32(-1)
        while lo < hi:
            if lo & 1 == 1:
                if self.best[lo] < left_best:
                    left_best = self.best[lo]
                    left_arg = self.arg[lo]
                lo += 1
            if hi & 1 == 1:
                hi -= 1
                if self.arg[hi] >= 0 and self.best[hi] <= right_best:
                    right_best = self.best[hi]
                    right_arg = self.arg[hi]
            lo >>= 1
            hi >>= 1
        if right_arg >= 0 and right_best < left_best:
            return Int(right_arg)
        return Int(left_arg)


@always_inline
def _first_after(leaf_y: List[Int32], y: Int32) -> Int:
    """The first leaf whose query position is above `y`."""
    var lo = 0
    var hi = len(leaf_y)
    var ptr = leaf_y.unsafe_ptr()
    while lo < hi:
        var mid = (lo + hi) >> 1
        if ptr[unsafe_offset=mid] <= y:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def _rmq_prepare_leaves(a: List[Packed], max_dist_inner: Int32, mut space: ChainSpace):
    """Initialize DP arrays, query-order leaf layout, and RMQ trees for `chain_rmq_into`."""
    var n = len(a)
    space.f.resize(unsafe_uninit_length=n)
    space.p.resize(unsafe_uninit_length=n)
    space.t.resize(unsafe_uninit_length=n)
    unsafe_memset(space.f.unsafe_ptr(), UInt8(0), n)
    unsafe_memset(space.p.unsafe_ptr(), UInt8(0xFF), n)
    # The trees' order: by query position, then index; leaf_of[j] is anchor j's leaf.
    space.order.resize(unsafe_uninit_length=n)
    var a_ptr = a.unsafe_ptr()
    var order_ptr = space.order.unsafe_ptr()
    for j in range(n):
        order_ptr[unsafe_offset=j] = (a_ptr[unsafe_offset=j].query_end(), j)

    sort(Span(space.order))
    # Each anchor's leaf, and in leaf order what the inner look reads: positions, span, score, the predecessor's
    # leaf and minimap2's t[] (which the backtrack clears before its own use).
    space.leaf_of.resize(unsafe_uninit_length=n)
    space.leaf_y.resize(unsafe_uninit_length=n)
    space.leaf_x.resize(unsafe_uninit_length=n)
    space.leaf_span.resize(unsafe_uninit_length=n)
    space.leaf_i.resize(unsafe_uninit_length=n)
    var leaf_of_ptr = space.leaf_of.unsafe_ptr()
    var leaf_y_ptr = space.leaf_y.unsafe_ptr()
    var leaf_x_ptr = space.leaf_x.unsafe_ptr()
    var leaf_span_ptr = space.leaf_span.unsafe_ptr()
    var leaf_i_ptr = space.leaf_i.unsafe_ptr()
    for leaf in range(n):
        var entry = order_ptr[unsafe_offset=leaf]
        var j = entry[1]
        var aj = a_ptr[unsafe_offset=j]
        leaf_of_ptr[unsafe_offset=j] = leaf
        leaf_y_ptr[unsafe_offset=leaf] = entry[0]
        leaf_x_ptr[unsafe_offset=leaf] = aj.reference_end()
        leaf_span_ptr[unsafe_offset=leaf] = aj.span()
        leaf_i_ptr[unsafe_offset=leaf] = j
    space.leaf_f.resize(unsafe_uninit_length=n)
    space.leaf_p.resize(unsafe_uninit_length=n)
    space.leaf_t.resize(unsafe_uninit_length=n)
    unsafe_memset(space.leaf_f.unsafe_ptr(), UInt8(0), n)
    unsafe_memset(space.leaf_p.unsafe_ptr(), UInt8(0xFF), n)
    unsafe_memset(space.leaf_t.unsafe_ptr(), UInt8(0), n)
    space.root.reset(n)
    space.in_root.reset(n)
    space.inner.reset(n if max_dist_inner > 0 else 0)


@always_inline
def _rmq_advance_window(
    a: List[Packed],
    i: Int,
    ai: Packed,
    max_dist: Int32,
    max_dist_inner: Int32,
    cap_rmq_size: Int,
    half_gap: Float64,
    f: List[Int32],
    leaf_of: List[Int],
    mut root: RangeMin,
    mut in_root: Presence,
    mut inner: Presence,
    mut i0: Int,
    mut st: Int,
    mut st_inner: Int,
):
    """Insert newly eligible anchors and evict expired anchors from the RMQ and inner trees."""
    var a_ptr = a.unsafe_ptr()
    var f_ptr = f.unsafe_ptr()
    var leaf_of_ptr = leaf_of.unsafe_ptr()
    if i0 < i and a_ptr[unsafe_offset=i0].x != ai.x:
        for j in range(i0, i):
            var aj = a_ptr[unsafe_offset=j]
            var priority = -(
                Float64(f_ptr[unsafe_offset=j]) + half_gap * Float64(Int(aj.reference_end()) + Int(aj.query_end()))
            )
            var lj = leaf_of_ptr[unsafe_offset=j]
            if not in_root.contains(lj):
                root.insert(lj, priority)
                in_root.insert(lj)
            if max_dist_inner > 0 and not inner.contains(lj):
                inner.insert(lj)
        i0 = i
    while st < i and (
        ai.x >> 32 != a_ptr[unsafe_offset=st].x >> 32
        or ai.x > a_ptr[unsafe_offset=st].x + UInt64(Int(max_dist))
        or in_root.count > cap_rmq_size
    ):
        var lst = leaf_of_ptr[unsafe_offset=st]
        if in_root.contains(lst):
            root.erase(lst)
            in_root.erase(lst)
        st += 1
    if max_dist_inner > 0:
        while st_inner < i and (
            ai.x >> 32 != a_ptr[unsafe_offset=st_inner].x >> 32
            or ai.x > a_ptr[unsafe_offset=st_inner].x + UInt64(Int(max_dist_inner))
            or inner.count > cap_rmq_size
        ):
            var lin = leaf_of_ptr[unsafe_offset=st_inner]
            if inner.contains(lin):
                inner.erase(lin)
            st_inner += 1


@always_inline
def _rmq_scan_inner(
    i: Int,
    ai: Packed,
    yi: Int32,
    max_dist_inner: Int32,
    bw: Int32,
    max_chn_skip: Int,
    pen_gap: Float32,
    pen_skip: Float32,
    inner: Presence,
    leaf_y: List[Int32],
    leaf_x: List[Int32],
    leaf_span: List[Int32],
    leaf_i: List[Int],
    leaf_f: List[Int32],
    leaf_p: List[Int],
    mut leaf_t: List[Int32],
    mut max_f: Int32,
    mut max_j: Int,
):
    """Scan active inner anchors nearest first in leaf order, refining `max_f` and `max_j`."""
    var leaf_y_ptr = leaf_y.unsafe_ptr()
    var leaf_x_ptr = leaf_x.unsafe_ptr()
    var leaf_span_ptr = leaf_span.unsafe_ptr()
    var leaf_i_ptr = leaf_i.unsafe_ptr()
    var leaf_f_ptr = leaf_f.unsafe_ptr()
    var leaf_p_ptr = leaf_p.unsafe_ptr()
    var leaf_t_ptr = leaf_t.unsafe_ptr()
    var n_skip = 0
    var xi = ai.reference_end()
    var leaf = inner.last_at_most(_first_after(leaf_y, yi - 1) - 1)
    while leaf >= 0:
        var yj = leaf_y_ptr[unsafe_offset=leaf]
        if yj < yi - max_dist_inner:
            break
        var dq = yi - yj
        var dr = xi - leaf_x_ptr[unsafe_offset=leaf]
        var dd = abs(dr - dq)
        if dd <= bw:
            var dg = min(dr, dq)
            var q_span = leaf_span_ptr[unsafe_offset=leaf]
            var sc = leaf_f_ptr[unsafe_offset=leaf] + min(q_span, dg)
            if sc > max_f and (dd != 0 or dq > q_span):
                sc -= gap_penalty(dd, dg, pen_gap, pen_skip)
            if sc > max_f:
                max_f = sc
                max_j = leaf_i_ptr[unsafe_offset=leaf]
                if n_skip > 0:
                    n_skip -= 1
            elif leaf_t_ptr[unsafe_offset=leaf] == Int32(i):
                n_skip += 1
                if n_skip > max_chn_skip:
                    break
            if leaf_p_ptr[unsafe_offset=leaf] >= 0:
                leaf_t_ptr[unsafe_offset=leaf_p_ptr[unsafe_offset=leaf]] = Int32(i)
        leaf = inner.last_at_most(leaf - 1)


def chain_rmq_into(
    max_dist_in: Int32,
    max_dist_inner_in: Int32,
    bw: Int32,
    max_chn_skip: Int,
    cap_rmq_size: Int,
    min_cnt: Int,
    min_sc: Int32,
    pen_gap: Float32,
    pen_skip: Float32,
    a: List[Packed],
    mut space: ChainSpace,
    mut out_a: List[Packed],
    mut out_u: List[UInt64],
):
    """`mg_lchain_rmq` reusing `space` and writing results into `out_a` and `out_u`. `out_a` must not alias `a`.
    `a` must be sorted by `x`."""
    out_a.clear()
    out_u.clear()
    var n = len(a)
    if n == 0:
        return
    var max_dist = max(max_dist_in, bw)
    var max_dist_inner = min(max(max_dist_inner_in, 0), max_dist)
    var max_drop = bw
    _rmq_prepare_leaves(a, max_dist_inner, space)
    var a_ptr = a.unsafe_ptr()
    var f_ptr = space.f.unsafe_ptr()
    var p_ptr = space.p.unsafe_ptr()
    var leaf_of_ptr = space.leaf_of.unsafe_ptr()
    var leaf_y_ptr = space.leaf_y.unsafe_ptr()
    var leaf_i_ptr = space.leaf_i.unsafe_ptr()
    var leaf_f_ptr = space.leaf_f.unsafe_ptr()
    var leaf_p_ptr = space.leaf_p.unsafe_ptr()

    var st = 0
    var st_inner = 0
    var i0 = 0
    var half_gap = 0.5 * Float64(pen_gap)
    for i in range(n):
        var ai = a_ptr[unsafe_offset=i]
        var max_j = -1
        var max_f = ai.span()
        var yi = ai.query_end()
        _rmq_advance_window(
            a,
            i,
            ai,
            max_dist,
            max_dist_inner,
            cap_rmq_size,
            half_gap,
            space.f,
            space.leaf_of,
            space.root,
            space.in_root,
            space.inner,
            i0,
            st,
            st_inner,
        )
        # The closed range (y - max_dist, INT32_MAX) .. (y, 0) of krmq's order.
        var first = _first_after(space.leaf_y, yi - max_dist)
        var last = _first_after(space.leaf_y, yi - 1) - 1
        if last + 1 < n and leaf_y_ptr[unsafe_offset=last + 1] == yi and leaf_i_ptr[unsafe_offset=last + 1] == 0:
            last += 1
        var q = space.root.least(first, last)
        if q >= 0:
            var j = leaf_i_ptr[unsafe_offset=q]
            var simple = comput_sc_simple(ai, a_ptr[unsafe_offset=j], pen_gap, pen_skip)
            var sc = f_ptr[unsafe_offset=j] + simple[0]
            if simple[2] <= bw and sc > max_f:
                max_f = sc
                max_j = j
            if not simple[1] and space.inner.count > 0 and yi > 0:
                _rmq_scan_inner(
                    i,
                    ai,
                    yi,
                    max_dist_inner,
                    bw,
                    max_chn_skip,
                    pen_gap,
                    pen_skip,
                    space.inner,
                    space.leaf_y,
                    space.leaf_x,
                    space.leaf_span,
                    space.leaf_i,
                    space.leaf_f,
                    space.leaf_p,
                    space.leaf_t,
                    max_f,
                    max_j,
                )
        f_ptr[unsafe_offset=i] = max_f
        p_ptr[unsafe_offset=i] = max_j
        var li = leaf_of_ptr[unsafe_offset=i]
        leaf_f_ptr[unsafe_offset=li] = max_f
        leaf_p_ptr[unsafe_offset=li] = leaf_of_ptr[unsafe_offset=max_j] if max_j >= 0 else -1
    chain_backtrack_into(space.f, space.p, space.t, min_cnt, min_sc, max_drop, space.u, space.v, space.z)
    if len(space.u) == 0:
        return
    compact_into(space.u, space.v, a, space.b, space.starts, space.w, out_a, out_u)


def chain_rmq(
    max_dist_in: Int32,
    max_dist_inner_in: Int32,
    bw: Int32,
    max_chn_skip: Int,
    cap_rmq_size: Int,
    min_cnt: Int,
    min_sc: Int32,
    pen_gap: Float32,
    pen_skip: Float32,
    a: List[Packed],
) -> ChainSet:
    """`mg_lchain_rmq`: each anchor's predecessor the active anchor (within `max_dist` behind on the reference, at
    most `cap_rmq_size` of them) of best score plus half the gap penalty of its diagonal sum among those up to
    `max_dist` behind on the query, then, unless that one lies on the anchor's own diagonal, the anchors up to
    `max_dist_inner` behind on the query looked at one by one, nearest first, until `max_chn_skip` only rejoin a
    chain already reaching this anchor; a gap difference above `bw` never chains. Then the chains backtracked and
    compacted. `a` must be sorted by `x`."""
    var space = ChainSpace()
    var out_a = List[Packed]()
    var out_u = List[UInt64]()
    chain_rmq_into(
        max_dist_in,
        max_dist_inner_in,
        bw,
        max_chn_skip,
        cap_rmq_size,
        min_cnt,
        min_sc,
        pen_gap,
        pen_skip,
        a,
        space,
        out_a,
        out_u,
    )
    return ChainSet(out_a^, out_u^)
