"""
Smith-Waterman local alignment scores in SIMD lanes, one pair (or one database reference against a
query) per lane, sweeping the whole matrix a row at a time as SWIPE does (Rognes, 2011).
"""

from std.atomic import Atomic
from std.bit import count_leading_zeros
from std.math import ceildiv, gcd
from std.sys import llvm_intrinsic, simd_width_of

from .common import next_share, short_workers, spread
from .lanes import BLOCK, TABLE_ENTRIES, Texts, lanes_of, pair_has_sentinel, side_by_side
from .modes import Costs
from .substitutions import looked_up


struct LocalSpace[value: DType](Movable):
    """A worker's reusable memory for local-score lane groups: side-by-side letters and the
    current row of each DP layer, kept across groups so `local_band_scores` does not reallocate."""

    comptime Lanes = SIMD[Self.value, local_width[Self.value]()]

    var row_letters: List[UInt8]
    var column_letters: List[UInt8]
    var staging: List[UInt8]
    var members: List[Int]
    var score_row: List[Self.Lanes]
    var deletion_row: List[Self.Lanes]
    var deletion2_row: List[Self.Lanes]
    var group_has_sentinel: Bool

    def __init__(out self):
        self.row_letters = List[UInt8]()
        self.column_letters = List[UInt8]()
        self.staging = List[UInt8]()
        self.members = List[Int]()
        self.score_row = List[Self.Lanes]()
        self.deletion_row = List[Self.Lanes]()
        self.deletion2_row = List[Self.Lanes]()
        self.group_has_sentinel = False


@fieldwise_init
struct LocalCosts(ImplicitlyCopyable, TrivialRegisterPassable):
    """A local alignment's scores for the lanes: a match's and a mismatch's, and each gap piece's first
    letter's and every further letter's, a deletion's, a reference letter alone, apart from an
    insertion's; every one below zero but a match's. A table's lanes read their pairs from it, `mismatch`
    then its least entry."""

    var hit: Int
    var mismatch: Int
    var deletion_open: Int
    var deletion_extend: Int
    var insertion_open: Int
    var insertion_extend: Int
    var pieces: Int
    var deletion_open2: Int
    var deletion_extend2: Int
    var insertion_open2: Int
    var insertion_extend2: Int

    @staticmethod
    def symmetric(hit: Int, mismatch: Int, open: Int, extend: Int) -> Self:
        """One gap piece, a gap of `k` letters `open + (k - 1) extend` either way."""
        return Self(hit, mismatch, open, extend, open, extend, 1, 0, 0, 0, 0)

    @staticmethod
    def of(costs: Costs, match_score: Int) -> Self:
        """`costs` as scores, every match earning `match_score`."""
        return Self(
            match_score,
            -costs.mismatch,
            -(costs.deletion_opening + costs.deletion_extension),
            -costs.deletion_extension,
            -(costs.opening + costs.extension),
            -costs.extension,
            costs.pieces(),
            -(costs.deletion_opening2 + costs.deletion_extension2),
            -costs.deletion_extension2,
            -(costs.opening2 + costs.extension2),
            -costs.extension2,
        )

    def dearest(self) -> Int:
        """The dearest single move, a mismatch or a gap's first letter."""
        var dearest = max(-self.mismatch, max(-self.deletion_open, -self.insertion_open))
        if self.pieces == 2:
            dearest = max(dearest, max(-self.deletion_open2, -self.insertion_open2))
        return dearest

    def pads_lose(self) -> Bool:
        """Whether no move but a match earns, as padding needs: a cell past a lane's letters then scores no
        more than the cell it came from, so never more than the lane's best."""
        var losing = self.mismatch <= 0 and max(self.deletion_open, self.insertion_open) <= 0
        losing = losing and max(self.deletion_extend, self.insertion_extend) <= 0
        if self.pieces == 2:
            losing = losing and max(self.deletion_open2, self.insertion_open2) <= 0
            losing = losing and max(self.deletion_extend2, self.insertion_extend2) <= 0
        return losing

    def gcd_scale(self) -> Int:
        """Largest positive integer dividing every active cost field, or 1 if none exceeds 1."""
        var g = abs(self.hit)
        g = gcd(g, abs(self.mismatch))
        g = gcd(g, abs(self.deletion_open))
        g = gcd(g, abs(self.deletion_extend))
        g = gcd(g, abs(self.insertion_open))
        g = gcd(g, abs(self.insertion_extend))
        if self.pieces == 2:
            g = gcd(g, abs(self.deletion_open2))
            g = gcd(g, abs(self.deletion_extend2))
            g = gcd(g, abs(self.insertion_open2))
            g = gcd(g, abs(self.insertion_extend2))
        return g if g > 1 else 1

    def scaled(self, factor: Int) -> Self:
        """Returns a copy with every cost field divided by `factor`, preserving `pieces`."""
        return Self(
            self.hit // factor,
            self.mismatch // factor,
            self.deletion_open // factor,
            self.deletion_extend // factor,
            self.insertion_open // factor,
            self.insertion_extend // factor,
            self.pieces,
            self.deletion_open2 // factor,
            self.deletion_extend2 // factor,
            self.insertion_open2 // factor,
            self.insertion_extend2 // factor,
        )


def _snapshot_settled(pairs: Int, settled: MutPointer[Bool, _]) -> List[Bool]:
    """Copies the current `settled` flags for `0..pairs` before running scaled stages."""
    var snap = List[Bool](unsafe_uninit_length=pairs)
    var ptr = snap.unsafe_ptr()
    for i in range(pairs):
        ptr[unsafe_offset=i] = settled[unsafe_offset=i]
    return snap^


def _scale_newly_settled(
    pairs: Int,
    scale: Int,
    before: List[Bool],
    scores_out: MutPointer[Int32, _],
    settled: MutPointer[Bool, _],
) -> Int:
    """Multiplies `scores_out` by `scale` for pairs settled after `before`; unsettles any Int32 overflow."""
    var factor = Int64(scale)
    var before_ptr = before.unsafe_ptr()
    var unsettled_back = 0
    for i in range(pairs):
        if settled[unsafe_offset=i] and not before_ptr[unsafe_offset=i]:
            var unscaled = Int64(scores_out[unsafe_offset=i]) * factor
            if unscaled <= Int64(Int32.max):
                scores_out[unsafe_offset=i] = Int32(unscaled)
            else:
                settled[unsafe_offset=i] = False
                unsettled_back += 1
    return unsettled_back


def _try_scale_known_scores(
    pairs: Int,
    scale: Int,
    settled: MutPointer[Bool, _],
    known_ptr: Pointer[Int32, ImmUntrackedOrigin],
) -> Tuple[Bool, List[Int32]]:
    """If every unsettled positive `known_scores` entry divides by `scale`, returns `(True, scaled_copy)`."""
    var factor = Int32(scale)
    for i in range(pairs):
        if not settled[unsafe_offset=i]:
            var k = known_ptr[unsafe_offset=i]
            if k > 0 and k % factor != 0:
                return (False, List[Int32]())
    var scaled_known = List[Int32](unsafe_uninit_length=pairs)
    var out_ptr = scaled_known.unsafe_ptr()
    for i in range(pairs):
        if not settled[unsafe_offset=i]:
            var k = known_ptr[unsafe_offset=i]
            out_ptr[unsafe_offset=i] = k // factor if k > 0 else k
        else:
            out_ptr[unsafe_offset=i] = 0
    return (True, scaled_known^)


def lane_local_scores[
    R: Texts, Q: Texts
](
    pairs: Int,
    references: R,
    queries: Q,
    costs: LocalCosts,
    pads: Tuple[UInt8, UInt8],
    workers: Int,
    scores_out: MutPointer[Int32, _],
    settled: MutPointer[Bool, _],
    letters: Int = 0,
    table: SIMD[DType.uint8, TABLE_ENTRIES] = SIMD[DType.uint8, TABLE_ENTRIES](0),
) -> Int:
    """Every pair `settled` does not mark, its best local alignment's score into `scores_out` and `settled`
    set, many pairs at once, a pair a lane, both sequences swept whole, as Smith and Waterman's recurrence
    with Gotoh's gaps runs, as SWIPE scores a database (Rognes, 2011): first in unsigned saturating 8 bits
    when eligible (falling through early if group 0 mostly saturates), then in 16 bits, then the rest in 32.
    The pairs settled are counted.

    A lane past its own letters reads `pads`, a byte for the references and one for the queries that
    match no letter and not each other, so a cell past them scores no more than the cell it came from and
    never beats the lane's best; which needs no move but a match to earn. Otherwise every pair is left.

    With `letters`, the sequences are an alphabet's codes and each pair scores `table`'s signed byte at
    `a letters + b`, `costs.mismatch` its least; a pad is then any code past the alphabet, and scores
    that."""
    if not costs.pads_lose() or pairs == 0:
        return 0
    var scale = costs.gcd_scale() if letters == 0 else 1
    var run_costs = costs.scaled(scale) if scale > 1 else costs
    var before = _snapshot_settled(pairs, settled) if scale > 1 else List[Bool]()
    var byte_settled = 0
    var all_settled = False
    if _u8_eligible(run_costs, letters):
        byte_settled, all_settled = _local_stage_u8(
            pairs, references, queries, run_costs, pads, workers, scores_out, settled
        )
    var settled_total = byte_settled
    if not all_settled:
        var narrow = local_stage[R, Q, DType.int16](
            pairs, references, queries, run_costs, pads, workers, scores_out, settled, letters, table
        )
        var wide = local_stage[R, Q, DType.int32](
            pairs, references, queries, run_costs, pads, workers, scores_out, settled, letters, table
        )
        settled_total += narrow + wide
    if scale > 1:
        settled_total -= _scale_newly_settled(pairs, scale, before, scores_out, settled)
    return settled_total


def local_width[value: DType]() -> Int:
    """A local score's lanes a group: at least 32 in unsigned 8 bits (64 on AVX-512), 32 in 16 bits, and
    16 in 32, several registers' worth where the CPU's are narrower: on NEON, 32 lanes of `uint8` avoid the
    register spills of 64 lanes and expose finer group granularity while keeping 32 in 16 bits and 16 in 32."""
    comptime if value == DType.uint8:
        return max(32, simd_width_of[DType.uint8]())
    return max(lanes_of[value](), 32 if value == DType.int16 else 16)


@always_inline
def _uadd_sat[width: Int](left: SIMD[DType.uint8, width], right: SIMD[DType.uint8, width]) -> SIMD[DType.uint8, width]:
    return llvm_intrinsic["llvm.uadd.sat", SIMD[DType.uint8, width]](left, right)


@always_inline
def _usub_sat[width: Int](left: SIMD[DType.uint8, width], right: SIMD[DType.uint8, width]) -> SIMD[DType.uint8, width]:
    return llvm_intrinsic["llvm.usub.sat", SIMD[DType.uint8, width]](left, right)


def _u8_eligible(costs: LocalCosts, letters: Int) -> Bool:
    """Whether `costs` fit unsigned 8-bit saturating SWIPE: uniform scoring, hit in [1, 127], and all
    mismatch and gap open/extend magnitudes in [0, 255]."""
    if letters != 0:
        return False
    if costs.hit < 1 or costs.hit > 127:
        return False
    if costs.mismatch > 0 or -costs.mismatch > 255:
        return False
    if costs.deletion_open > 0 or -costs.deletion_open > 255:
        return False
    if costs.deletion_extend > 0 or -costs.deletion_extend > 255:
        return False
    if costs.insertion_open > 0 or -costs.insertion_open > 255:
        return False
    if costs.insertion_extend > 0 or -costs.insertion_extend > 255:
        return False
    if costs.pieces == 2:
        if costs.deletion_open2 > 0 or -costs.deletion_open2 > 255:
            return False
        if costs.deletion_extend2 > 0 or -costs.deletion_extend2 > 255:
            return False
        if costs.insertion_open2 > 0 or -costs.insertion_open2 > 255:
            return False
        if costs.insertion_extend2 > 0 or -costs.insertion_extend2 > 255:
            return False
    return True


def _order_local_pairs[R: Texts](references: R, eligible: List[Int], workers: Int) -> List[Int]:
    """Order `eligible` longest reference first so similar row lengths pack into the same SIMD groups
    and the heaviest groups run first."""
    comptime LOCAL_ORDER_PAIRS_PER_WORKER = 32_768
    var held_pairs = len(eligible)
    var order = List[Int](capacity=held_pairs)
    if held_pairs > 2048 and workers > 1:
        comptime CLASSES = 8 * 62
        var stretches = max(min(short_workers(workers), held_pairs // LOCAL_ORDER_PAIRS_PER_WORKER), 1)
        var classes = List[Int](unsafe_uninit_length=held_pairs)
        order.resize(unsafe_uninit_length=held_pairs)
        var starts = List[Int](length=stretches * CLASSES, fill=0)
        var eligible_ptr = eligible.unsafe_ptr()
        var class_ptr = classes.unsafe_ptr()
        var order_out_ptr = order.unsafe_ptr()
        var start_ptr = starts.unsafe_ptr()

        def count_rows(
            stretch: Int,
        ) {imm references, imm held_pairs, imm stretches, imm eligible_ptr, imm class_ptr, imm start_ptr}:
            var counts = start_ptr.unsafe_offset(stretch * CLASSES)
            for slot in range(held_pairs * stretch // stretches, held_pairs * (stretch + 1) // stretches):
                var length = references.length(eligible_ptr[unsafe_offset=slot])
                var shift = max(60 - Int(count_leading_zeros(UInt64(length))), 0)
                var found = CLASSES - 1 - (8 * shift + (length >> shift))
                class_ptr[unsafe_offset=slot] = found
                counts[unsafe_offset=found] += 1

        def place_rows(
            stretch: Int,
        ) {imm held_pairs, imm stretches, imm eligible_ptr, imm class_ptr, imm order_out_ptr, imm start_ptr}:
            var next = start_ptr.unsafe_offset(stretch * CLASSES)
            for slot in range(held_pairs * stretch // stretches, held_pairs * (stretch + 1) // stretches):
                var found = class_ptr[unsafe_offset=slot]
                order_out_ptr[unsafe_offset=next[unsafe_offset=found]] = eligible_ptr[unsafe_offset=slot]
                next[unsafe_offset=found] += 1

        if stretches == 1:
            count_rows(0)
        else:
            spread(count_rows, stretches, stretches)
        var placed = 0
        for found in range(CLASSES):
            for stretch in range(stretches):
                var counted = starts[stretch * CLASSES + found]
                starts[stretch * CLASSES + found] = placed
                placed += counted
        if stretches == 1:
            place_rows(0)
        else:
            spread(place_rows, stretches, stretches)
        return order^
    comptime MAX_R = (1 << 30) - 1
    var keys = List[Int](capacity=held_pairs)
    for index in eligible:
        keys.append(((MAX_R - min(references.length(index), MAX_R)) << 32) | index)
    if held_pairs > 1:
        sort(keys)
    for key in keys:
        order.append(key & ((1 << 32) - 1))
    return order^


@always_inline
def _score_local_group_u8[
    R: Texts, Q: Texts
](
    group: Int,
    held_pairs: Int,
    order_ptr: MutPointer[Int, _],
    references: R,
    queries: Q,
    mut space: LocalSpace[DType.uint8],
    costs: LocalCosts,
    pads: Tuple[UInt8, UInt8],
    scores_out: MutPointer[Int32, _],
    settled: MutPointer[Bool, _],
) -> Tuple[Int, Int]:
    """Score one unsigned byte group, returning `(settled_count, sentinel_skipped_count)`."""
    comptime WIDTH = local_width[DType.uint8]()
    space.members.clear()
    for slot in range(group * WIDTH, min(held_pairs, (group + 1) * WIDTH)):
        space.members.append(order_ptr[unsafe_offset=slot])
    var best: SIMD[DType.uint8, WIDTH]
    if costs.pieces == 2:
        best = _local_band_scores_u8[R, Q, 2](references, queries, space, costs, pads)
    else:
        best = _local_band_scores_u8[R, Q, 1](references, queries, space, costs, pads)
    var settled_count = 0
    var skipped = 0
    var check_sentinels = space.group_has_sentinel
    for lane in range(len(space.members)):
        var member = space.members[lane]
        if check_sentinels and pair_has_sentinel(references, queries, member):
            skipped += 1
            continue
        if best[lane] < UInt8(255):
            scores_out[unsafe_offset=member] = Int32(best[lane])
            settled[unsafe_offset=member] = True
            settled_count += 1
    return (settled_count, skipped)


def _local_stage_u8[
    R: Texts, Q: Texts
](
    pairs: Int,
    references: R,
    queries: Q,
    costs: LocalCosts,
    pads: Tuple[UInt8, UInt8],
    workers: Int,
    scores_out: MutPointer[Int32, _],
    settled: MutPointer[Bool, _],
) -> Tuple[Int, Bool]:
    """Run unsigned saturating 8-bit SWIPE over all unsettled pairs, using an adaptive first-group gate
    when saturation is possible. Returns `(settled_count, all_eligible_settled)`."""
    comptime WIDTH = local_width[DType.uint8]()
    comptime LOCAL_CELLS_PER_WORKER: Int64 = 16_000_000
    var eligible = List[Int](capacity=pairs)
    var total_cells: Int64 = 0
    var max_ref = 0
    var max_qry = 0
    for index in range(pairs):
        if not settled[unsafe_offset=index]:
            var rlen = references.length(index)
            var qlen = queries.length(index)
            eligible.append(index)
            total_cells += Int64(rlen) * Int64(qlen)
            max_ref = max(max_ref, rlen)
            max_qry = max(max_qry, qlen)
    var held_pairs = len(eligible)
    if held_pairs == 0:
        return (0, True)
    var order = _order_local_pairs(references, eligible, workers)
    var order_ptr = order.unsafe_ptr()
    var groups = ceildiv(held_pairs, WIDTH)
    var space0 = LocalSpace[DType.uint8]()
    var first_group = 0
    var g0_settled = 0
    if Int64(min(max_ref, max_qry)) * Int64(costs.hit) >= 255:
        var g0_skipped: Int
        g0_settled, g0_skipped = _score_local_group_u8(
            0, held_pairs, order_ptr, references, queries, space0, costs, pads, scores_out, settled
        )
        var checked_in_g0 = len(space0.members) - g0_skipped
        if g0_settled * 2 < checked_in_g0:
            return (g0_settled, False)
        first_group = 1
        if groups == 1:
            return (g0_settled, g0_settled == held_pairs)
    var rem_groups = groups - first_group
    var cell_workers = Int(total_cells // LOCAL_CELLS_PER_WORKER)
    var group_workers = max(min(short_workers(workers), min(rem_groups, cell_workers)), 1)
    if group_workers == 1:
        var extra_settled = 0
        for group in range(first_group, groups):
            var s, _ = _score_local_group_u8(
                group, held_pairs, order_ptr, references, queries, space0, costs, pads, scores_out, settled
            )
            extra_settled += s
        var total_settled = g0_settled + extra_settled
        return (total_settled, total_settled == held_pairs)
    var taken = Atomic[Int64](0)
    var settled_by_worker = List[Int](length=group_workers, fill=0)
    var settled_ptr = settled_by_worker.unsafe_ptr()

    def sweep(
        worker: Int,
    ) {
        mut taken,
        imm references,
        imm queries,
        imm costs,
        imm pads,
        imm first_group,
        imm rem_groups,
        imm group_workers,
        imm held_pairs,
        imm order_ptr,
        imm scores_out,
        imm settled,
        imm settled_ptr,
    }:
        var space = LocalSpace[DType.uint8]()
        var last_share = 0
        var worker_settled = 0
        while True:
            var share = next_share(taken, rem_groups, group_workers, last_share)
            if share[0] >= rem_groups:
                settled_ptr[unsafe_offset=worker] = worker_settled
                return
            for offset in range(share[0], share[1]):
                var s, _ = _score_local_group_u8(
                    first_group + offset,
                    held_pairs,
                    order_ptr,
                    references,
                    queries,
                    space,
                    costs,
                    pads,
                    scores_out,
                    settled,
                )
                worker_settled += s

    spread(sweep, group_workers, group_workers)
    var total_settled = g0_settled
    for worker in range(group_workers):
        total_settled += settled_by_worker[worker]
    return (total_settled, total_settled == held_pairs)


@fieldwise_init
struct _U8Costs[width: Int](ImplicitlyCopyable, TrivialRegisterPassable):
    """Broadcast unsigned 8-bit SWIPE cost magnitudes for one SIMD lane group."""

    var hit: SIMD[DType.uint8, Self.width]
    var mismatch: SIMD[DType.uint8, Self.width]
    var del_open: SIMD[DType.uint8, Self.width]
    var del_extend: SIMD[DType.uint8, Self.width]
    var ins_open: SIMD[DType.uint8, Self.width]
    var ins_extend: SIMD[DType.uint8, Self.width]
    var del_open2: SIMD[DType.uint8, Self.width]
    var del_extend2: SIMD[DType.uint8, Self.width]
    var ins_open2: SIMD[DType.uint8, Self.width]
    var ins_extend2: SIMD[DType.uint8, Self.width]


@always_inline
def _local_u8_single_row[
    pieces: Int
](
    row: Int,
    columns: Int,
    row_source: ImmPointer[UInt8, _],
    column_source: ImmPointer[UInt8, _],
    scores: MutPointer[SIMD[DType.uint8, local_width[DType.uint8]()], _],
    deletions: MutPointer[SIMD[DType.uint8, local_width[DType.uint8]()], _],
    deletions2: MutPointer[SIMD[DType.uint8, local_width[DType.uint8]()], _],
    c: _U8Costs[local_width[DType.uint8]()],
    mut best: SIMD[DType.uint8, local_width[DType.uint8]()],
):
    """Sweeps a single row `row` (0-indexed) across columns `1..columns` in unsigned saturating 8-bit lanes."""
    comptime WIDTH = local_width[DType.uint8]()
    comptime Lanes = SIMD[DType.uint8, WIDTH]
    comptime two = pieces == 2
    var zero = Lanes(0)
    var letter = row_source.unsafe_offset(row * WIDTH).unsafe_load[width=WIDTH]()
    var diagonal = zero
    var left = zero
    var insertion = zero
    var insertion2 = zero
    for column in range(1, columns + 1):
        var other = column_source.unsafe_offset((column - 1) * WIDTH).unsafe_load[width=WIDTH]()
        var above = scores[unsafe_offset=column]
        var deletion = max(_usub_sat(above, c.del_open), _usub_sat(deletions[unsafe_offset=column], c.del_extend))
        insertion = max(_usub_sat(left, c.ins_open), _usub_sat(insertion, c.ins_extend))
        var paired = letter.eq(other).select(_uadd_sat(diagonal, c.hit), _usub_sat(diagonal, c.mismatch))
        var score = max(max(paired, deletion), insertion)
        comptime if two:
            var deletion2 = max(
                _usub_sat(above, c.del_open2), _usub_sat(deletions2[unsafe_offset=column], c.del_extend2)
            )
            insertion2 = max(_usub_sat(left, c.ins_open2), _usub_sat(insertion2, c.ins_extend2))
            deletions2[unsafe_offset=column] = deletion2
            score = max(score, max(deletion2, insertion2))
        deletions[unsafe_offset=column] = deletion
        scores[unsafe_offset=column] = score
        best = max(best, score)
        diagonal = above
        left = score


@always_inline
def _local_u8_pair_rows[
    pieces: Int
](
    row: Int,
    columns: Int,
    row_source: ImmPointer[UInt8, _],
    column_source: ImmPointer[UInt8, _],
    scores: MutPointer[SIMD[DType.uint8, local_width[DType.uint8]()], _],
    deletions: MutPointer[SIMD[DType.uint8, local_width[DType.uint8]()], _],
    deletions2: MutPointer[SIMD[DType.uint8, local_width[DType.uint8]()], _],
    c: _U8Costs[local_width[DType.uint8]()],
    mut best: SIMD[DType.uint8, local_width[DType.uint8]()],
):
    """Sweeps rows `(row, row + 1)` (0-indexed, `columns >= 2`) skewed by one column so `(row, c)` and
    `(row + 1, c - 1)` execute in lockstep with disjoint DP row accesses and interleaved ILP."""
    comptime WIDTH = local_width[DType.uint8]()
    comptime Lanes = SIMD[DType.uint8, WIDTH]
    comptime two = pieces == 2
    var zero = Lanes(0)
    var lr0 = row_source.unsafe_offset(row * WIDTH).unsafe_load[width=WIDTH]()
    var lr1 = row_source.unsafe_offset((row + 1) * WIDTH).unsafe_load[width=WIDTH]()
    var lc_prev = column_source.unsafe_load[width=WIDTH]()
    var above0 = scores[unsafe_offset=1]
    var d0_prev = max(_usub_sat(above0, c.del_open), _usub_sat(deletions[unsafe_offset=1], c.del_extend))
    var paired0 = lr0.eq(lc_prev).select(c.hit, zero)
    var s0_prev = max(paired0, d0_prev)
    var d2_0_prev = zero
    comptime if two:
        d2_0_prev = max(_usub_sat(above0, c.del_open2), _usub_sat(deletions2[unsafe_offset=1], c.del_extend2))
        s0_prev = max(s0_prev, d2_0_prev)
    best = max(best, s0_prev)
    var diag0 = above0
    var left0 = s0_prev
    var ins0 = zero
    var ins2_0 = zero
    var diag1 = zero
    var left1 = zero
    var ins1 = zero
    var ins2_1 = zero
    for column in range(2, columns + 1):
        var lc = column_source.unsafe_offset((column - 1) * WIDTH).unsafe_load[width=WIDTH]()
        var cur_above0 = scores[unsafe_offset=column]
        var cur_del0 = deletions[unsafe_offset=column]
        var d0 = max(_usub_sat(cur_above0, c.del_open), _usub_sat(cur_del0, c.del_extend))
        ins0 = max(_usub_sat(left0, c.ins_open), _usub_sat(ins0, c.ins_extend))
        var p0 = lr0.eq(lc).select(_uadd_sat(diag0, c.hit), _usub_sat(diag0, c.mismatch))
        var s0 = max(max(p0, d0), ins0)
        var d2_0 = zero
        comptime if two:
            d2_0 = max(_usub_sat(cur_above0, c.del_open2), _usub_sat(deletions2[unsafe_offset=column], c.del_extend2))
            ins2_0 = max(_usub_sat(left0, c.ins_open2), _usub_sat(ins2_0, c.ins_extend2))
            s0 = max(s0, max(d2_0, ins2_0))
        var d1 = max(_usub_sat(s0_prev, c.del_open), _usub_sat(d0_prev, c.del_extend))
        ins1 = max(_usub_sat(left1, c.ins_open), _usub_sat(ins1, c.ins_extend))
        var p1 = lr1.eq(lc_prev).select(_uadd_sat(diag1, c.hit), _usub_sat(diag1, c.mismatch))
        var s1 = max(max(p1, d1), ins1)
        comptime if two:
            var d2_1 = max(_usub_sat(s0_prev, c.del_open2), _usub_sat(d2_0_prev, c.del_extend2))
            ins2_1 = max(_usub_sat(left1, c.ins_open2), _usub_sat(ins2_1, c.ins_extend2))
            deletions2[unsafe_offset=column - 1] = d2_1
            s1 = max(s1, max(d2_1, ins2_1))
        deletions[unsafe_offset=column - 1] = d1
        scores[unsafe_offset=column - 1] = s1
        best = max(best, max(s0, s1))
        diag0 = cur_above0
        left0 = s0
        diag1 = s0_prev
        left1 = s1
        s0_prev = s0
        d0_prev = d0
        d2_0_prev = d2_0
        lc_prev = lc
    var d1 = max(_usub_sat(s0_prev, c.del_open), _usub_sat(d0_prev, c.del_extend))
    ins1 = max(_usub_sat(left1, c.ins_open), _usub_sat(ins1, c.ins_extend))
    var p1 = lr1.eq(lc_prev).select(_uadd_sat(diag1, c.hit), _usub_sat(diag1, c.mismatch))
    var s1 = max(max(p1, d1), ins1)
    comptime if two:
        var d2_1 = max(_usub_sat(s0_prev, c.del_open2), _usub_sat(d2_0_prev, c.del_extend2))
        ins2_1 = max(_usub_sat(left1, c.ins_open2), _usub_sat(ins2_1, c.ins_extend2))
        deletions2[unsafe_offset=columns] = d2_1
        s1 = max(s1, max(d2_1, ins2_1))
    deletions[unsafe_offset=columns] = d1
    scores[unsafe_offset=columns] = s1
    best = max(best, s1)


def _local_band_scores_u8[
    R: Texts, Q: Texts, pieces: Int
](
    references: R,
    queries: Q,
    mut space: LocalSpace[DType.uint8],
    costs: LocalCosts,
    pads: Tuple[UInt8, UInt8],
) -> SIMD[
    DType.uint8, local_width[DType.uint8]()
]:
    """Unsigned saturating 8-bit SWIPE sweep over `space.members`; any lane with `best < 255` is exact."""
    comptime WIDTH = local_width[DType.uint8]()
    comptime Lanes = SIMD[DType.uint8, WIDTH]
    comptime two = pieces == 2
    var rows = 0
    var columns = 0
    for lane in range(len(space.members)):
        rows = max(rows, references.length(space.members[lane]))
        columns = max(columns, queries.length(space.members[lane]))
    space.row_letters.resize(unsafe_uninit_length=ceildiv(max(rows, 1), BLOCK) * BLOCK * WIDTH)
    space.column_letters.resize(unsafe_uninit_length=ceildiv(max(columns, 1), BLOCK) * BLOCK * WIDTH)
    var row_sent = side_by_side[R, WIDTH](
        references, space.members, rows, space.staging, space.row_letters.unsafe_ptr(), False, Int(pads[0])
    )
    var col_sent = side_by_side[Q, WIDTH](
        queries, space.members, columns, space.staging, space.column_letters.unsafe_ptr(), False, Int(pads[1])
    )
    space.group_has_sentinel = row_sent or col_sent
    var zero = Lanes(0)
    if rows == 0 or columns == 0:
        return zero
    space.score_row.resize(unsafe_uninit_length=columns + 1)
    space.deletion_row.resize(unsafe_uninit_length=columns + 1)
    var scores = space.score_row.unsafe_ptr()
    var deletions = space.deletion_row.unsafe_ptr()
    for column in range(columns + 1):
        scores[unsafe_offset=column] = zero
        deletions[unsafe_offset=column] = zero
    comptime if two:
        space.deletion2_row.resize(unsafe_uninit_length=columns + 1)
        var deletions2_init = space.deletion2_row.unsafe_ptr()
        for column in range(columns + 1):
            deletions2_init[unsafe_offset=column] = zero
    var deletions2 = space.deletion2_row.unsafe_ptr()
    var c = _U8Costs[WIDTH](
        Lanes(UInt8(costs.hit)),
        Lanes(UInt8(-costs.mismatch)),
        Lanes(UInt8(-costs.deletion_open)),
        Lanes(UInt8(-costs.deletion_extend)),
        Lanes(UInt8(-costs.insertion_open)),
        Lanes(UInt8(-costs.insertion_extend)),
        Lanes(UInt8(-costs.deletion_open2)),
        Lanes(UInt8(-costs.deletion_extend2)),
        Lanes(UInt8(-costs.insertion_open2)),
        Lanes(UInt8(-costs.insertion_extend2)),
    )
    var best = zero
    var row_source = space.row_letters.unsafe_ptr()
    var column_source = space.column_letters.unsafe_ptr()
    if columns == 1:
        for row in range(rows):
            _local_u8_single_row[pieces](row, 1, row_source, column_source, scores, deletions, deletions2, c, best)
        return best
    var row = 0
    while row + 1 < rows:
        _local_u8_pair_rows[pieces](row, columns, row_source, column_source, scores, deletions, deletions2, c, best)
        row += 2
    if row < rows:
        _local_u8_single_row[pieces](row, columns, row_source, column_source, scores, deletions, deletions2, c, best)
    return best


@always_inline
def _score_local_group[
    R: Texts, Q: Texts, value: DType
](
    group: Int,
    held_pairs: Int,
    order_ptr: MutPointer[Int, _],
    references: R,
    queries: Q,
    mut space: LocalSpace[value],
    costs: LocalCosts,
    pads: Tuple[UInt8, UInt8],
    letters: Int,
    table: SIMD[DType.uint8, TABLE_ENTRIES],
    scores_out: MutPointer[Int32, _],
    settled: MutPointer[Bool, _],
) -> Int:
    """Score one SIMD group of pairs and return the count skipped due to sentinels."""
    comptime WIDTH = local_width[value]()
    space.members.clear()
    for slot in range(group * WIDTH, min(held_pairs, (group + 1) * WIDTH)):
        space.members.append(order_ptr[unsafe_offset=slot])
    var best: SIMD[value, WIDTH]
    if letters > 0:
        if costs.pieces == 2:
            best = local_band_scores[R, Q, value, 2, True](references, queries, space, costs, pads, letters, table)
        else:
            best = local_band_scores[R, Q, value, 1, True](references, queries, space, costs, pads, letters, table)
    elif costs.pieces == 2:
        best = local_band_scores[R, Q, value, 2](references, queries, space, costs, pads)
    else:
        best = local_band_scores[R, Q, value, 1](references, queries, space, costs, pads)
    var skipped = 0
    var check_sentinels = space.group_has_sentinel
    for lane in range(len(space.members)):
        var member = space.members[lane]
        if check_sentinels and pair_has_sentinel(references, queries, member):
            skipped += 1
            continue
        scores_out[unsafe_offset=member] = Int32(best[lane])
        settled[unsafe_offset=member] = True
    return skipped


def local_stage[
    R: Texts, Q: Texts, value: DType
](
    pairs: Int,
    references: R,
    queries: Q,
    costs: LocalCosts,
    pads: Tuple[UInt8, UInt8],
    workers: Int,
    scores_out: MutPointer[Int32, _],
    settled: MutPointer[Bool, _],
    letters: Int,
    table: SIMD[DType.uint8, TABLE_ENTRIES],
) -> Int:
    """`lane_local_scores` in lanes of `value`, for every pair `settled` does not mark whose scores they
    hold: a match's reward over the shorter sequence and the dearest move each well inside them."""
    comptime WIDTH = local_width[value]()
    comptime LIMIT = 16000 if value == DType.int16 else (1 << 29)
    if costs.dearest() >= LIMIT // 4:
        return 0
    var eligible = List[Int](capacity=pairs)
    var hit_pos = max(costs.hit, 0)
    var total_cells: Int64 = 0
    for index in range(pairs):
        if not settled[unsafe_offset=index]:
            var rlen = references.length(index)
            var qlen = queries.length(index)
            if hit_pos * min(rlen, qlen) < LIMIT:
                eligible.append(index)
                total_cells += Int64(rlen) * Int64(qlen)
    var held_pairs = len(eligible)
    if held_pairs == 0:
        return 0
    comptime LOCAL_CELLS_PER_WORKER: Int64 = 16_000_000
    var order = _order_local_pairs(references, eligible, workers)
    var order_ptr = order.unsafe_ptr()
    var groups = ceildiv(held_pairs, WIDTH)
    var taken = Atomic[Int64](0)
    var cell_workers = Int(total_cells // LOCAL_CELLS_PER_WORKER)
    var group_workers = max(min(short_workers(workers), min(groups, cell_workers)), 1)
    var skipped_by_worker = List[Int](length=group_workers, fill=0)
    var skipped_ptr = skipped_by_worker.unsafe_ptr()

    def sweep(
        worker: Int,
    ) {
        mut taken,
        imm references,
        imm queries,
        imm costs,
        imm pads,
        imm letters,
        imm table,
        imm groups,
        imm group_workers,
        imm held_pairs,
        imm order_ptr,
        imm scores_out,
        imm settled,
        imm skipped_ptr,
    }:
        """Takes groups until none is left, scoring each pair."""
        var space = LocalSpace[value]()
        var last_share = 0
        var worker_skipped = 0
        while True:
            var share = next_share(taken, groups, group_workers, last_share)
            if share[0] >= groups:
                skipped_ptr[unsafe_offset=worker] = worker_skipped
                return
            for group in range(share[0], share[1]):
                worker_skipped += _score_local_group[R, Q, value](
                    group,
                    held_pairs,
                    order_ptr,
                    references,
                    queries,
                    space,
                    costs,
                    pads,
                    letters,
                    table,
                    scores_out,
                    settled,
                )

    if group_workers == 1:
        sweep(0)
    else:
        spread(sweep, group_workers, group_workers)
    var skipped = 0
    for worker in range(group_workers):
        skipped += skipped_by_worker[worker]
    return held_pairs - skipped


def local_band_scores[
    R: Texts, Q: Texts, value: DType, pieces: Int, tabled: Bool = False
](
    references: R,
    queries: Q,
    mut space: LocalSpace[value],
    costs: LocalCosts,
    pads: Tuple[UInt8, UInt8],
    letters: Int = 0,
    table: SIMD[DType.uint8, TABLE_ENTRIES] = SIMD[DType.uint8, TABLE_ENTRIES](0),
) -> SIMD[value, local_width[value]()]:
    """The best local score of each of `space.members`'s pairs, the whole matrix swept a row at a time
    for every lane at once (see `lane_local_scores`): a row a reference letter, so a step down a row is a
    deletion and one across an insertion. Its rows of each layer are its own, `local_width` lanes wide."""
    comptime WIDTH = local_width[value]()
    comptime Lanes = SIMD[value, WIDTH]
    comptime two = pieces == 2
    var rows = 0
    var columns = 0
    for lane in range(len(space.members)):
        rows = max(rows, references.length(space.members[lane]))
        columns = max(columns, queries.length(space.members[lane]))
    space.row_letters.resize(unsafe_uninit_length=ceildiv(max(rows, 1), BLOCK) * BLOCK * WIDTH)
    space.column_letters.resize(unsafe_uninit_length=ceildiv(max(columns, 1), BLOCK) * BLOCK * WIDTH)
    var row_sent = side_by_side[R, WIDTH](
        references, space.members, rows, space.staging, space.row_letters.unsafe_ptr(), False, Int(pads[0])
    )
    var col_sent = side_by_side[Q, WIDTH](
        queries, space.members, columns, space.staging, space.column_letters.unsafe_ptr(), False, Int(pads[1])
    )
    space.group_has_sentinel = row_sent or col_sent
    # A gap layer no path has entered: below any score a gap opened from a cell, which is at least the
    # dearest gap's first letter.
    comptime NONE = -16000 if value == DType.int16 else -(1 << 29)
    var none = Lanes(Scalar[value](NONE))
    space.score_row.resize(unsafe_uninit_length=columns + 1)
    space.deletion_row.resize(unsafe_uninit_length=columns + 1)
    var scores = space.score_row.unsafe_ptr()
    var deletions = space.deletion_row.unsafe_ptr()
    for column in range(columns + 1):
        scores[unsafe_offset=column] = Lanes(0)
        deletions[unsafe_offset=column] = none
    comptime if two:
        space.deletion2_row.resize(unsafe_uninit_length=columns + 1)
        var deletions2_init = space.deletion2_row.unsafe_ptr()
        for column in range(columns + 1):
            deletions2_init[unsafe_offset=column] = none
    var deletions2 = space.deletion2_row.unsafe_ptr()
    var matched = Lanes(Scalar[value](costs.hit))
    var mismatched = Lanes(Scalar[value](costs.mismatch))
    var delete_open = Lanes(Scalar[value](costs.deletion_open))
    var delete_extend = Lanes(Scalar[value](costs.deletion_extend))
    var insert_open = Lanes(Scalar[value](costs.insertion_open))
    var insert_extend = Lanes(Scalar[value](costs.insertion_extend))
    var delete_open2 = Lanes(Scalar[value](costs.deletion_open2))
    var delete_extend2 = Lanes(Scalar[value](costs.deletion_extend2))
    var insert_open2 = Lanes(Scalar[value](costs.insertion_open2))
    var insert_extend2 = Lanes(Scalar[value](costs.insertion_extend2))
    var zero = Lanes(0)
    var best = Lanes(0)
    var row_source = space.row_letters.unsafe_ptr()
    var column_source = space.column_letters.unsafe_ptr()
    var alphabet = SIMD[DType.uint8, WIDTH](UInt8(letters))
    for row in range(1, rows + 1):
        var letter = row_source.unsafe_offset((row - 1) * WIDTH).unsafe_load[width=WIDTH]()
        var row_entries = SIMD[DType.uint8, WIDTH](0)
        var row_padded = SIMD[DType.bool, WIDTH](fill=False)
        comptime if tabled:
            row_entries = letter * UInt8(letters)
            row_padded = letter.ge(alphabet)
        var diagonal = Lanes(0)
        var left = Lanes(0)
        var insertion = none
        var insertion2 = none
        for column in range(1, columns + 1):
            var other = column_source.unsafe_offset((column - 1) * WIDTH).unsafe_load[width=WIDTH]()
            var above = scores[unsafe_offset=column]
            var deletion = max(above + delete_open, deletions[unsafe_offset=column] + delete_extend)
            insertion = max(left + insert_open, insertion + insert_extend)
            var paired: Lanes
            comptime if tabled:
                paired = (row_padded | other.ge(alphabet)).select(
                    mismatched, looked_up[value, WIDTH](table, row_entries + other)
                )
            else:
                paired = letter.eq(other).select(matched, mismatched)
            var score = max(max(diagonal + paired, deletion), max(insertion, zero))
            comptime if two:
                var deletion2 = max(above + delete_open2, deletions2[unsafe_offset=column] + delete_extend2)
                insertion2 = max(left + insert_open2, insertion2 + insert_extend2)
                deletions2[unsafe_offset=column] = deletion2
                score = max(score, max(deletion2, insertion2))
            deletions[unsafe_offset=column] = deletion
            scores[unsafe_offset=column] = score
            best = max(best, score)
            diagonal = above
            left = score
    return best


struct _GroupEnds(Movable):
    """Per-worker reusable lane metadata for local end-finding groups."""

    var ref_lens: List[Int32]
    var qry_lens: List[Int32]
    var best_scores: List[Int32]
    var best_refs: List[Int32]
    var best_qrys: List[Int32]

    def __init__(out self, width: Int):
        self.ref_lens = List[Int32](length=width, fill=0)
        self.qry_lens = List[Int32](length=width, fill=0)
        self.best_scores = List[Int32](length=width, fill=0)
        self.best_refs = List[Int32](length=width, fill=0)
        self.best_qrys = List[Int32](length=width, fill=0)

    def reset[R: Texts, Q: Texts](mut self, members: List[Int], references: R, queries: Q) -> Tuple[Int, Int]:
        """Loads each member's lengths, resets best trackers, and returns `(max_rows, max_columns)`."""
        var count = len(members)
        var rows = 0
        var columns = 0
        var rptr = self.ref_lens.unsafe_ptr()
        var qptr = self.qry_lens.unsafe_ptr()
        var sptr = self.best_scores.unsafe_ptr()
        var b_rptr = self.best_refs.unsafe_ptr()
        var b_qptr = self.best_qrys.unsafe_ptr()
        for lane in range(count):
            var member = members[lane]
            var rl = references.length(member)
            var ql = queries.length(member)
            rptr[unsafe_offset=lane] = Int32(rl)
            qptr[unsafe_offset=lane] = Int32(ql)
            sptr[unsafe_offset=lane] = 0
            b_rptr[unsafe_offset=lane] = 0
            b_qptr[unsafe_offset=lane] = 0
            rows = max(rows, rl)
            columns = max(columns, ql)
        for lane in range(count, len(self.ref_lens)):
            rptr[unsafe_offset=lane] = 0
            qptr[unsafe_offset=lane] = 0
            sptr[unsafe_offset=lane] = 0
            b_rptr[unsafe_offset=lane] = 0
            b_qptr[unsafe_offset=lane] = 0
        return (rows, columns)


@always_inline
def _target_vector[
    value: DType
](
    members: List[Int],
    has_known: Bool,
    known_ptr: Pointer[Int32, ImmUntrackedOrigin],
) -> SIMD[
    value, local_width[value]()
]:
    """Builds the per-lane initial threshold vector from `known_scores` when supplied, else zeros."""
    comptime WIDTH = local_width[value]()
    comptime CAP = Int32(Scalar[value].max) if value == DType.uint8 or value == DType.int16 else Int32.max
    var target = SIMD[value, WIDTH](0)
    if has_known:
        for lane in range(len(members)):
            var k = known_ptr[unsafe_offset=members[lane]]
            if k > 0:
                target[lane] = Scalar[value](min(k, CAP))
    return target


@no_inline
def _update_ends_from_row[
    value: DType
](
    row: Int,
    columns: Int,
    member_count: Int,
    row_best: SIMD[value, local_width[value]()],
    mask: SIMD[DType.bool, local_width[value]()],
    scores: MutPointer[SIMD[value, local_width[value]()], _],
    mut ends: _GroupEnds,
):
    """Updates each hitting lane's `(best_score, best_ref_end, best_qry_end)` using `scored.end_of`'s exact
    transposition-invariant tie-break: higher score, then higher `ref_end + qry_end`, then higher `ref_end`."""
    var rptr = ends.ref_lens.unsafe_ptr()
    var qptr = ends.qry_lens.unsafe_ptr()
    var sptr = ends.best_scores.unsafe_ptr()
    var b_rptr = ends.best_refs.unsafe_ptr()
    var b_qptr = ends.best_qrys.unsafe_ptr()
    var bits = mask.cast[DType.uint8]()
    for lane in range(member_count):
        if bits[lane] == 0 or Int32(row) > rptr[unsafe_offset=lane]:
            continue
        var rb = Int32(row_best[lane])
        var bs = sptr[unsafe_offset=lane]
        if rb < bs:
            continue
        var cur_diag = b_rptr[unsafe_offset=lane] + b_qptr[unsafe_offset=lane]
        var col_lo = max(1, Int(cur_diag) - row) if rb == bs else 1
        var col = min(columns, Int(qptr[unsafe_offset=lane]))
        while col >= col_lo:
            if Int32(scores[unsafe_offset=col][lane]) == rb:
                var diag = Int32(row + col)
                if rb > bs or diag > cur_diag or (diag == cur_diag and Int32(row) > b_rptr[unsafe_offset=lane]):
                    sptr[unsafe_offset=lane] = rb
                    b_rptr[unsafe_offset=lane] = Int32(row)
                    b_qptr[unsafe_offset=lane] = Int32(col)
                break
            col -= 1


def _local_band_ends_u8[
    R: Texts, Q: Texts, pieces: Int
](
    references: R,
    queries: Q,
    mut space: LocalSpace[DType.uint8],
    mut ends: _GroupEnds,
    costs: LocalCosts,
    pads: Tuple[UInt8, UInt8],
    reverse: Bool,
    has_known: Bool,
    known_ptr: Pointer[Int32, ImmUntrackedOrigin],
) -> SIMD[DType.uint8, local_width[DType.uint8]()]:
    """Unsigned saturating 8-bit SWIPE sweep tracking exact local end coordinates per lane."""
    comptime WIDTH = local_width[DType.uint8]()
    comptime Lanes = SIMD[DType.uint8, WIDTH]
    comptime two = pieces == 2
    var member_count = len(space.members)
    var rows, columns = ends.reset(space.members, references, queries)
    space.row_letters.resize(unsafe_uninit_length=ceildiv(max(rows, 1), BLOCK) * BLOCK * WIDTH)
    space.column_letters.resize(unsafe_uninit_length=ceildiv(max(columns, 1), BLOCK) * BLOCK * WIDTH)
    var row_sent = side_by_side[R, WIDTH](
        references, space.members, rows, space.staging, space.row_letters.unsafe_ptr(), reverse, Int(pads[0])
    )
    var col_sent = side_by_side[Q, WIDTH](
        queries, space.members, columns, space.staging, space.column_letters.unsafe_ptr(), reverse, Int(pads[1])
    )
    space.group_has_sentinel = row_sent or col_sent
    var zero = Lanes(0)
    space.score_row.resize(unsafe_uninit_length=columns + 1)
    space.deletion_row.resize(unsafe_uninit_length=columns + 1)
    var scores = space.score_row.unsafe_ptr()
    var deletions = space.deletion_row.unsafe_ptr()
    for column in range(columns + 1):
        scores[unsafe_offset=column] = zero
        deletions[unsafe_offset=column] = zero
    comptime if two:
        space.deletion2_row.resize(unsafe_uninit_length=columns + 1)
        var deletions2_init = space.deletion2_row.unsafe_ptr()
        for column in range(columns + 1):
            deletions2_init[unsafe_offset=column] = zero
    var deletions2 = space.deletion2_row.unsafe_ptr()
    var hit = Lanes(UInt8(costs.hit))
    var mismatch_cost = Lanes(UInt8(-costs.mismatch))
    var del_open = Lanes(UInt8(-costs.deletion_open))
    var del_extend = Lanes(UInt8(-costs.deletion_extend))
    var ins_open = Lanes(UInt8(-costs.insertion_open))
    var ins_extend = Lanes(UInt8(-costs.insertion_extend))
    var del_open2 = Lanes(UInt8(-costs.deletion_open2))
    var del_extend2 = Lanes(UInt8(-costs.deletion_extend2))
    var ins_open2 = Lanes(UInt8(-costs.insertion_open2))
    var ins_extend2 = Lanes(UInt8(-costs.insertion_extend2))
    var target_buf = List[Lanes](length=2, fill=zero)
    var tp = target_buf.unsafe_ptr()
    tp[unsafe_offset=0] = _target_vector[DType.uint8](space.members, has_known, known_ptr)
    var row_source = space.row_letters.unsafe_ptr()
    var column_source = space.column_letters.unsafe_ptr()
    for row in range(1, rows + 1):
        var letter = row_source.unsafe_offset((row - 1) * WIDTH).unsafe_load[width=WIDTH]()
        var diagonal = zero
        var left = zero
        var insertion = zero
        var insertion2 = zero
        var row_best = zero
        for column in range(1, columns + 1):
            var other = column_source.unsafe_offset((column - 1) * WIDTH).unsafe_load[width=WIDTH]()
            var above = scores[unsafe_offset=column]
            var deletion = max(_usub_sat(above, del_open), _usub_sat(deletions[unsafe_offset=column], del_extend))
            insertion = max(_usub_sat(left, ins_open), _usub_sat(insertion, ins_extend))
            var paired = letter.eq(other).select(_uadd_sat(diagonal, hit), _usub_sat(diagonal, mismatch_cost))
            var score = max(max(paired, deletion), insertion)
            comptime if two:
                var deletion2 = max(
                    _usub_sat(above, del_open2), _usub_sat(deletions2[unsafe_offset=column], del_extend2)
                )
                insertion2 = max(_usub_sat(left, ins_open2), _usub_sat(insertion2, ins_extend2))
                deletions2[unsafe_offset=column] = deletion2
                score = max(score, max(deletion2, insertion2))
            deletions[unsafe_offset=column] = deletion
            scores[unsafe_offset=column] = score
            row_best = max(row_best, score)
            diagonal = above
            left = score
        var target = tp[unsafe_offset=0]
        var mask = row_best.ge(target) & row_best.gt(zero) & row_best.lt(Lanes(UInt8(255)))
        if mask.reduce_or():
            _update_ends_from_row[DType.uint8](row, columns, member_count, row_best, mask, scores, ends)
        if not has_known:
            tp[unsafe_offset=0] = max(target, row_best)
        tp[unsafe_offset=1] = max(tp[unsafe_offset=1], row_best)
    return tp[unsafe_offset=1]


def _local_band_ends[
    R: Texts, Q: Texts, value: DType, pieces: Int
](
    references: R,
    queries: Q,
    mut space: LocalSpace[value],
    mut ends: _GroupEnds,
    costs: LocalCosts,
    pads: Tuple[UInt8, UInt8],
    reverse: Bool,
    has_known: Bool,
    known_ptr: Pointer[Int32, ImmUntrackedOrigin],
) -> SIMD[value, local_width[value]()]:
    """Signed 16/32-bit SWIPE sweep tracking exact local end coordinates per lane."""
    comptime WIDTH = local_width[value]()
    comptime Lanes = SIMD[value, WIDTH]
    comptime two = pieces == 2
    var member_count = len(space.members)
    var rows, columns = ends.reset(space.members, references, queries)
    space.row_letters.resize(unsafe_uninit_length=ceildiv(max(rows, 1), BLOCK) * BLOCK * WIDTH)
    space.column_letters.resize(unsafe_uninit_length=ceildiv(max(columns, 1), BLOCK) * BLOCK * WIDTH)
    var row_sent = side_by_side[R, WIDTH](
        references, space.members, rows, space.staging, space.row_letters.unsafe_ptr(), reverse, Int(pads[0])
    )
    var col_sent = side_by_side[Q, WIDTH](
        queries, space.members, columns, space.staging, space.column_letters.unsafe_ptr(), reverse, Int(pads[1])
    )
    space.group_has_sentinel = row_sent or col_sent
    comptime NONE = -16000 if value == DType.int16 else -(1 << 29)
    var none = Lanes(Scalar[value](NONE))
    var zero = Lanes(0)
    space.score_row.resize(unsafe_uninit_length=columns + 1)
    space.deletion_row.resize(unsafe_uninit_length=columns + 1)
    var scores = space.score_row.unsafe_ptr()
    var deletions = space.deletion_row.unsafe_ptr()
    for column in range(columns + 1):
        scores[unsafe_offset=column] = zero
        deletions[unsafe_offset=column] = none
    comptime if two:
        space.deletion2_row.resize(unsafe_uninit_length=columns + 1)
        var deletions2_init = space.deletion2_row.unsafe_ptr()
        for column in range(columns + 1):
            deletions2_init[unsafe_offset=column] = none
    var deletions2 = space.deletion2_row.unsafe_ptr()
    var matched = Lanes(Scalar[value](costs.hit))
    var mismatched = Lanes(Scalar[value](costs.mismatch))
    var delete_open = Lanes(Scalar[value](costs.deletion_open))
    var delete_extend = Lanes(Scalar[value](costs.deletion_extend))
    var insert_open = Lanes(Scalar[value](costs.insertion_open))
    var insert_extend = Lanes(Scalar[value](costs.insertion_extend))
    var delete_open2 = Lanes(Scalar[value](costs.deletion_open2))
    var delete_extend2 = Lanes(Scalar[value](costs.deletion_extend2))
    var insert_open2 = Lanes(Scalar[value](costs.insertion_open2))
    var insert_extend2 = Lanes(Scalar[value](costs.insertion_extend2))
    var target_buf = List[Lanes](length=2, fill=zero)
    var tp = target_buf.unsafe_ptr()
    tp[unsafe_offset=0] = _target_vector[value](space.members, has_known, known_ptr)
    var row_source = space.row_letters.unsafe_ptr()
    var column_source = space.column_letters.unsafe_ptr()
    for row in range(1, rows + 1):
        var letter = row_source.unsafe_offset((row - 1) * WIDTH).unsafe_load[width=WIDTH]()
        var diagonal = zero
        var left = zero
        var insertion = none
        var insertion2 = none
        var row_best = zero
        for column in range(1, columns + 1):
            var other = column_source.unsafe_offset((column - 1) * WIDTH).unsafe_load[width=WIDTH]()
            var above = scores[unsafe_offset=column]
            var deletion = max(above + delete_open, deletions[unsafe_offset=column] + delete_extend)
            insertion = max(left + insert_open, insertion + insert_extend)
            var paired = letter.eq(other).select(matched, mismatched)
            var score = max(max(diagonal + paired, deletion), max(insertion, zero))
            comptime if two:
                var deletion2 = max(above + delete_open2, deletions2[unsafe_offset=column] + delete_extend2)
                insertion2 = max(left + insert_open2, insertion2 + insert_extend2)
                deletions2[unsafe_offset=column] = deletion2
                score = max(score, max(deletion2, insertion2))
            deletions[unsafe_offset=column] = deletion
            scores[unsafe_offset=column] = score
            row_best = max(row_best, score)
            diagonal = above
            left = score
        var target = tp[unsafe_offset=0]
        var mask = row_best.ge(target) & row_best.gt(zero)
        if mask.reduce_or():
            _update_ends_from_row[value](row, columns, member_count, row_best, mask, scores, ends)
        if not has_known:
            tp[unsafe_offset=0] = max(target, row_best)
        tp[unsafe_offset=1] = max(tp[unsafe_offset=1], row_best)
    return tp[unsafe_offset=1]


@always_inline
def _commit_local_ends_group_u8[
    R: Texts, Q: Texts
](
    group: Int,
    held_pairs: Int,
    order_ptr: MutPointer[Int, _],
    references: R,
    queries: Q,
    mut space: LocalSpace[DType.uint8],
    mut ends: _GroupEnds,
    costs: LocalCosts,
    pads: Tuple[UInt8, UInt8],
    reverse: Bool,
    has_known: Bool,
    known_ptr: Pointer[Int32, ImmUntrackedOrigin],
    scores_out: MutPointer[Int32, _],
    ref_ends_out: MutPointer[Int32, _],
    qry_ends_out: MutPointer[Int32, _],
    settled: MutPointer[Bool, _],
) -> Tuple[Int, Int]:
    """Runs one unsigned byte ends group, returning `(settled_count, sentinel_skipped_count)`."""
    comptime WIDTH = local_width[DType.uint8]()
    space.members.clear()
    for slot in range(group * WIDTH, min(held_pairs, (group + 1) * WIDTH)):
        space.members.append(order_ptr[unsafe_offset=slot])
    var best: SIMD[DType.uint8, WIDTH]
    if costs.pieces == 2:
        best = _local_band_ends_u8[R, Q, 2](
            references, queries, space, ends, costs, pads, reverse, has_known, known_ptr
        )
    else:
        best = _local_band_ends_u8[R, Q, 1](
            references, queries, space, ends, costs, pads, reverse, has_known, known_ptr
        )
    var settled_count = 0
    var skipped = 0
    var check_sentinels = space.group_has_sentinel
    for lane in range(len(space.members)):
        var member = space.members[lane]
        if check_sentinels and pair_has_sentinel(references, queries, member):
            skipped += 1
            continue
        if best[lane] < UInt8(255):
            scores_out[unsafe_offset=member] = ends.best_scores[lane]
            ref_ends_out[unsafe_offset=member] = ends.best_refs[lane]
            qry_ends_out[unsafe_offset=member] = ends.best_qrys[lane]
            settled[unsafe_offset=member] = True
            settled_count += 1
    return (settled_count, skipped)


@always_inline
def _commit_local_ends_group[
    R: Texts, Q: Texts, value: DType
](
    group: Int,
    held_pairs: Int,
    order_ptr: MutPointer[Int, _],
    references: R,
    queries: Q,
    mut space: LocalSpace[value],
    mut ends: _GroupEnds,
    costs: LocalCosts,
    pads: Tuple[UInt8, UInt8],
    reverse: Bool,
    has_known: Bool,
    known_ptr: Pointer[Int32, ImmUntrackedOrigin],
    scores_out: MutPointer[Int32, _],
    ref_ends_out: MutPointer[Int32, _],
    qry_ends_out: MutPointer[Int32, _],
    settled: MutPointer[Bool, _],
) -> Int:
    """Runs one 16/32-lane signed ends group, returning the count skipped due to sentinels."""
    comptime WIDTH = local_width[value]()
    space.members.clear()
    for slot in range(group * WIDTH, min(held_pairs, (group + 1) * WIDTH)):
        space.members.append(order_ptr[unsafe_offset=slot])
    if costs.pieces == 2:
        _ = _local_band_ends[R, Q, value, 2](
            references, queries, space, ends, costs, pads, reverse, has_known, known_ptr
        )
    else:
        _ = _local_band_ends[R, Q, value, 1](
            references, queries, space, ends, costs, pads, reverse, has_known, known_ptr
        )
    var skipped = 0
    var check_sentinels = space.group_has_sentinel
    for lane in range(len(space.members)):
        var member = space.members[lane]
        if check_sentinels and pair_has_sentinel(references, queries, member):
            skipped += 1
            continue
        scores_out[unsafe_offset=member] = ends.best_scores[lane]
        ref_ends_out[unsafe_offset=member] = ends.best_refs[lane]
        qry_ends_out[unsafe_offset=member] = ends.best_qrys[lane]
        settled[unsafe_offset=member] = True
    return skipped


def _collect_ends_eligible_u8[
    R: Texts, Q: Texts
](
    pairs: Int,
    references: R,
    queries: Q,
    settled: MutPointer[Bool, _],
    has_known: Bool,
    known_ptr: Pointer[Int32, ImmUntrackedOrigin],
) -> Tuple[List[Int], Int64, Int, Int]:
    """Collects unsettled pairs eligible for the 8-bit ends stage, skipping any with `known_score >= 255`."""
    var eligible = List[Int](capacity=pairs)
    var total_cells: Int64 = 0
    var max_ref = 0
    var max_qry = 0
    for index in range(pairs):
        if not settled[unsafe_offset=index]:
            if has_known and known_ptr[unsafe_offset=index] >= Int32(255):
                continue
            var rlen = references.length(index)
            var qlen = queries.length(index)
            eligible.append(index)
            total_cells += Int64(rlen) * Int64(qlen)
            max_ref = max(max_ref, rlen)
            max_qry = max(max_qry, qlen)
    return (eligible^, total_cells, max_ref, max_qry)


def _sweep_local_ends_u8_parallel[
    R: Texts, Q: Texts
](
    first_group: Int,
    rem_groups: Int,
    group_workers: Int,
    held_pairs: Int,
    order_ptr: MutPointer[Int, _],
    references: R,
    queries: Q,
    costs: LocalCosts,
    pads: Tuple[UInt8, UInt8],
    reverse: Bool,
    has_known: Bool,
    known_ptr: Pointer[Int32, ImmUntrackedOrigin],
    scores_out: MutPointer[Int32, _],
    ref_ends_out: MutPointer[Int32, _],
    qry_ends_out: MutPointer[Int32, _],
    settled: MutPointer[Bool, _],
) -> Int:
    """Dispatches remaining 8-bit ends groups across `group_workers` threads and returns settled count."""
    comptime WIDTH = local_width[DType.uint8]()
    var taken = Atomic[Int64](0)
    var settled_by_worker = List[Int](length=group_workers, fill=0)
    var settled_ptr = settled_by_worker.unsafe_ptr()

    def sweep(
        worker: Int,
    ) {
        mut taken,
        imm references,
        imm queries,
        imm costs,
        imm pads,
        imm reverse,
        imm has_known,
        imm known_ptr,
        imm first_group,
        imm rem_groups,
        imm group_workers,
        imm held_pairs,
        imm order_ptr,
        imm scores_out,
        imm ref_ends_out,
        imm qry_ends_out,
        imm settled,
        imm settled_ptr,
    }:
        var space = LocalSpace[DType.uint8]()
        var ends = _GroupEnds(WIDTH)
        var last_share = 0
        var worker_settled = 0
        while True:
            var share = next_share(taken, rem_groups, group_workers, last_share)
            if share[0] >= rem_groups:
                settled_ptr[unsafe_offset=worker] = worker_settled
                return
            for offset in range(share[0], share[1]):
                var s, _ = _commit_local_ends_group_u8(
                    first_group + offset,
                    held_pairs,
                    order_ptr,
                    references,
                    queries,
                    space,
                    ends,
                    costs,
                    pads,
                    reverse,
                    has_known,
                    known_ptr,
                    scores_out,
                    ref_ends_out,
                    qry_ends_out,
                    settled,
                )
                worker_settled += s

    spread(sweep, group_workers, group_workers)
    var total = 0
    for worker in range(group_workers):
        total += settled_by_worker[worker]
    return total


def _local_ends_stage_u8[
    R: Texts, Q: Texts
](
    pairs: Int,
    references: R,
    queries: Q,
    costs: LocalCosts,
    pads: Tuple[UInt8, UInt8],
    workers: Int,
    scores_out: MutPointer[Int32, _],
    ref_ends_out: MutPointer[Int32, _],
    qry_ends_out: MutPointer[Int32, _],
    settled: MutPointer[Bool, _],
    reverse: Bool,
    has_known: Bool,
    known_ptr: Pointer[Int32, ImmUntrackedOrigin],
) -> Tuple[Int, Bool]:
    """Unsigned 8-bit SWIPE local end-finding stage; skips serial gate when `has_known` guarantees `< 255`."""
    comptime WIDTH = local_width[DType.uint8]()
    comptime CELLS_PER_WORKER: Int64 = 4_000_000
    var eligible, total_cells, max_ref, max_qry = _collect_ends_eligible_u8(
        pairs, references, queries, settled, has_known, known_ptr
    )
    var held_pairs = len(eligible)
    if held_pairs == 0:
        return (0, False)
    var order = _order_local_pairs(references, eligible, workers)
    var order_ptr = order.unsafe_ptr()
    var groups = ceildiv(held_pairs, WIDTH)
    var space0 = LocalSpace[DType.uint8]()
    var ends0 = _GroupEnds(WIDTH)
    var first_group = 0
    var g0_settled = 0
    if not has_known and Int64(min(max_ref, max_qry)) * Int64(costs.hit) >= 255:
        var g0_skipped: Int
        g0_settled, g0_skipped = _commit_local_ends_group_u8(
            0,
            held_pairs,
            order_ptr,
            references,
            queries,
            space0,
            ends0,
            costs,
            pads,
            reverse,
            has_known,
            known_ptr,
            scores_out,
            ref_ends_out,
            qry_ends_out,
            settled,
        )
        if g0_settled * 2 < len(space0.members) - g0_skipped:
            return (g0_settled, False)
        first_group = 1
        if groups == 1:
            return (g0_settled, g0_settled == held_pairs and held_pairs == pairs)
    var rem_groups = groups - first_group
    var group_workers = max(min(short_workers(workers), min(rem_groups, Int(total_cells // CELLS_PER_WORKER))), 1)
    if group_workers == 1:
        var extra = 0
        for group in range(first_group, groups):
            var s, _ = _commit_local_ends_group_u8(
                group,
                held_pairs,
                order_ptr,
                references,
                queries,
                space0,
                ends0,
                costs,
                pads,
                reverse,
                has_known,
                known_ptr,
                scores_out,
                ref_ends_out,
                qry_ends_out,
                settled,
            )
            extra += s
        var total = g0_settled + extra
        return (total, total == held_pairs and held_pairs == pairs)
    var total_settled = g0_settled + _sweep_local_ends_u8_parallel(
        first_group,
        rem_groups,
        group_workers,
        held_pairs,
        order_ptr,
        references,
        queries,
        costs,
        pads,
        reverse,
        has_known,
        known_ptr,
        scores_out,
        ref_ends_out,
        qry_ends_out,
        settled,
    )
    return (total_settled, total_settled == held_pairs and held_pairs == pairs)


def _local_ends_stage[
    R: Texts, Q: Texts, value: DType
](
    pairs: Int,
    references: R,
    queries: Q,
    costs: LocalCosts,
    pads: Tuple[UInt8, UInt8],
    workers: Int,
    scores_out: MutPointer[Int32, _],
    ref_ends_out: MutPointer[Int32, _],
    qry_ends_out: MutPointer[Int32, _],
    settled: MutPointer[Bool, _],
    reverse: Bool,
    has_known: Bool,
    known_ptr: Pointer[Int32, ImmUntrackedOrigin],
) -> Int:
    """Signed 16/32-bit SWIPE local end-finding stage over unsettled pairs whose scores fit `value`."""
    comptime WIDTH = local_width[value]()
    comptime LIMIT = 16000 if value == DType.int16 else (1 << 29)
    comptime CELLS_PER_WORKER: Int64 = 4_000_000
    if costs.dearest() >= LIMIT // 4:
        return 0
    var eligible = List[Int](capacity=pairs)
    var hit_pos = max(costs.hit, 0)
    var total_cells: Int64 = 0
    for index in range(pairs):
        if not settled[unsafe_offset=index]:
            var rlen = references.length(index)
            var qlen = queries.length(index)
            var fits = (known_ptr[unsafe_offset=index] < Int32(LIMIT)) if has_known else (
                hit_pos * min(rlen, qlen) < LIMIT
            )
            if fits:
                eligible.append(index)
                total_cells += Int64(rlen) * Int64(qlen)
    var held_pairs = len(eligible)
    if held_pairs == 0:
        return 0
    var order = _order_local_pairs(references, eligible, workers)
    var order_ptr = order.unsafe_ptr()
    var groups = ceildiv(held_pairs, WIDTH)
    var group_workers = max(min(short_workers(workers), min(groups, Int(total_cells // CELLS_PER_WORKER))), 1)
    var skipped_by_worker = List[Int](length=group_workers, fill=0)
    var skipped_ptr = skipped_by_worker.unsafe_ptr()
    var taken = Atomic[Int64](0)

    def sweep(
        worker: Int,
    ) {
        mut taken,
        imm references,
        imm queries,
        imm costs,
        imm pads,
        imm reverse,
        imm has_known,
        imm known_ptr,
        imm groups,
        imm group_workers,
        imm held_pairs,
        imm order_ptr,
        imm scores_out,
        imm ref_ends_out,
        imm qry_ends_out,
        imm settled,
        imm skipped_ptr,
    }:
        var space = LocalSpace[value]()
        var ends = _GroupEnds(WIDTH)
        var last_share = 0
        var worker_skipped = 0
        while True:
            var share = next_share(taken, groups, group_workers, last_share)
            if share[0] >= groups:
                skipped_ptr[unsafe_offset=worker] = worker_skipped
                return
            for group in range(share[0], share[1]):
                worker_skipped += _commit_local_ends_group[R, Q, value](
                    group,
                    held_pairs,
                    order_ptr,
                    references,
                    queries,
                    space,
                    ends,
                    costs,
                    pads,
                    reverse,
                    has_known,
                    known_ptr,
                    scores_out,
                    ref_ends_out,
                    qry_ends_out,
                    settled,
                )

    if group_workers == 1:
        sweep(0)
    else:
        spread(sweep, group_workers, group_workers)
    var skipped = 0
    for worker in range(group_workers):
        skipped += skipped_by_worker[worker]
    return held_pairs - skipped


def lane_local_ends[
    R: Texts, Q: Texts
](
    pairs: Int,
    references: R,
    queries: Q,
    costs: LocalCosts,
    pads: Tuple[UInt8, UInt8],
    workers: Int,
    scores_out: MutPointer[Int32, _],
    ref_ends_out: MutPointer[Int32, _],
    qry_ends_out: MutPointer[Int32, _],
    settled: MutPointer[Bool, _],
    reverse: Bool = False,
    known_scores: Optional[Pointer[Int32, ImmUntrackedOrigin]] = None,
) -> Int:
    """Finds exact `(score, ref_end, qry_end)` matching `scored.end_of` for every unsettled pair using
    SIMD SWIPE lanes: unsigned saturating 8-bit first, then 16-bit, then 32-bit. Pairs holding sentinels
    or exceeding 32-bit range are left unsettled. With `reverse=True`, computes end coordinates on the
    reversed sequences (for `Ties.RIGHT`) without reallocating input strings. When `known_scores` holds
    each pair's exact optimal score, row-end scanning fires only on rows attaining it and skips the
    serial 8-bit saturation gate."""
    if not costs.pads_lose() or pairs == 0:
        return 0
    var has_known = Bool(known_scores)
    var dummy: Int32 = 0
    var known_ptr = (
        known_scores.value() if has_known else Pointer(to=dummy).as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
    )
    var scale = costs.gcd_scale()
    var scaled_known = List[Int32]()
    if scale > 1 and has_known:
        var ok: Bool
        ok, scaled_known = _try_scale_known_scores(pairs, scale, settled, known_ptr)
        if ok:
            known_ptr = scaled_known.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
        else:
            scale = 1
    var run_costs = costs.scaled(scale) if scale > 1 else costs
    var before = _snapshot_settled(pairs, settled) if scale > 1 else List[Bool]()
    var byte_settled = 0
    var all_settled = False
    if _u8_eligible(run_costs, 0):
        byte_settled, all_settled = _local_ends_stage_u8(
            pairs,
            references,
            queries,
            run_costs,
            pads,
            workers,
            scores_out,
            ref_ends_out,
            qry_ends_out,
            settled,
            reverse,
            has_known,
            known_ptr,
        )
    var settled_total = byte_settled
    if not all_settled:
        var narrow = _local_ends_stage[R, Q, DType.int16](
            pairs,
            references,
            queries,
            run_costs,
            pads,
            workers,
            scores_out,
            ref_ends_out,
            qry_ends_out,
            settled,
            reverse,
            has_known,
            known_ptr,
        )
        var wide = _local_ends_stage[R, Q, DType.int32](
            pairs,
            references,
            queries,
            run_costs,
            pads,
            workers,
            scores_out,
            ref_ends_out,
            qry_ends_out,
            settled,
            reverse,
            has_known,
            known_ptr,
        )
        settled_total += narrow + wide
    if scale > 1:
        settled_total -= _scale_newly_settled(pairs, scale, before, scores_out, settled)
    _ = scaled_known^
    return settled_total
