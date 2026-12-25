"""
Smith-Waterman local alignment scores in SIMD lanes, one pair (or one database reference against a
query) per lane, sweeping the whole matrix a row at a time as SWIPE does (Rognes, 2011).
"""

from std.atomic import Atomic
from std.bit import count_leading_zeros
from std.math import ceildiv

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
    with Gotoh's gaps runs, as SWIPE scores a database (Rognes, 2011): first in 16 bits, every pair whose
    scores they hold, then the rest in 32. The pairs settled are counted.

    A lane past its own letters reads `pads`, a byte for the references and one for the queries that
    match no letter and not each other, so a cell past them scores no more than the cell it came from and
    never beats the lane's best; which needs no move but a match to earn. Otherwise every pair is left.

    With `letters`, the sequences are an alphabet's codes and each pair scores `table`'s signed byte at
    `a letters + b`, `costs.mismatch` its least; a pad is then any code past the alphabet, and scores
    that."""
    if not costs.pads_lose() or pairs == 0:
        return 0
    var narrow = local_stage[R, Q, DType.int16](
        pairs, references, queries, costs, pads, workers, scores_out, settled, letters, table
    )
    var wide = local_stage[R, Q, DType.int32](
        pairs, references, queries, costs, pads, workers, scores_out, settled, letters, table
    )
    return narrow + wide


def local_width[value: DType]() -> Int:
    """A local score's lanes a group: 32 in 16 bits and 16 in 32, several registers' worth where the CPU's
    are narrower: on the M2's 128 bits a step of 32 lanes, four registers' work with none waiting on
    another, scored 20,000 references against a read in 83 ms where one register's 8 took 160, and 20,000
    pairs under a table in 108 where they took 230."""
    return max(lanes_of[value](), 32 if value == DType.int16 else 16)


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
        var row_entries = letter * UInt8(letters)
        var row_padded = letter.ge(alphabet)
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
