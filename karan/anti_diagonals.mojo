"""
The host's affine-gap sweep by anti-diagonal, a vector of cells a step, which every sweep under a score
runs.

Every cell of `d = row + column` reads only diagonals `d - 1` and `d - 2`, so a whole anti-diagonal is
independent and fills vector lanes. Indexed by row, a diagonal's cells read the rows' sequence forward and
the columns' backward, so the columns' is stored back to front and both load contiguously; each step
scores its pairs at once (see `substitutions`), in lanes of 16 bits while the scores fit (see
`lane_bits`). The sweeps differ in their borders, in what they watch each step for and in what they
keep, which stay theirs: `scored.swept_cells` a best end, from local or free starts; `vector_score.reach_back`
where a local alignment starts; `gotoh.vector_sweep_bands` a half's last row. `vector_score.vector_align`
keeps every diagonal of its band rather than the last two, so it shares the letters and the recurrence.
"""

from std.memory import unsafe_memcpy, unsafe_memset
from std.sys import size_of

from .substitutions import SubstitutionLanes


@always_inline
def gotoh_lanes[
    dtype: DType, width: Int, local: Bool = False
](
    above_left: SIMD[dtype, width],
    above: SIMD[dtype, width],
    above_delete: SIMD[dtype, width],
    left: SIMD[dtype, width],
    left_insert: SIMD[dtype, width],
    substitution: SIMD[dtype, width],
    deletion_opening: SIMD[dtype, width],
    deletion_extension: SIMD[dtype, width],
    insertion_opening: SIMD[dtype, width],
    insertion_extension: SIMD[dtype, width],
) -> Tuple[SIMD[dtype, width], SIMD[dtype, width], SIMD[dtype, width]]:
    """`width` interior cells of the Gotoh recurrence, a gap's first letter scoring its `opening` and each
    further its `extension`, with the local clamp folded in at comptime: the score, the deletion layer and
    the insertion layer.

    This, with its two parts `gap_layer` and `best_move`, is the single transcription of the recurrence;
    every sweep of it on the host and on the device goes through it or its parts, a cell or an anti-diagonal's lanes at a time. The device's kernels holding cells
    shifted by their anti-diagonal (see `score_groups`) take the same recurrence in three additions instead."""
    var deletion = gap_layer(above, above_delete, deletion_opening, deletion_extension)
    var insertion = gap_layer(left, left_insert, insertion_opening, insertion_extension)
    return (best_move[local](above_left + substitution, deletion, insertion), deletion, insertion)


@always_inline
def gap_layer[
    dtype: DType, width: Int
](
    before: SIMD[dtype, width],
    gap_before: SIMD[dtype, width],
    opening: SIMD[dtype, width],
    extension: SIMD[dtype, width],
) -> SIMD[dtype, width]:
    """`width` cells of a gap layer of the Gotoh recurrence (see `gotoh_lanes`): a gap opened after the cell
    `before` or the gap ending at `gap_before` extended."""
    return max(before + opening, gap_before + extension)


@always_inline
def best_move[
    local: Bool, dtype: DType, width: Int
](diagonal: SIMD[dtype, width], deletion: SIMD[dtype, width], insertion: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """`width` cells' scores of the Gotoh recurrence (see `gotoh_lanes`), their pair's move `diagonal` and their
    gap layers', with a local alignment's clamp at zero."""
    # The substitution, the slowest to come, waits on one maximum alone.
    var score = max(diagonal, max(deletion, insertion))
    comptime if local:
        score = max(score, SIMD[dtype, width](0))
    return score


def straight_deficit(substitution: Int, first_letter: Int, further_letter: Int, rows: Int, columns: Int) -> Int:
    """How far below zero a sweep's cells can fall from an origin of `rows` and `columns` letters, a pair
    costing at most `substitution`, a gap's first letter `first_letter` and each further one
    `further_letter`: each cell scores at least the path to it of as many substitutions as its shorter side
    and one gap for the rest, which is a gap's first letter and a step along the longer side for each other
    letter, none dearer than the dearer of a substitution and a gap's further letter. A sweep with free
    starts has more paths to each cell, so none falls further."""
    return first_letter + max(substitution, further_letter) * max(rows, columns)


comptime STRIP_BYTES = 16 * 1024
"""What a strip of a sweep's rows may hold, half the 32 KB first-level data cache of the smallest core it runs
on, the rest left to the row above, the letters and the stack."""


def strip_rows[dtype: DType, width: Int, pieces: Int]() -> Int:
    """The rows of a strip of a sweep (see `scored.swept_cells`): as many as the strip's diagonals, three of scores and
    two of each gap layer, and its letters fit in `STRIP_BYTES`, in whole steps. Swept whole, a 16 kbp pair took
    0.82 ns a cell where 1 kbp took 0.14, its diagonals missing the first cache on 72% of loads (Skylake-X)."""
    var per_row = (3 + 4 * pieces) * size_of[dtype]() + 1
    return max(width, STRIP_BYTES // per_row // width * width)


@always_inline
def unreachable[dtype: DType]() -> Scalar[dtype]:
    """A sweep's unreachable cell, a gap layer's no path enters or a cell outside a band: 16 bits' 4096 above
    their least, so a move added to it stays inside them, and below every score they hold (see
    `fits_16_bits`); wider lanes' a quarter of their least, below every score `lane_bits` lets them hold."""
    comptime if dtype == DType.int16:
        return Scalar[dtype].min + 4096
    return Scalar[dtype].min // 4


def fits_16_bits[floored: Bool](reward: Int, dearest: Int, deficit: Int, rows: Int, columns: Int) -> Bool:
    """Whether every score of a sweep fits 16 bits, a pair earning at most `reward`, a move costing at most
    `dearest`, and no cell's best falling more than `deficit` below zero (see `straight_deficit`). None
    passes the reward of the shorter sequence matched throughout. A `floored` sweep's, a local alignment's,
    none falls further below zero than the dearest single move, as each cell takes the best of its moves
    from cells of zero or more; any other's no gap layer falls more than a move below its cell's deficit,
    nor a cell plus its pair's score. So every score stays above `unreachable`'s cell and a reward added to
    it, which no score falls to, and adding a move to one stays inside the lanes.

    The deficit once charged every letter of both the dearest move, and the unreachable cell sat a quarter
    of the way down, which sent a global sweep of two 1 kbp sequences to 32 bits."""
    var fits = reward * (min(rows, columns) + 1) < 32000 and dearest < 4000
    comptime if not floored:
        fits = fits and deficit + 2 * dearest + reward < 28000
    return fits


def lane_bits[floored: Bool](reward: Int, dearest: Int, deficit: Int, rows: Int, columns: Int) -> Int:
    """The narrowest lanes, 16, 32 or 64 bits, every score of a sweep fits (see `fits_16_bits`): wider ones'
    bounds a quarter of their range, their unreachable cell a quarter of the way down (see `unreachable`)."""
    if fits_16_bits[floored](reward, dearest, deficit, rows, columns):
        return 16
    var fits = reward * (min(rows, columns) + 1) < 1 << 30 and dearest < 1 << 27
    comptime if not floored:
        fits = fits and deficit + 2 * dearest < 1 << 28
    return 32 if fits else 64


@fieldwise_init
struct GapLanes[dtype: DType, width: Int](ImplicitlyCopyable):
    """What a gap scores in a sweep's lanes, its first letter and each further one, down the lanes, a gap
    of the rows' letters, and across them, of the columns', for each of two pieces."""

    var down_first: SIMD[Self.dtype, Self.width]
    var down_further: SIMD[Self.dtype, Self.width]
    var across_first: SIMD[Self.dtype, Self.width]
    var across_further: SIMD[Self.dtype, Self.width]
    var down_first2: SIMD[Self.dtype, Self.width]
    var down_further2: SIMD[Self.dtype, Self.width]
    var across_first2: SIMD[Self.dtype, Self.width]
    var across_further2: SIMD[Self.dtype, Self.width]

    @staticmethod
    def symmetric(first: Int, further: Int) -> Self:
        """One piece, the same both ways: a gap's first letter scoring `first`, each further `further`."""
        comptime Lanes = SIMD[Self.dtype, Self.width]
        return Self(
            Lanes(Scalar[Self.dtype](first)),
            Lanes(Scalar[Self.dtype](further)),
            Lanes(Scalar[Self.dtype](first)),
            Lanes(Scalar[Self.dtype](further)),
            Lanes(0),
            Lanes(0),
            Lanes(0),
            Lanes(0),
        )


@always_inline
def _reverse_copy_bytes(to: MutPointer[UInt8, _], source: ImmPointer[UInt8, _], count: Int):
    """Copies `source[0 ..< count]` in reverse order into `to[0 ..< count]` using 16-byte SIMD chunks."""
    comptime LANES = 16
    var i = 0
    while i + LANES <= count:
        var chunk = source.unsafe_offset(count - i - LANES).unsafe_load[width=LANES]()
        to.unsafe_offset(i).unsafe_store(chunk.reversed())
        i += LANES
    while i < count:
        to[unsafe_offset=i] = source[unsafe_offset=count - 1 - i]
        i += 1


def write_row_letters[width: Int](mut letters: List[UInt8], down: ImmSpan[UInt8, _], backward: Bool):
    """Writes `down`'s letters into `letters` in-place (reusing capacity when large enough), with a leading
    zero and `width` trailing zero pad bytes so no stale bytes from a taller strip remain."""
    var rows = len(down)
    var size = rows + 1 + width
    if len(letters) < size:
        letters.resize(unsafe_uninit_length=size)
    var to = letters.unsafe_ptr()
    var source = down.unsafe_ptr()
    to[unsafe_offset=0] = 0
    if backward:
        _reverse_copy_bytes(to.unsafe_offset(1), source, rows)
    elif rows > 0:
        unsafe_memcpy(dest=to.unsafe_offset(1), src=source, count=rows)
    unsafe_memset(to.unsafe_offset(rows + 1), UInt8(0), width)


def write_column_letters[width: Int](mut letters: List[UInt8], across: ImmSpan[UInt8, _], backward: Bool):
    """Writes `across`'s letters into `letters` in-place (reusing capacity when large enough), with `width`
    trailing zero pad bytes so no stale bytes from a wider area remain."""
    var columns = len(across)
    var size = columns + width
    if len(letters) < size:
        letters.resize(unsafe_uninit_length=size)
    var to = letters.unsafe_ptr()
    var source = across.unsafe_ptr()
    if backward:
        if columns > 0:
            unsafe_memcpy(dest=to, src=source, count=columns)
    else:
        _reverse_copy_bytes(to, source, columns)
    unsafe_memset(to.unsafe_offset(columns), UInt8(0), width)


@always_inline
def fill_buffer[dtype: DType](mut values: List[Scalar[dtype]], count: Int, value: Scalar[dtype]):
    """Fills `values[0 ..< count]` with `value`, reusing capacity when already large enough."""
    if len(values) < count:
        values.resize(unsafe_uninit_length=count)
    if count == 0:
        return
    var ptr = values.unsafe_ptr()
    if value == Scalar[dtype](0):
        unsafe_memset(ptr, UInt8(0), count)
    else:
        comptime LANES = 16
        var vec = SIMD[dtype, LANES](value)
        var i = 0
        while i + LANES <= count:
            ptr.unsafe_offset(i).unsafe_store(vec)
            i += LANES
        while i < count:
            ptr[unsafe_offset=i] = value
            i += 1


def row_letters[width: Int](down: ImmSpan[UInt8, _], backward: Bool = False) -> List[UInt8]:
    """The rows' letters as a sweep of `width` lanes loads them, row `i`'s at `i`, from one, so the cells of a
    diagonal from row `i` on read them from `i`; padded past the end by code zero, a letter of every table,
    whose cells nothing reads. A `backward` sequence is read from its end, its last letter the first row."""
    var rows = len(down)
    var letters = List[UInt8](unsafe_uninit_length=rows + 1 + width)
    write_row_letters[width](letters, down, backward)
    return letters^


def column_letters[width: Int](across: ImmSpan[UInt8, _], backward: Bool = False) -> List[UInt8]:
    """The columns' letters as a sweep of `width` lanes loads them, column `j`'s at `len(across) - j`, so the
    cells of diagonal `d` from row `i` on read them from `len(across) - d + i`; padded as `row_letters` pads.
    A `backward` sequence is read from its end, its last letter the first column."""
    var columns = len(across)
    var letters = List[UInt8](unsafe_uninit_length=columns + width)
    write_column_letters[width](letters, across, backward)
    return letters^


struct AntiDiagonals[dtype: DType, width: Int, pieces: Int = 1](Movable):
    """A sweep's letters (see `row_letters`, `column_letters`) and its cells on the diagonal it fills and the
    two before, each layer's cell on row `i` at `i`, with `width` places past the last row for a step's spare
    lanes.

    A sweep reads and writes them through `cells`: it fills a diagonal a step at a time (see
    `DiagonalCells.step`), writes its border cells after, which a step's spare lanes may have run over, and
    moves on (see `DiagonalCells.advance`)."""

    comptime Value = Scalar[Self.dtype]

    var letters: List[UInt8]
    var others: List[UInt8]
    var two_back: List[Self.Value]
    var one_back: List[Self.Value]
    var current: List[Self.Value]
    var deletes_back: List[Self.Value]
    """A gap of the rows' letters grows down the lanes, one of the columns' across diagonals."""
    var deletes: List[Self.Value]
    var inserts_back: List[Self.Value]
    var inserts: List[Self.Value]
    var deletes2_back: List[Self.Value]
    """The second piece's layers, empty with one."""
    var deletes2: List[Self.Value]
    var inserts2_back: List[Self.Value]
    var inserts2: List[Self.Value]

    def __init__(out self):
        """An empty sweep whose buffers grow on the first `reset_area` call."""
        self.letters = List[UInt8]()
        self.others = List[UInt8]()
        self.two_back = List[Self.Value]()
        self.one_back = List[Self.Value]()
        self.current = List[Self.Value]()
        self.deletes_back = List[Self.Value]()
        self.deletes = List[Self.Value]()
        self.inserts_back = List[Self.Value]()
        self.inserts = List[Self.Value]()
        self.deletes2_back = List[Self.Value]()
        self.deletes2 = List[Self.Value]()
        self.inserts2_back = List[Self.Value]()
        self.inserts2 = List[Self.Value]()

    def __init__(
        out self,
        down: ImmSpan[UInt8, _],
        across: ImmSpan[UInt8, _],
        gaps_fill: Self.Value,
        down_backward: Bool = False,
        across_backward: Bool = False,
    ):
        """A sweep of `down`'s letters as rows and `across`'s as columns, every cell zero and every gap
        layer's `gaps_fill`."""
        self.letters = row_letters[Self.width](down, down_backward)
        self.others = column_letters[Self.width](across, across_backward)
        var size = len(down) + 1 + Self.width
        comptime two = Self.pieces == 2
        self.two_back = List[Self.Value](length=size, fill=0)
        self.one_back = List[Self.Value](length=size, fill=0)
        self.current = List[Self.Value](length=size, fill=0)
        self.deletes_back = List[Self.Value](length=size, fill=gaps_fill)
        self.deletes = List[Self.Value](length=size, fill=gaps_fill)
        self.inserts_back = List[Self.Value](length=size, fill=gaps_fill)
        self.inserts = List[Self.Value](length=size, fill=gaps_fill)
        self.deletes2_back = List[Self.Value](length=size if two else 0, fill=gaps_fill)
        self.deletes2 = List[Self.Value](length=size if two else 0, fill=gaps_fill)
        self.inserts2_back = List[Self.Value](length=size if two else 0, fill=gaps_fill)
        self.inserts2 = List[Self.Value](length=size if two else 0, fill=gaps_fill)

    def reset_area(
        mut self,
        down: ImmSpan[UInt8, _],
        across: ImmSpan[UInt8, _],
        gaps_fill: Self.Value,
        down_backward: Bool = False,
        across_backward: Bool = False,
    ):
        """Re-prepare the sweep for a new area (`down` rows, `across` columns), reusing all buffer capacities.
        Every cell is zeroed and every gap layer is filled with `gaps_fill`, leaving no stale data from a larger
        previous area."""
        write_column_letters[Self.width](self.others, across, across_backward)
        self.reset_strip(down, gaps_fill, down_backward)

    def reset_strip(
        mut self,
        down: ImmSpan[UInt8, _],
        gaps_fill: Self.Value,
        down_backward: Bool = False,
    ):
        """Re-prepare the sweep for a new strip `down`, keeping `self.others` untouched and reusing all buffer
        capacities. Every cell is zeroed and every gap layer is filled with `gaps_fill`, leaving no stale data
        from a taller previous strip."""
        write_row_letters[Self.width](self.letters, down, down_backward)
        var size = len(down) + 1 + Self.width
        comptime two = Self.pieces == 2
        fill_buffer(self.two_back, size, Self.Value(0))
        fill_buffer(self.one_back, size, Self.Value(0))
        fill_buffer(self.current, size, Self.Value(0))
        fill_buffer(self.deletes_back, size, gaps_fill)
        fill_buffer(self.deletes, size, gaps_fill)
        fill_buffer(self.inserts_back, size, gaps_fill)
        fill_buffer(self.inserts, size, gaps_fill)
        comptime if two:
            fill_buffer(self.deletes2_back, size, gaps_fill)
            fill_buffer(self.deletes2, size, gaps_fill)
            fill_buffer(self.inserts2_back, size, gaps_fill)
            fill_buffer(self.inserts2, size, gaps_fill)

    def cells(mut self) -> DiagonalCells[Self.dtype, Self.width, Self.pieces, origin_of(self)]:
        """The diagonals as a sweep's steps read and write them, held in registers, the sweep's buffers kept
        alive for as long as they are used (see `DiagonalCells`)."""
        return DiagonalCells[Self.dtype, Self.width, Self.pieces, origin_of(self)](self)


struct DiagonalCells[dtype: DType, width: Int, pieces: Int, origin: MutOrigin](
    ImplicitlyCopyable, TrivialRegisterPassable
):
    """An `AntiDiagonals`' letters and cells as its sweep reads and writes them, in registers rather than
    read through the sweep at every step: each layer's cell on row `i` of the diagonal being filled, and
    of the two before, `i` places on (see `AntiDiagonals.cells`)."""

    comptime Lanes = SIMD[Self.dtype, Self.width]
    comptime Cells = MutPointer[Scalar[Self.dtype], Self.origin]

    var letters: MutPointer[UInt8, Self.origin]
    var others: MutPointer[UInt8, Self.origin]
    var two_back: Self.Cells
    var one_back: Self.Cells
    var current: Self.Cells
    var deletes_back: Self.Cells
    var deletes: Self.Cells
    var inserts_back: Self.Cells
    var inserts: Self.Cells
    var deletes2_back: Self.Cells
    var deletes2: Self.Cells
    var inserts2_back: Self.Cells
    var inserts2: Self.Cells

    def __init__(out self, mut sweep: AntiDiagonals[Self.dtype, Self.width, Self.pieces]):
        """`sweep`'s buffers as they stand, its diagonal one the one before the first it fills."""
        self.letters = sweep.letters.unsafe_ptr().unsafe_origin_cast[Self.origin]()
        self.others = sweep.others.unsafe_ptr().unsafe_origin_cast[Self.origin]()
        self.two_back = sweep.two_back.unsafe_ptr().unsafe_origin_cast[Self.origin]()
        self.one_back = sweep.one_back.unsafe_ptr().unsafe_origin_cast[Self.origin]()
        self.current = sweep.current.unsafe_ptr().unsafe_origin_cast[Self.origin]()
        self.deletes_back = sweep.deletes_back.unsafe_ptr().unsafe_origin_cast[Self.origin]()
        self.deletes = sweep.deletes.unsafe_ptr().unsafe_origin_cast[Self.origin]()
        self.inserts_back = sweep.inserts_back.unsafe_ptr().unsafe_origin_cast[Self.origin]()
        self.inserts = sweep.inserts.unsafe_ptr().unsafe_origin_cast[Self.origin]()
        self.deletes2_back = sweep.deletes2_back.unsafe_ptr().unsafe_origin_cast[Self.origin]()
        self.deletes2 = sweep.deletes2.unsafe_ptr().unsafe_origin_cast[Self.origin]()
        self.inserts2_back = sweep.inserts2_back.unsafe_ptr().unsafe_origin_cast[Self.origin]()
        self.inserts2 = sweep.inserts2.unsafe_ptr().unsafe_origin_cast[Self.origin]()

    @always_inline
    def step[
        compared: Bool, //, local: Bool = False, transposed: Bool = False
    ](
        self,
        row: Int,
        lag: Int,
        substitute: SubstitutionLanes[Self.width, Self.dtype, compared],
        gaps: GapLanes[Self.dtype, Self.width],
    ) -> Self.Lanes:
        """The cells on rows `row ..< row + width` of the diagonal `columns - lag`, stored, their scores
        returned: a local alignment's floored at zero, and with `transposed` the table's row the columns'
        letter."""
        var above = self.one_back.unsafe_offset(row - 1).unsafe_load[width=Self.width]()
        var left = self.one_back.unsafe_offset(row).unsafe_load[width=Self.width]()
        var above_left = self.two_back.unsafe_offset(row - 1).unsafe_load[width=Self.width]()
        var mine = self.letters.unsafe_offset(row).unsafe_load[width=Self.width]()
        var theirs = self.others.unsafe_offset(lag + row).unsafe_load[width=Self.width]()
        # `gotoh_lanes` in its two parts, each gap layer loaded where it is used, and a table's pair scored
        # after both, a comparison's before: with the layers loaded up front and the cell taken whole, LLVM
        # scheduled the loop 2 to 5% slower on the M2, and a comparison scored last 2% slower.
        var pair = Self.Lanes(0)
        comptime if compared:
            pair = substitute(theirs, mine) if transposed else substitute(mine, theirs)
        var deletion = gap_layer(
            above,
            self.deletes_back.unsafe_offset(row - 1).unsafe_load[width=Self.width](),
            gaps.down_first,
            gaps.down_further,
        )
        var insertion = gap_layer(
            left,
            self.inserts_back.unsafe_offset(row).unsafe_load[width=Self.width](),
            gaps.across_first,
            gaps.across_further,
        )
        comptime if not compared:
            pair = substitute(theirs, mine) if transposed else substitute(mine, theirs)
        var score = best_move[local and Self.pieces == 1](above_left + pair, deletion, insertion)
        self.deletes.unsafe_offset(row).unsafe_store(deletion)
        self.inserts.unsafe_offset(row).unsafe_store(insertion)
        comptime if Self.pieces == 2:
            var deletion2 = gap_layer(
                above,
                self.deletes2_back.unsafe_offset(row - 1).unsafe_load[width=Self.width](),
                gaps.down_first2,
                gaps.down_further2,
            )
            var insertion2 = gap_layer(
                left,
                self.inserts2_back.unsafe_offset(row).unsafe_load[width=Self.width](),
                gaps.across_first2,
                gaps.across_further2,
            )
            score = max(score, max(deletion2, insertion2))
            comptime if local:
                score = max(score, Self.Lanes(0))
            self.deletes2.unsafe_offset(row).unsafe_store(deletion2)
            self.inserts2.unsafe_offset(row).unsafe_store(insertion2)
        self.current.unsafe_offset(row).unsafe_store(score)
        return score

    @always_inline
    def filled(self, row: Int) -> Scalar[Self.dtype]:
        """The cell on `row` of the diagonal filled last, which past its rows is anything."""
        return self.one_back[unsafe_offset=row]

    @always_inline
    def advance(mut self):
        """On to the next diagonal: the one filled is the one before it, and the oldest's buffers hold the
        next."""
        var oldest = self.two_back
        self.two_back = self.one_back
        self.one_back = self.current
        self.current = oldest
        var deletes = self.deletes_back
        self.deletes_back = self.deletes
        self.deletes = deletes
        var inserts = self.inserts_back
        self.inserts_back = self.inserts
        self.inserts = inserts
        comptime if Self.pieces == 2:
            var deletes2 = self.deletes2_back
            self.deletes2_back = self.deletes2
            self.deletes2 = deletes2
            var inserts2 = self.inserts2_back
            self.inserts2_back = self.inserts2
            self.inserts2 = inserts2
