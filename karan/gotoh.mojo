"""Gotoh's affine-gap alignment under a substitution table, on the host.

Each cell of the matrix, `row` letters of the first sequence against `column` of the second, keeps three
scores (Gotoh 1982): the best alignment of those prefixes, the best ending in a deletion, a run of the
first sequence's letters against gaps, and the best ending in an insertion, a run of the second's. A gap
of `k` letters scores `open + (k - 1) extend`, both negative.

`serial_align` stores the three layers of the whole matrix and walks back through them. `linear_path`
keeps two rows: it splits a rectangle at its middle row, sweeps each half toward the cut, joins them
where an optimal path crosses (Hirschberg 1975), in the aligning layer or inside a deletion that
straddles the cut (Myers and Miller 1988), and solves rectangles small enough outright.

Of equally good moves into a cell the walk takes aligning, then deleting, then inserting, and a gap run
opening before one extending: every walk here, and the device's, decides a cell by `decide` and moves by
`advance`, so they agree. A path walks all three layers, so the score it reports is the one it realizes.
"""

from std.atomic import Atomic

from .anti_diagonals import AntiDiagonals, GapLanes, fits_16_bits, gotoh_lanes, straight_deficit, strip_rows
from .cigar import CigarWriter
from .common import GAP_BYTE, NEGATIVE_INFINITY, SubstitutionDType, SymbolDType, next_share, spread
from .errors import AlignmentError, ErrorKind
from .substitutions import SubstitutionLookup, table_extremes

# region The recurrence


@fieldwise_init
struct AlignmentMode(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Global, both sequences end to end, or local, any part of each, every cell's score floored at zero."""

    var kind: UInt8

    comptime GLOBAL = Self(0)
    comptime LOCAL = Self(1)


@fieldwise_init
struct AffineGapCosts(ImplicitlyCopyable, TrivialRegisterPassable):
    """A gap's scores: `open` for its first letter, `extend` for each further one, neither above zero."""

    var open: Int32
    var extend: Int32

    @staticmethod
    def checked(open: Int32, extend: Int32) raises AlignmentError -> Self:
        """These scores, refused when a gap's first letter would score more than a further one, or a letter
        of a gap would score more than nothing."""
        if open > extend:
            raise AlignmentError(ErrorKind.INVALID_SCORING, "a gap's first letter scoring above a further one")
        if extend > 0:
            raise AlignmentError(ErrorKind.INVALID_SCORING, "a gap that earns")
        return Self(open, extend)

    @always_inline
    def run(self, length: Int) -> Int32:
        """A gap of `length` letters, nothing for none."""
        return 0 if length == 0 else self.open + Int32(length - 1) * self.extend


@fieldwise_init
struct Layer(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """One of a cell's three scores, or the one a walk back is in: aligning a pair of letters, deleting
    (inside a run of the first sequence's letters) or inserting (the second's)."""

    var kind: UInt8

    comptime ALIGNING = Self(0)
    comptime DELETING = Self(1)
    comptime INSERTING = Self(2)


@fieldwise_init
struct GapRun(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Whether a gap run is opened at a cell or extends one already open: a run opened on a tie."""

    var kind: UInt8

    comptime OPENS = Self(0)
    comptime EXTENDS = Self(1)


@fieldwise_init
struct Cell(ImplicitlyCopyable, TrivialRegisterPassable):
    """A cell's three scores: its best, its best ending in a deletion, and in an insertion."""

    var score: Int32
    var deletion: Int32
    var insertion: Int32


@fieldwise_init
struct Step(ImplicitlyCopyable, TrivialRegisterPassable):
    """A step back: `-1` or `0` along each sequence, a `0` a gap in it, and the layer it lands in."""

    var row_advance: Int
    var column_advance: Int
    var lands_in: Layer


@always_inline
def gotoh_cell[
    mode: AlignmentMode
](
    above_left: Int32,
    above: Int32,
    above_delete: Int32,
    left: Int32,
    left_insert: Int32,
    substitution: Int32,
    gaps: AffineGapCosts,
) -> Cell:
    """A cell from its neighbours' scores and its pair's `substitution` (see `anti_diagonals.gotoh_lanes`)."""
    var found = gotoh_lanes[DType.int32, 1, mode == AlignmentMode.LOCAL](
        above_left, above, above_delete, left, left_insert, substitution, gaps.open, gaps.extend, gaps.open, gaps.extend
    )
    return Cell(found[0], found[1], found[2])


@always_inline
def beats(score: Int32, place: Int64, best: Int32, best_place: Int64) -> Bool:
    """Whether a local alignment's end scoring `score` at `place` displaces the best so far: a higher score,
    or an equal one above zero at an earlier place. The host's scans and the device's reductions all ask
    this, so they pick the same end."""
    return score > best or (score == best and score != 0 and place < best_place)


@fieldwise_init
struct Decision(ImplicitlyCopyable, TrivialRegisterPassable):
    """What a walk back needs of a cell, in four bits, as the device packs them eight to a word: the layer
    its score came from in the low two, `ENDS` where a local path starts, and whether its deletion and its
    insertion extend a run, bits 2 and 3."""

    var code: UInt8

    comptime ENDS = UInt8(3)
    """The low two bits of a local cell whose score fell to zero, where its path starts."""

    @staticmethod
    @always_inline
    def of(source: UInt8, deletion: GapRun, insertion: GapRun) -> Self:
        """A decision from its source's two bits and its two runs."""
        return Self(source | (deletion.kind << 2) | (insertion.kind << 3))

    @always_inline
    def ends(self) -> Bool:
        """Whether a local path starts here, its score fallen to zero."""
        return (self.code & 3) == Self.ENDS

    @always_inline
    def source(self) -> Layer:
        """The layer the cell's score came from, which a walk asks only of a cell where no path starts."""
        return Layer(self.code & 3)

    @always_inline
    def deletion(self) -> GapRun:
        return GapRun((self.code >> 2) & 1)

    @always_inline
    def insertion(self) -> GapRun:
        return GapRun((self.code >> 3) & 1)


@always_inline
def decide[mode: AlignmentMode](cell: Cell, aligned: Int32, above: Cell, left: Cell, gaps: AffineGapCosts) -> Decision:
    """`cell`'s decision, from its scores, `aligned` (the cell above and left plus its pair's score), and the
    cells above and to the left. A run extends only where extending scores strictly more than opening."""
    var deletion = GapRun.EXTENDS if above.deletion + gaps.extend > above.score + gaps.open else GapRun.OPENS
    var insertion = GapRun.EXTENDS if left.insertion + gaps.extend > left.score + gaps.open else GapRun.OPENS
    var source: UInt8
    if mode == AlignmentMode.LOCAL and cell.score <= 0:
        source = Decision.ENDS
    elif cell.score == aligned:
        source = Layer.ALIGNING.kind
    elif cell.score == cell.deletion:
        source = Layer.DELETING.kind
    else:
        source = Layer.INSERTING.kind
    return Decision.of(source, deletion, insertion)


@always_inline
def advance(state: Layer, decision: Decision) -> Step:
    """The step back from a cell whose decision is `decision`, in layer `state`. From the aligning layer it
    follows the cell's source, entering a gap run and taking its first step at once."""
    var layer = decision.source() if state == Layer.ALIGNING else state
    if layer == Layer.DELETING:
        return Step(-1, 0, Layer.DELETING if decision.deletion() == GapRun.EXTENDS else Layer.ALIGNING)
    if layer == Layer.INSERTING:
        return Step(0, -1, Layer.INSERTING if decision.insertion() == GapRun.EXTENDS else Layer.ALIGNING)
    return Step(-1, -1, Layer.ALIGNING)


@fieldwise_init
struct GappedAlignment(Copyable, Movable):
    """An alignment as its score and its two gapped rows, one column a letter or a gap of each."""

    var score: Int32
    var first_gapped: String
    var second_gapped: String

    def cigar(self, eqx: Bool = True) -> String:
        """The rows as a CIGAR, the first sequence the reference: `=` a match and `X` a substitution, or `M`
        for both without `eqx`, `D` a letter of the first alone and `I` one of the second."""
        var top = self.first_gapped.as_bytes()
        var bottom = self.second_gapped.as_bytes()
        # A run of `n` columns writes its digits and a letter, no more than `2 n` bytes.
        var writer = CigarWriter(2 * len(top) + 1)
        for column in range(len(top)):
            var letter = UInt8(ord("M"))
            if top[column] == GAP_BYTE:
                letter = UInt8(ord("I"))
            elif bottom[column] == GAP_BYTE:
                letter = UInt8(ord("D"))
            elif eqx:
                letter = UInt8(ord("=")) if top[column] == bottom[column] else UInt8(ord("X"))
            writer.add(letter, 1)
        return writer^.finish()


# endregion The recurrence

# region The whole matrix


trait CellLayout(ImplicitlyCopyable):
    """Where cell `(row, column)` of stored layers sits in each layer."""

    def index(self, row: Int, column: Int) -> Int:
        ...


@fieldwise_init
struct RowMajor(CellLayout, TrivialRegisterPassable):
    """Row after row, `stride` cells each."""

    var stride: Int

    @always_inline
    def index(self, row: Int, column: Int) -> Int:
        return row * self.stride + column


@fieldwise_init
struct RollingRows(CellLayout, TrivialRegisterPassable):
    """Two rows of `stride` cells taking turns, a linear-space sweep's: the row being filled and the one above."""

    var stride: Int

    @always_inline
    def index(self, row: Int, column: Int) -> Int:
        return (row & 1) * self.stride + column


comptime BAND_PADDING = 2
"""Cells kept either side of each anti-diagonal's band in `AntiDiagonalMajor`, read as unreachable, so a step
and a walk read past a band's edge unchecked."""


@fieldwise_init
struct AntiDiagonalMajor(CellLayout, TrivialRegisterPassable):
    """Anti-diagonal after anti-diagonal, each a band of rows from `lows[d]`, its padding from `starts[d]`."""

    var starts: MutPointer[Int, MutUntrackedOrigin]
    var lows: MutPointer[Int, MutUntrackedOrigin]

    @always_inline
    def index(self, row: Int, column: Int) -> Int:
        var diagonal = row + column
        return self.starts[unsafe_offset=diagonal] + BAND_PADDING + row - self.lows[unsafe_offset=diagonal]


@fieldwise_init
struct SweepHalf(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Which way a sweep reads its rectangle: from its top left, or from its bottom right with both sequences
    read backward, which is how a linear-space split sweeps its lower half toward the cut."""

    var kind: UInt8

    comptime FORWARD = Self(0)
    comptime REVERSE = Self(1)


def fill_rows[
    mode: AlignmentMode, half: SweepHalf, Layout: CellLayout
](
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet_size: Int,
    gaps: AffineGapCosts,
    top: GapRun,
    layout: Layout,
    scores: MutSpan[Int32, _],
    deletes: MutSpan[Int32, _],
    inserts: MutSpan[Int32, _],
) -> Tuple[Int32, Int, Int]:
    """The three layers of `first`'s letters (the rows) against `second`'s (the columns), row by row where
    `layout` keeps them, read from their ends for the `REVERSE` half; for a local alignment the best cell,
    the first by row then column, as its score, row and column.

    A global alignment's borders are gaps from the corner, the first column's opened above it already when
    `top` extends a run into it. Its first row's deletion layer reads one more opening, so a deletion from
    there pays one; nothing reads the first column's deletion layer or the first row's insertion layer.
    A local alignment's borders are zero."""
    var rows = len(first)
    var columns = len(second)
    comptime local = mode == AlignmentMode.LOCAL
    comptime backward = half == SweepHalf.REVERSE
    var opening = gaps.open + gaps.extend
    # Every index below lies inside the layers `layout` spans: unchecked.
    var score_at = scores.unsafe_ptr()
    var delete_at = deletes.unsafe_ptr()
    var insert_at = inserts.unsafe_ptr()
    var table = substitutions.unsafe_ptr()
    var row_letters = first.unsafe_ptr()
    var column_letters = second.unsafe_ptr()

    for column in range(columns + 1):
        var cell = layout.index(0, column)
        var border = Int32(0) if local else gaps.run(column)
        score_at[unsafe_offset=cell] = border
        delete_at[unsafe_offset=cell] = border + opening
        insert_at[unsafe_offset=cell] = 0

    var best = Int32(0)
    var best_row = 0
    var best_column = 0
    for row in range(1, rows + 1):
        var border = Int32(0)
        comptime if not local:
            border = Int32(row) * gaps.extend if top == GapRun.EXTENDS else gaps.run(row)
        var first_cell = layout.index(row, 0)
        score_at[unsafe_offset=first_cell] = border
        delete_at[unsafe_offset=first_cell] = border
        insert_at[unsafe_offset=first_cell] = border + opening
        var table_row = table.unsafe_offset(
            Int(row_letters[unsafe_offset=rows - row if backward else row - 1]) * alphabet_size
        )
        for column in range(1, columns + 1):
            var cell = layout.index(row, column)
            var above = layout.index(row - 1, column)
            var letter = Int(column_letters[unsafe_offset=columns - column if backward else column - 1])
            var filled = gotoh_cell[mode](
                score_at[unsafe_offset=above - 1],
                score_at[unsafe_offset=above],
                delete_at[unsafe_offset=above],
                score_at[unsafe_offset=cell - 1],
                insert_at[unsafe_offset=cell - 1],
                Int32(table_row[unsafe_offset=letter]),
                gaps,
            )
            score_at[unsafe_offset=cell] = filled.score
            delete_at[unsafe_offset=cell] = filled.deletion
            insert_at[unsafe_offset=cell] = filled.insertion
            comptime if local:
                if filled.score > best:
                    best = filled.score
                    best_row = row
                    best_column = column
    return (best, best_row, best_column)


def walk[
    mode: AlignmentMode, Layout: CellLayout, F: def(Int, Int, Step) -> None
](
    scores: ImmSpan[Int32, _],
    deletes: ImmSpan[Int32, _],
    inserts: ImmSpan[Int32, _],
    layout: Layout,
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet_size: Int,
    gaps: AffineGapCosts,
    from_row: Int,
    from_column: Int,
    state: Layer,
    taken: F,
) -> Tuple[Int, Int]:
    """Walks back over stored layers from `(from_row, from_column)` in `state`, handing each step to `taken`
    with the cell it leaves, to the first row or column, or for a local alignment to the cell its path
    starts at; returns where it stopped."""
    var row = from_row
    var column = from_column
    var layer = state

    @always_inline
    def cell_at(index: Int) {imm scores, imm deletes, imm inserts} -> Cell:
        return Cell(scores[index], deletes[index], inserts[index])

    while row > 0 and column > 0:
        var here = layout.index(row, column)
        var pair = Int32(substitutions[Int(first[row - 1]) * alphabet_size + Int(second[column - 1])])
        var decision = decide[mode](
            cell_at(here),
            scores[layout.index(row - 1, column - 1)] + pair,
            cell_at(layout.index(row - 1, column)),
            cell_at(layout.index(row, column - 1)),
            gaps,
        )
        comptime if mode == AlignmentMode.LOCAL:
            if layer == Layer.ALIGNING and decision.ends():
                break
        var step = advance(layer, decision)
        taken(row, column, step)
        row += step.row_advance
        column += step.column_advance
        layer = step.lands_in
    return (row, column)


def reconstruct[
    mode: AlignmentMode, Layout: CellLayout
](
    scores: ImmSpan[Int32, _],
    deletes: ImmSpan[Int32, _],
    inserts: ImmSpan[Int32, _],
    layout: Layout,
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet_size: Int,
    from_row: Int,
    from_column: Int,
    alphabet: String,
    gaps: AffineGapCosts,
) -> Tuple[String, String]:
    """The gapped rows of the path `walk` takes back from `(from_row, from_column)`; a global one's rest, to
    the corner, gaps against the letters left."""
    var letters = alphabet.as_bytes()
    var top = List[UInt8]()
    var bottom = List[UInt8]()

    def taken(row: Int, column: Int, step: Step) {mut top, mut bottom, imm letters, imm first, imm second}:
        top.append(letters[Int(first[row - 1])] if step.row_advance != 0 else GAP_BYTE)
        bottom.append(letters[Int(second[column - 1])] if step.column_advance != 0 else GAP_BYTE)

    var stop = walk[mode](
        scores,
        deletes,
        inserts,
        layout,
        first,
        second,
        substitutions,
        alphabet_size,
        gaps,
        from_row,
        from_column,
        Layer.ALIGNING,
        taken,
    )
    comptime if mode == AlignmentMode.GLOBAL:
        for row in range(stop[0], 0, -1):
            top.append(letters[Int(first[row - 1])])
            bottom.append(GAP_BYTE)
        for column in range(stop[1], 0, -1):
            top.append(GAP_BYTE)
            bottom.append(letters[Int(second[column - 1])])
    top.reverse()
    bottom.reverse()
    return (String(unsafe_from_utf8=top), String(unsafe_from_utf8=bottom))


def serial_align[
    mode: AlignmentMode
](
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet_size: Int,
    gaps: AffineGapCosts,
    alphabet: String,
) -> GappedAlignment:
    """An optimal alignment over the whole matrix's three layers: a global one from the corner, a local one
    from its best cell."""
    var layout = RowMajor(len(second) + 1)
    var cells = (len(first) + 1) * (len(second) + 1)
    # The fill writes every cell, borders included.
    var scores = List[Int32](unsafe_uninit_length=cells)
    var deletes = List[Int32](unsafe_uninit_length=cells)
    var inserts = List[Int32](unsafe_uninit_length=cells)
    var best = fill_rows[mode, SweepHalf.FORWARD](
        first, second, substitutions, alphabet_size, gaps, GapRun.OPENS, layout, scores, deletes, inserts
    )
    var end_row = best[1] if mode == AlignmentMode.LOCAL else len(first)
    var end_column = best[2] if mode == AlignmentMode.LOCAL else len(second)
    var rows = reconstruct[mode](
        scores,
        deletes,
        inserts,
        layout,
        first,
        second,
        substitutions,
        alphabet_size,
        end_row,
        end_column,
        alphabet,
        gaps,
    )
    return GappedAlignment(scores[layout.index(end_row, end_column)], rows[0], rows[1])


# endregion The whole matrix

# region Linear space


@fieldwise_init
struct Rectangle(ImplicitlyCopyable, TrivialRegisterPassable):
    """Rows `row_from ..< row_to` of the first sequence against columns `column_from ..< column_to` of the second."""

    var row_from: Int
    var row_to: Int
    var column_from: Int
    var column_to: Int

    @always_inline
    def height(self) -> Int:
        return self.row_to - self.row_from

    @always_inline
    def width(self) -> Int:
        return self.column_to - self.column_from

    @always_inline
    def middle(self) -> Int:
        """The row a split cuts at."""
        return (self.row_from + self.row_to) // 2


@fieldwise_init
struct Frame(ImplicitlyCopyable, TrivialRegisterPassable):
    """A rectangle a linear-space traceback still has to solve, and whether a deletion run is already open
    across its top edge, and across its bottom edge, where a split cut inside one."""

    var area: Rectangle
    var top: GapRun
    var bottom: GapRun

    @always_inline
    def solved_outright(self, leaf_cells: Int) -> Bool:
        """Whether this frame is solved over its whole matrix rather than split: too narrow or too short to
        split, or holding no more than `leaf_cells` cells."""
        var area = self.area
        return area.width() == 0 or area.height() <= 2 or (area.height() + 1) * (area.width() + 1) <= leaf_cells

    def halves(self, cut: Cut) -> Tuple[Frame, Frame]:
        """The two frames on either side of `cut` at the middle row, the upper first."""
        var area = self.area
        var middle = area.middle()
        var column = area.column_from + cut.offset
        var shared = GapRun.EXTENDS if cut.in_deletion else GapRun.OPENS
        return (
            Frame(Rectangle(area.row_from, middle, area.column_from, column), self.top, shared),
            Frame(Rectangle(middle, area.row_to, column, area.column_to), shared, self.bottom),
        )


@fieldwise_init
struct Cut(ImplicitlyCopyable, TrivialRegisterPassable):
    """Where an optimal path crosses a split's middle row: `offset` columns into its frame, and whether
    inside a deletion that straddles it."""

    var offset: Int
    var in_deletion: Bool

    @staticmethod
    @always_inline
    def choosing(aligned: Int32, aligned_offset: Int, straddling: Int32, straddling_offset: Int) -> Self:
        """The better of the two crossings, the aligning layer's on a tie."""
        if straddling > aligned:
            return Self(straddling_offset, True)
        return Self(aligned_offset, False)


def best_cut(
    forward_scores: ImmSpan[Int32, _],
    forward_deletes: ImmSpan[Int32, _],
    reverse_scores: ImmSpan[Int32, _],
    reverse_deletes: ImmSpan[Int32, _],
    width: Int,
    gaps: AffineGapCosts,
) -> Cut:
    """The cut joining the two halves' last rows best, the first column on a tie: either the path crosses in
    the aligning layer, or a deletion straddles the cut, whose opening both halves charged, one of them
    refunded."""
    var aligned = Int32.min
    var aligned_offset = 0
    var straddling = Int32.min
    var straddling_offset = 0
    var refund = gaps.extend - gaps.open
    for offset in range(width + 1):
        var through = forward_scores[offset] + reverse_scores[width - offset]
        if offset == 0 or through > aligned:
            aligned = through
            aligned_offset = offset
        var across = forward_deletes[offset] + reverse_deletes[width - offset] + refund
        if offset == 0 or across > straddling:
            straddling = across
            straddling_offset = offset
    return Cut.choosing(aligned, aligned_offset, straddling, straddling_offset)


struct RowPath(Movable):
    """An alignment as the column it leaves each row at, `columns[row]` for `row` in `0 ... rows`, and the layer
    it enters each row in, `layers[row]` for `row` in `1 ... rows`: aligning, or deleting the row's letter."""

    var columns: List[Int32]
    var layers: List[Layer]

    def __init__(out self, rows: Int):
        """A path over `rows` rows, every row's place still to be written."""
        self.columns = List[Int32](length=rows + 1, fill=0)
        self.layers = List[Layer](length=rows + 1, fill=Layer.ALIGNING)

    def view(mut self) -> PathView:
        """Where frames write their rows' places, each its own rows, from any thread."""
        return PathView(
            self.columns.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            self.layers.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        )

    def score(
        self,
        first: ImmSpan[Scalar[SymbolDType], _],
        second: ImmSpan[Scalar[SymbolDType], _],
        substitutions: ImmSpan[Scalar[SubstitutionDType], _],
        alphabet_size: Int,
        gaps: AffineGapCosts,
    ) -> Int32:
        """What the path over all of `first`'s rows scores, read off it in one pass."""
        var total = Int32(0)
        var deleting = False
        var inserting = False

        @always_inline
        def insert(mut total: Int32, mut deleting: Bool, mut inserting: Bool) {imm gaps}:
            total += gaps.extend if inserting else gaps.open
            inserting = True
            deleting = False

        for _ in range(Int(self.columns[0])):
            insert(total, deleting, inserting)
        for row in range(1, len(first) + 1):
            var column = Int(self.columns[row - 1])
            if self.layers[row] == Layer.DELETING:
                total += gaps.extend if deleting else gaps.open
                deleting = True
                inserting = False
            else:
                total += Int32(substitutions[Int(first[row - 1]) * alphabet_size + Int(second[column])])
                column += 1
                deleting = False
                inserting = False
            for _ in range(column, Int(self.columns[row])):
                insert(total, deleting, inserting)
        return total

    def gapped(
        self,
        first: ImmSpan[Scalar[SymbolDType], _],
        second: ImmSpan[Scalar[SymbolDType], _],
        alphabet: String,
        mode: AlignmentMode,
        from_row: Int,
        to_row: Int,
    ) -> Tuple[String, String]:
        """The gapped rows of the path over rows `from_row + 1 ... to_row`; a global path's first starts with
        the insertions before its first row."""
        var letters = alphabet.as_bytes()
        var cap = len(first) + len(second)
        var top = List[UInt8](capacity=cap)
        var bottom = List[UInt8](capacity=cap)
        if mode == AlignmentMode.GLOBAL:
            for column in range(Int(self.columns[0])):
                top.append(GAP_BYTE)
                bottom.append(letters[Int(second[column])])
        for row in range(from_row + 1, to_row + 1):
            var column = Int(self.columns[row - 1])
            top.append(letters[Int(first[row - 1])])
            if self.layers[row] == Layer.DELETING:
                bottom.append(GAP_BYTE)
            else:
                bottom.append(letters[Int(second[column])])
                column += 1
            for inserted in range(column, Int(self.columns[row])):
                top.append(GAP_BYTE)
                bottom.append(letters[Int(second[inserted])])
        return (String(unsafe_from_utf8=top), String(unsafe_from_utf8=bottom))


@fieldwise_init
struct PathView(ImplicitlyCopyable, TrivialRegisterPassable):
    """A `RowPath`'s rows, written in place."""

    var columns: MutPointer[Int32, MutUntrackedOrigin]
    var layers: MutPointer[Layer, MutUntrackedOrigin]

    @always_inline
    def leaves(self, row: Int, column: Int):
        """The path leaves `row` at `column`."""
        self.columns[unsafe_offset=row] = Int32(column)

    @always_inline
    def enters(self, row: Int, layer: Layer):
        """The path enters `row` in `layer`."""
        self.layers[unsafe_offset=row] = layer


def _solve_outright_into(
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    frame: Frame,
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet_size: Int,
    gaps: AffineGapCosts,
    path: PathView,
    mut scores: List[Int32],
    mut deletes: List[Int32],
    mut inserts: List[Int32],
):
    """Solves `frame` over its whole matrix reusing caller-owned layer buffers, writing its rows to `path`."""
    var area = frame.area
    var layout = RowMajor(area.width() + 1)
    var cells = (area.height() + 1) * (area.width() + 1)
    if len(scores) < cells:
        scores.resize(unsafe_uninit_length=cells)
        deletes.resize(unsafe_uninit_length=cells)
        inserts.resize(unsafe_uninit_length=cells)
    var rows = first[area.row_from : area.row_to]
    var columns = second[area.column_from : area.column_to]
    _ = fill_rows[AlignmentMode.GLOBAL, SweepHalf.FORWARD](
        rows, columns, substitutions, alphabet_size, gaps, frame.top, layout, scores, deletes, inserts
    )

    # A step along a row writes nothing: only a step down a row does.
    def record(row: Int, column: Int, step: Step) {imm path, imm area}:
        if step.row_advance == 0:
            return
        path.enters(area.row_from + row, Layer.ALIGNING if step.column_advance != 0 else Layer.DELETING)
        path.leaves(area.row_from + row - 1, area.column_from + column + step.column_advance)

    # A deletion open across the bottom edge was the split's finding: the walk leaves deleting.
    var stop = walk[AlignmentMode.GLOBAL](
        scores,
        deletes,
        inserts,
        layout,
        rows,
        columns,
        substitutions,
        alphabet_size,
        gaps,
        area.height(),
        area.width(),
        Layer.DELETING if frame.bottom == GapRun.EXTENDS else Layer.ALIGNING,
        record,
    )
    for row in range(stop[0], 0, -1):
        path.enters(area.row_from + row, Layer.DELETING)
        path.leaves(area.row_from + row - 1, area.column_from + stop[1])


def solve_outright(
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    frame: Frame,
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet_size: Int,
    gaps: AffineGapCosts,
    path: PathView,
):
    """Solves `frame` over its whole matrix and writes its rows' places on `path`: where it leaves each of its
    rows but the last, and the layer it enters each but the first, so frames side by side share no row."""
    var scores = List[Int32]()
    var deletes = List[Int32]()
    var inserts = List[Int32]()
    _solve_outright_into(first, second, frame, substitutions, alphabet_size, gaps, path, scores, deletes, inserts)


comptime SWEEP_LANES = 16
"""Cells a vector sweep fills at once in 32-bit lanes; twice that in 16-bit ones."""

comptime VECTOR_SWEEP_ROWS = 2 * SWEEP_LANES
"""Rows from which a half is swept by anti-diagonal in lanes: fewer would leave lanes idle."""


struct RollingBands(Movable):
    """Two rows of each of the three layers for scalar sweeps (see `RollingRows`), plus reusable anti-diagonal
    sweep workspaces for vector half-sweeps across Hirschberg splits."""

    var scores: List[Int32]
    var deletes: List[Int32]
    var inserts: List[Int32]
    var sweep16: AntiDiagonals[DType.int16, 2 * SWEEP_LANES]
    var sweep32: AntiDiagonals[DType.int32, SWEEP_LANES]

    def __init__(out self, columns: Int):
        """Room for frames up to `columns` wide; every entry is written before it is read.
        Vector sweep buffers start empty and grow on demand."""
        self.scores = List[Int32](unsafe_uninit_length=2 * (columns + 1))
        self.deletes = List[Int32](unsafe_uninit_length=2 * (columns + 1))
        self.inserts = List[Int32](unsafe_uninit_length=2 * (columns + 1))
        self.sweep16 = AntiDiagonals[DType.int16, 2 * SWEEP_LANES]()
        self.sweep32 = AntiDiagonals[DType.int32, SWEEP_LANES]()


def vector_sweep_bands_into[
    half: SweepHalf, dtype: DType, width: Int
](
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    area: Rectangle,
    entering: GapRun,
    lookup: SubstitutionLookup,
    gaps: AffineGapCosts,
    mut sweep: AntiDiagonals[dtype, width],
    last_scores: MutSpan[Int32, _],
    last_deletes: MutSpan[Int32, _],
):
    """The last row of `area` toward its cut, its scores and deletion layer, as `fill_rows` gives them,
    swept by anti-diagonal `width` cells at a time in lanes of `dtype` (see `anti_diagonals`): each
    diagonal's cell on the last row taken as the diagonal passes it. `entering` opens a deletion run above
    the first row."""
    comptime Value = Scalar[dtype]
    comptime backward = half == SweepHalf.REVERSE
    var rows = area.height()
    var columns = area.width()
    var open = Int(gaps.open)
    var extend = Int(gaps.extend)

    @always_inline
    def top_border(column: Int) {imm open, imm extend} -> Int:
        return 0 if column == 0 else open + (column - 1) * extend

    @always_inline
    def left_border(row: Int) {imm open, imm extend, imm entering} -> Int:
        return row * extend if entering == GapRun.EXTENDS else open + (row - 1) * extend

    # The rows go in strips that stay in the core's first cache (see `anti_diagonals.strip_rows`), each swept
    # from the row above it: the area's first row's border, then each strip's last row, which it leaves in
    # `last_scores` and `last_deletes`, scores and deletion runs alike, so the last strip leaves the area's.
    for column in range(columns + 1):
        last_scores[column] = Int32(top_border(column))
        last_deletes[column] = Int32(top_border(column) + open + extend)
    var substitute = lookup.lanes[width, dtype]()
    var lanes = GapLanes[dtype, width].symmetric(open, extend)
    var strip = strip_rows[dtype, width, 1]()
    if rows == 0:
        return
    var row_letters = first[area.row_from : area.row_to]
    var first_height = min(strip, rows)
    var first_letters = row_letters[rows - first_height : rows] if backward else row_letters[0:first_height]
    sweep.reset_area(first_letters, second[area.column_from : area.column_to], 0, backward, backward)
    for strip_start in range(0, rows, strip):
        var height = min(strip, rows - strip_start)
        var strip_end = strip_start + height
        if strip_start > 0:
            # Read backward, a strip's rows are the letters before the ones the strips above took.
            var letters = row_letters[rows - strip_end : rows - strip_start] if backward else row_letters[
                strip_start:strip_end
            ]
            sweep.reset_strip(letters, 0, backward)
        var cells = sweep.cells()
        # The strip's corner, and the two cells beside it, its diagonal one.
        cells.two_back[unsafe_offset=0] = Value(left_border(strip_start) if strip_start > 0 else 0)
        cells.one_back[unsafe_offset=0] = Value(Int(last_scores[1])) if columns >= 1 else Value(0)
        cells.deletes_back[unsafe_offset=0] = Value(Int(last_deletes[1])) if columns >= 1 else Value(0)
        cells.one_back[unsafe_offset=1] = Value(left_border(strip_start + 1))
        cells.deletes_back[unsafe_offset=1] = Value(left_border(strip_start + 1))
        cells.inserts_back[unsafe_offset=1] = Value(left_border(strip_start + 1) + open + extend)
        if height == 1:
            last_scores[0] = Int32(cells.one_back[unsafe_offset=1])
            last_deletes[0] = Int32(cells.deletes_back[unsafe_offset=1])
        for local_diagonal in range(2, height + columns + 1):
            var row = max(1, local_diagonal - columns)
            while row <= min(height, local_diagonal - 1):
                _ = cells.step(row, columns - local_diagonal, substitute, lanes)
                row += width
            # The diagonal's border cells, after the lanes that may have run over them: the row above the strip
            # and the area's first column.
            if local_diagonal <= columns:
                cells.current[unsafe_offset=0] = Value(Int(last_scores[local_diagonal]))
                cells.deletes[unsafe_offset=0] = Value(Int(last_deletes[local_diagonal]))
            if local_diagonal <= height:
                cells.current[unsafe_offset=local_diagonal] = Value(left_border(strip_start + local_diagonal))
                cells.deletes[unsafe_offset=local_diagonal] = Value(left_border(strip_start + local_diagonal))
                cells.inserts[unsafe_offset=local_diagonal] = Value(
                    left_border(strip_start + local_diagonal) + open + extend
                )
            # The strip's last row, its cell on this diagonal, read once every cell above it is.
            if local_diagonal >= height:
                last_scores[local_diagonal - height] = Int32(cells.current[unsafe_offset=height])
                last_deletes[local_diagonal - height] = Int32(cells.deletes[unsafe_offset=height])
            cells.advance()


def vector_sweep_bands[
    half: SweepHalf, dtype: DType, width: Int
](
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    area: Rectangle,
    entering: GapRun,
    lookup: SubstitutionLookup,
    gaps: AffineGapCosts,
    last_scores: MutSpan[Int32, _],
    last_deletes: MutSpan[Int32, _],
):
    """Backward-compatible wrapper around `vector_sweep_bands_into` using a fresh `AntiDiagonals`."""
    var sweep = AntiDiagonals[dtype, width]()
    vector_sweep_bands_into[half, dtype, width](
        first, second, area, entering, lookup, gaps, sweep, last_scores, last_deletes
    )


def sweep_half[
    half: SweepHalf
](
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    area: Rectangle,
    entering: GapRun,
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet_size: Int,
    lookup: SubstitutionLookup,
    gaps: AffineGapCosts,
    in_lanes: Bool,
    fits_16: Bool,
    mut rolling: RollingBands,
    last_scores: MutSpan[Int32, _],
    last_deletes: MutSpan[Int32, _],
):
    """`area`'s last row toward its cut, its scores and deletion layer: `in_lanes`, 16-bit ones when `fits_16`,
    else a row at a time through `rolling`."""
    if in_lanes:
        if fits_16:
            vector_sweep_bands_into[half, DType.int16, 2 * SWEEP_LANES](
                first, second, area, entering, lookup, gaps, rolling.sweep16, last_scores, last_deletes
            )
        else:
            vector_sweep_bands_into[half, DType.int32, SWEEP_LANES](
                first, second, area, entering, lookup, gaps, rolling.sweep32, last_scores, last_deletes
            )
        return
    var layout = RollingRows(area.width() + 1)
    _ = fill_rows[AlignmentMode.GLOBAL, half](
        first[area.row_from : area.row_to],
        second[area.column_from : area.column_to],
        substitutions,
        alphabet_size,
        gaps,
        entering,
        layout,
        rolling.scores,
        rolling.deletes,
        rolling.inserts,
    )
    for column in range(area.width() + 1):
        last_scores[column] = rolling.scores[layout.index(area.height(), column)]
        last_deletes[column] = rolling.deletes[layout.index(area.height(), column)]


def _largest_first_indices[include_border: Bool](frames: ImmSpan[Frame, _]) -> List[Int]:
    """Indices into `frames` ordered by descending area so wide work starts first."""
    var count = len(frames)
    var keys = List[Int](capacity=count)
    comptime MAX_W = (1 << 30) - 1
    for idx in range(count):
        var area = frames[idx].area
        var cells = (area.height() + 1) * (area.width() + 1) if include_border else area.height() * area.width()
        var cost = min(cells, MAX_W)
        keys.append(((MAX_W - cost) << 32) | idx)
    sort(keys)
    var order = List[Int](capacity=count)
    for key in keys:
        order.append(key & ((1 << 32) - 1))
    return order^


def _split_frame(
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    frame: Frame,
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet_size: Int,
    lookup: SubstitutionLookup,
    gaps: AffineGapCosts,
    reward: Int,
    substitution: Int,
    dearest: Int,
    mut rolling: RollingBands,
    forward_scores: MutSpan[Int32, _],
    forward_deletes: MutSpan[Int32, _],
    reverse_scores: MutSpan[Int32, _],
    reverse_deletes: MutSpan[Int32, _],
) -> Tuple[Frame, Frame]:
    """Splits `frame` at its middle row, sweeping both halves toward the cut and returning `(upper, lower)`."""
    var area = frame.area
    var width = area.width()
    var middle = area.middle()
    # Both halves by the lower, the taller: its lanes are not idle, and its fit holds for both.
    var half_rows = area.row_to - middle
    var in_lanes = half_rows >= VECTOR_SWEEP_ROWS
    if not in_lanes and len(rolling.scores) < 2 * (width + 1):
        rolling = RollingBands(width)
    var deficit = straight_deficit(substitution, -Int(gaps.open), -Int(gaps.extend), half_rows, width)
    var fits_16 = fits_16_bits[False](reward, dearest, deficit, half_rows, width)
    var upper = Rectangle(area.row_from, middle, area.column_from, area.column_to)
    var lower = Rectangle(middle, area.row_to, area.column_from, area.column_to)
    sweep_half[SweepHalf.FORWARD](
        first,
        second,
        upper,
        frame.top,
        substitutions,
        alphabet_size,
        lookup,
        gaps,
        in_lanes,
        fits_16,
        rolling,
        forward_scores,
        forward_deletes,
    )
    sweep_half[SweepHalf.REVERSE](
        first,
        second,
        lower,
        frame.bottom,
        substitutions,
        alphabet_size,
        lookup,
        gaps,
        in_lanes,
        fits_16,
        rolling,
        reverse_scores,
        reverse_deletes,
    )
    var cut = best_cut(forward_scores, forward_deletes, reverse_scores, reverse_deletes, width, gaps)
    return frame.halves(cut)


def _split_single_parallel(
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    frame: Frame,
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet_size: Int,
    lookup: SubstitutionLookup,
    gaps: AffineGapCosts,
    reward: Int,
    substitution: Int,
    dearest: Int,
    forward_scores: MutSpan[Int32, _],
    forward_deletes: MutSpan[Int32, _],
    reverse_scores: MutSpan[Int32, _],
    reverse_deletes: MutSpan[Int32, _],
) -> Tuple[Frame, Frame]:
    """Splits a single large `frame` by running its forward and reverse half-sweeps on two threads."""
    var area = frame.area
    var width = area.width()
    var middle = area.middle()
    var half_rows = area.row_to - middle
    var in_lanes = half_rows >= VECTOR_SWEEP_ROWS
    var deficit = straight_deficit(substitution, -Int(gaps.open), -Int(gaps.extend), half_rows, width)
    var fits_16 = fits_16_bits[False](reward, dearest, deficit, half_rows, width)
    var upper = Rectangle(area.row_from, middle, area.column_from, area.column_to)
    var lower = Rectangle(middle, area.row_to, area.column_from, area.column_to)
    var fwd_s_ptr = forward_scores.unsafe_ptr()
    var fwd_d_ptr = forward_deletes.unsafe_ptr()
    var rev_s_ptr = reverse_scores.unsafe_ptr()
    var rev_d_ptr = reverse_deletes.unsafe_ptr()
    var width_plus = width + 1

    def run_half(
        side: Int,
    ) {
        imm first,
        imm second,
        imm upper,
        imm lower,
        imm frame,
        imm substitutions,
        imm alphabet_size,
        imm lookup,
        imm gaps,
        imm in_lanes,
        imm fits_16,
        imm fwd_s_ptr,
        imm fwd_d_ptr,
        imm rev_s_ptr,
        imm rev_d_ptr,
        imm width_plus,
    }:
        var local_rolling = RollingBands(0 if in_lanes else width_plus - 1)
        if side == 0:
            sweep_half[SweepHalf.FORWARD](
                first,
                second,
                upper,
                frame.top,
                substitutions,
                alphabet_size,
                lookup,
                gaps,
                in_lanes,
                fits_16,
                local_rolling,
                Span(unsafe_ptr=fwd_s_ptr, length=width_plus),
                Span(unsafe_ptr=fwd_d_ptr, length=width_plus),
            )
        else:
            sweep_half[SweepHalf.REVERSE](
                first,
                second,
                lower,
                frame.bottom,
                substitutions,
                alphabet_size,
                lookup,
                gaps,
                in_lanes,
                fits_16,
                local_rolling,
                Span(unsafe_ptr=rev_s_ptr, length=width_plus),
                Span(unsafe_ptr=rev_d_ptr, length=width_plus),
            )

    spread(run_half, 2, 2)
    var cut = best_cut(forward_scores, forward_deletes, reverse_scores, reverse_deletes, width, gaps)
    return frame.halves(cut)


comptime PARALLEL_SPLIT_CELLS = 750_000
"""Minimum cells in a BFS split level before launching worker threads."""

comptime SPLIT_CELLS_PER_WORKER = 500_000
"""Target cells per worker thread for a BFS split level."""

comptime PARALLEL_LEAF_CELLS = 300_000
"""Minimum total leaf cells before solving leaves on multiple threads."""

comptime LEAF_CELLS_PER_WORKER = 150_000
"""Target cells per worker thread when solving leaves in parallel."""


@always_inline
def _run_split_task(
    task: Int,
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet_size: Int,
    lookup: SubstitutionLookup,
    gaps: AffineGapCosts,
    reward: Int,
    substitution: Int,
    dearest: Int,
    split_ptr: ImmPointer[Frame, _],
    off_ptr: ImmPointer[Int, _],
    mut rolling: RollingBands,
    fwd_s_ptr: MutPointer[Int32, MutUntrackedOrigin],
    fwd_d_ptr: MutPointer[Int32, MutUntrackedOrigin],
    rev_s_ptr: MutPointer[Int32, MutUntrackedOrigin],
    rev_d_ptr: MutPointer[Int32, MutUntrackedOrigin],
):
    """Executes one half-sweep task (`task >> 1` frame index, `task & 1` side: 0 forward, 1 reverse)."""
    var idx = task >> 1
    var side = task & 1
    var frame = split_ptr[unsafe_offset=idx]
    var area = frame.area
    var width = area.width()
    var middle = area.middle()
    var half_rows = area.row_to - middle
    var in_lanes = half_rows >= VECTOR_SWEEP_ROWS
    if not in_lanes and len(rolling.scores) < 2 * (width + 1):
        rolling = RollingBands(width)
    var deficit = straight_deficit(substitution, -Int(gaps.open), -Int(gaps.extend), half_rows, width)
    var fits_16 = fits_16_bits[False](reward, dearest, deficit, half_rows, width)
    var off = off_ptr[unsafe_offset=idx]
    var width_plus = width + 1
    if side == 0:
        var upper = Rectangle(area.row_from, middle, area.column_from, area.column_to)
        sweep_half[SweepHalf.FORWARD](
            first,
            second,
            upper,
            frame.top,
            substitutions,
            alphabet_size,
            lookup,
            gaps,
            in_lanes,
            fits_16,
            rolling,
            Span(unsafe_ptr=fwd_s_ptr.unsafe_offset(off), length=width_plus),
            Span(unsafe_ptr=fwd_d_ptr.unsafe_offset(off), length=width_plus),
        )
    else:
        var lower = Rectangle(middle, area.row_to, area.column_from, area.column_to)
        sweep_half[SweepHalf.REVERSE](
            first,
            second,
            lower,
            frame.bottom,
            substitutions,
            alphabet_size,
            lookup,
            gaps,
            in_lanes,
            fits_16,
            rolling,
            Span(unsafe_ptr=rev_s_ptr.unsafe_offset(off), length=width_plus),
            Span(unsafe_ptr=rev_d_ptr.unsafe_offset(off), length=width_plus),
        )


def _collect_level_halves(
    splitting: ImmSpan[Frame, _],
    col_offsets: List[Int],
    forward_scores: ImmSpan[Int32, _],
    forward_deletes: ImmSpan[Int32, _],
    reverse_scores: ImmSpan[Int32, _],
    reverse_deletes: ImmSpan[Int32, _],
    gaps: AffineGapCosts,
) -> List[Frame]:
    """Joins forward and reverse cut rows for each frame in `splitting`, returning the child level."""
    var n_split = len(splitting)
    var next_level = List[Frame](capacity=2 * n_split)
    for idx in range(n_split):
        var frame = splitting[idx]
        var width = frame.area.width()
        var off = col_offsets[idx]
        var width_plus = width + 1
        var cut = best_cut(
            forward_scores[off : off + width_plus],
            forward_deletes[off : off + width_plus],
            reverse_scores[off : off + width_plus],
            reverse_deletes[off : off + width_plus],
            width,
            gaps,
        )
        var halves = frame.halves(cut)
        next_level.append(halves[0])
        next_level.append(halves[1])
    return next_level^


def _split_level_parallel(
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    splitting: ImmSpan[Frame, _],
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet_size: Int,
    lookup: SubstitutionLookup,
    gaps: AffineGapCosts,
    reward: Int,
    substitution: Int,
    dearest: Int,
    workers: Int,
    mut forward_scores: List[Int32],
    mut forward_deletes: List[Int32],
    mut reverse_scores: List[Int32],
    mut reverse_deletes: List[Int32],
) -> List[Frame]:
    """Splits all frames in `splitting` across `workers`, dispatching each half-sweep as an independent task
    largest-first into disjoint O(M) cut buffers, then joining cuts on the caller thread."""
    var n_split = len(splitting)
    var n_tasks = 2 * n_split
    var col_offsets = List[Int](capacity=n_split)
    var total_len = 0
    for idx in range(n_split):
        col_offsets.append(total_len)
        total_len += splitting[idx].area.width() + 1
    if len(forward_scores) < total_len:
        forward_scores.resize(unsafe_uninit_length=total_len)
        forward_deletes.resize(unsafe_uninit_length=total_len)
        reverse_scores.resize(unsafe_uninit_length=total_len)
        reverse_deletes.resize(unsafe_uninit_length=total_len)
    # Largest frame first, lower (taller) half before upper so wide half-sweeps never straggle.
    var frame_order = _largest_first_indices[False](splitting)
    var task_order = List[Int](capacity=n_tasks)
    for idx in frame_order:
        task_order.append(2 * idx + 1)
        task_order.append(2 * idx)
    var split_ptr = splitting.unsafe_ptr()
    var off_ptr = col_offsets.unsafe_ptr()
    var order_ptr = task_order.unsafe_ptr()
    var fwd_s_ptr = forward_scores.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var fwd_d_ptr = forward_deletes.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var rev_s_ptr = reverse_scores.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var rev_d_ptr = reverse_deletes.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var actual_workers = min(workers, n_tasks)
    var taken = Atomic[Int64](0)

    def split_worker(
        slot: Int,
    ) {
        mut taken,
        imm first,
        imm second,
        imm substitutions,
        imm alphabet_size,
        imm lookup,
        imm gaps,
        imm reward,
        imm substitution,
        imm dearest,
        imm n_tasks,
        imm split_ptr,
        imm off_ptr,
        imm order_ptr,
        imm fwd_s_ptr,
        imm fwd_d_ptr,
        imm rev_s_ptr,
        imm rev_d_ptr,
    }:
        var rolling = RollingBands(0)
        while True:
            var pos = Int(taken.fetch_add(1))
            if pos >= n_tasks:
                return
            _run_split_task(
                order_ptr[unsafe_offset=pos],
                first,
                second,
                substitutions,
                alphabet_size,
                lookup,
                gaps,
                reward,
                substitution,
                dearest,
                split_ptr,
                off_ptr,
                rolling,
                fwd_s_ptr,
                fwd_d_ptr,
                rev_s_ptr,
                rev_d_ptr,
            )

    spread(split_worker, actual_workers, actual_workers)
    return _collect_level_halves(
        splitting, col_offsets, forward_scores, forward_deletes, reverse_scores, reverse_deletes, gaps
    )


def _solve_leaves_parallel(
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    leaves: ImmSpan[Frame, _],
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet_size: Int,
    gaps: AffineGapCosts,
    view: PathView,
    workers: Int,
):
    """Solves all leaf frames in `leaves` across `workers`, scheduling largest leaves first and reusing
    per-worker scratch buffers."""
    var n_leaves = len(leaves)
    var order = _largest_first_indices[True](leaves)
    var leaf_ptr = leaves.unsafe_ptr()
    var order_ptr = order.unsafe_ptr()
    var actual_workers = min(workers, n_leaves)
    var taken = Atomic[Int64](0)

    def leaf_worker(
        slot: Int,
    ) {
        mut taken,
        imm first,
        imm second,
        imm substitutions,
        imm alphabet_size,
        imm gaps,
        imm view,
        imm n_leaves,
        imm actual_workers,
        imm leaf_ptr,
        imm order_ptr,
    }:
        var scores = List[Int32]()
        var deletes = List[Int32]()
        var inserts = List[Int32]()
        var last = 0
        while True:
            var share = next_share(taken, n_leaves, actual_workers, last)
            if share[0] >= n_leaves:
                return
            for pos in range(share[0], share[1]):
                var frame = leaf_ptr[unsafe_offset=order_ptr[unsafe_offset=pos]]
                _solve_outright_into(
                    first, second, frame, substitutions, alphabet_size, gaps, view, scores, deletes, inserts
                )

    spread(leaf_worker, actual_workers, actual_workers)


def _linear_path_serial(
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    window: Rectangle,
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet_size: Int,
    lookup: SubstitutionLookup,
    gaps: AffineGapCosts,
    reward: Int,
    substitution: Int,
    dearest: Int,
    leaf_cells: Int,
    view: PathView,
    mut forward_scores: List[Int32],
    mut forward_deletes: List[Int32],
    mut reverse_scores: List[Int32],
    mut reverse_deletes: List[Int32],
):
    """Depth-first single-threaded Hirschberg alignment into `view`."""
    var rolling = RollingBands(window.width())
    var leaf_scores = List[Int32]()
    var leaf_deletes = List[Int32]()
    var leaf_inserts = List[Int32]()
    var pending: List[Frame] = [Frame(window, GapRun.OPENS, GapRun.OPENS)]
    while len(pending) > 0:
        var frame = pending.pop()
        if frame.area.height() == 0:
            continue
        if frame.solved_outright(leaf_cells):
            _solve_outright_into(
                first,
                second,
                frame,
                substitutions,
                alphabet_size,
                gaps,
                view,
                leaf_scores,
                leaf_deletes,
                leaf_inserts,
            )
            continue
        var halves = _split_frame(
            first,
            second,
            frame,
            substitutions,
            alphabet_size,
            lookup,
            gaps,
            reward,
            substitution,
            dearest,
            rolling,
            forward_scores,
            forward_deletes,
            reverse_scores,
            reverse_deletes,
        )
        # The lower half pushed first, so the upper is solved first and the rows fill in order.
        pending.append(halves[1])
        pending.append(halves[0])


def _solve_leaves(
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    leaves: ImmSpan[Frame, _],
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet_size: Int,
    gaps: AffineGapCosts,
    view: PathView,
    threads: Int,
):
    """Solves all leaf frames in `leaves`, parallelizing when work and count clear the threshold."""
    var n_leaves = len(leaves)
    if n_leaves == 0:
        return
    var leaf_work = 0
    for leaf in leaves:
        leaf_work += (leaf.area.height() + 1) * (leaf.area.width() + 1)
    var leaf_workers = min(threads, min(n_leaves, max(leaf_work // LEAF_CELLS_PER_WORKER, 1)))
    if n_leaves >= 2 and leaf_work >= PARALLEL_LEAF_CELLS and leaf_workers >= 2:
        _solve_leaves_parallel(first, second, leaves, substitutions, alphabet_size, gaps, view, leaf_workers)
        return
    var leaf_scores = List[Int32]()
    var leaf_deletes = List[Int32]()
    var leaf_inserts = List[Int32]()
    for frame in leaves:
        _solve_outright_into(
            first, second, frame, substitutions, alphabet_size, gaps, view, leaf_scores, leaf_deletes, leaf_inserts
        )


def _linear_path_parallel(
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    window: Rectangle,
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet_size: Int,
    lookup: SubstitutionLookup,
    gaps: AffineGapCosts,
    reward: Int,
    substitution: Int,
    dearest: Int,
    leaf_cells: Int,
    view: PathView,
    threads: Int,
    mut forward_scores: List[Int32],
    mut forward_deletes: List[Int32],
    mut reverse_scores: List[Int32],
    mut reverse_deletes: List[Int32],
):
    """Parallel breadth-first Hirschberg: every level's splits produce the exact same cuts as DFS."""
    var level: List[Frame] = [Frame(window, GapRun.OPENS, GapRun.OPENS)]
    var leaves = List[Frame]()
    var serial_rolling = RollingBands(0)
    while len(level) > 0:
        var splitting = List[Frame](capacity=len(level))
        var level_cells = 0
        for frame in level:
            var area = frame.area
            if area.height() == 0:
                continue
            if frame.solved_outright(leaf_cells):
                leaves.append(frame)
            else:
                splitting.append(frame)
                level_cells += area.height() * area.width()
        var n_split = len(splitting)
        if n_split == 0:
            break
        var level_workers = min(threads, min(2 * n_split, max(level_cells // SPLIT_CELLS_PER_WORKER, 1)))
        if n_split == 1 and level_cells >= PARALLEL_SPLIT_CELLS:
            var halves = _split_single_parallel(
                first,
                second,
                splitting[0],
                substitutions,
                alphabet_size,
                lookup,
                gaps,
                reward,
                substitution,
                dearest,
                forward_scores,
                forward_deletes,
                reverse_scores,
                reverse_deletes,
            )
            level = [halves[0], halves[1]]
        elif n_split >= 2 and level_cells >= PARALLEL_SPLIT_CELLS and level_workers >= 2:
            level = _split_level_parallel(
                first,
                second,
                splitting,
                substitutions,
                alphabet_size,
                lookup,
                gaps,
                reward,
                substitution,
                dearest,
                level_workers,
                forward_scores,
                forward_deletes,
                reverse_scores,
                reverse_deletes,
            )
        else:
            # Small level: split serially to avoid thread launch overhead.
            var next_level = List[Frame](capacity=2 * n_split)
            for frame in splitting:
                var halves = _split_frame(
                    first,
                    second,
                    frame,
                    substitutions,
                    alphabet_size,
                    lookup,
                    gaps,
                    reward,
                    substitution,
                    dearest,
                    serial_rolling,
                    forward_scores,
                    forward_deletes,
                    reverse_scores,
                    reverse_deletes,
                )
                next_level.append(halves[0])
                next_level.append(halves[1])
            level = next_level^
    _solve_leaves(first, second, leaves, substitutions, alphabet_size, gaps, view, threads)


def linear_path(
    first: ImmSpan[Scalar[SymbolDType], _],
    second: ImmSpan[Scalar[SymbolDType], _],
    window: Rectangle,
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet_size: Int,
    gaps: AffineGapCosts,
    leaf_cells: Int,
    mut path: RowPath,
    threads: Int = 1,
):
    """A global alignment of `window` in linear space, its rows written on `path`: frames split at their
    middle row and joined at the best cut (see `best_cut`), the upper solved first, until each is solved
    outright (see `Frame.solved_outright`). A half's sweep runs in 16-bit lanes when its scores fit them.
    With `threads > 1`, splits proceed level-by-level in parallel (running the two half-sweeps of a single
    large frame on two threads, and fanning out independent sub-frames and leaf solves across `threads`)."""
    var view = path.view()
    view.leaves(window.row_to, window.column_to)
    var lookup = SubstitutionLookup(substitutions, alphabet_size)
    # Whether a half's scores fit 16 bits follows from what a pair earns and what a move costs at most.
    var extremes = table_extremes(substitutions, alphabet_size)
    var reward = max(extremes[0], 0)
    var substitution = -min(extremes[1], 0)
    var dearest = max(substitution, -Int(gaps.open))

    # A split's two last rows, each half's scores and deletion layer; no frame is wider than the window.
    var forward_scores = List[Int32](unsafe_uninit_length=window.width() + 1)
    var forward_deletes = List[Int32](unsafe_uninit_length=window.width() + 1)
    var reverse_scores = List[Int32](unsafe_uninit_length=window.width() + 1)
    var reverse_deletes = List[Int32](unsafe_uninit_length=window.width() + 1)
    if threads <= 1:
        _linear_path_serial(
            first,
            second,
            window,
            substitutions,
            alphabet_size,
            lookup,
            gaps,
            reward,
            substitution,
            dearest,
            leaf_cells,
            view,
            forward_scores,
            forward_deletes,
            reverse_scores,
            reverse_deletes,
        )
        return
    _linear_path_parallel(
        first,
        second,
        window,
        substitutions,
        alphabet_size,
        lookup,
        gaps,
        reward,
        substitution,
        dearest,
        leaf_cells,
        view,
        threads,
        forward_scores,
        forward_deletes,
        reverse_scores,
        reverse_deletes,
    )


# endregion Linear space
