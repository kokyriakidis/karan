"""
The modes that maximize a score under `Costs`, a match earning a reward: a local alignment,
Smith-Waterman, and free ends with a reward, semi-global as parasail and hyalite count it, an overlap
among them.

With a reward and an end floating, the cost no longer bounds the score, so a wavefront, which grows
by cost, cannot search them, which is why WFA2-lib offers no local mode and KSW2 a local score alone.
Each takes Smith-Waterman's own sweep instead, by anti-diagonal in 16-bit lanes along the shorter
sequence while the scores fit (see `best_end`), which finds the best score and where it ends, and
keeps a few rows. The alignment then comes from the wavefront, exact and in bounded memory, its CIGAR
by the same rule for ties as every other mode's: a local one by the extension back from its end,
which stops once it earns the sweep's score (see `local_alignment`), and one with free ends by a
sweep back from its end for its start, the span the one `Ties` names, the letters between them a global
alignment whose reward folds into the costs (see `rewarded_alignment`).
"""


from .common import SubstitutionDType
from .cigar import reversed_list, cigar_counts, cigar_matches, cigar_runs, reversed_cigar
from .errors import AlignmentError
from .gap_affine import (
    AffineExtension,
    EndsFree,
    cigar_within,
    extension_of,
    kept_bytes,
    outside,
    rings_within,
    traced_extension,
)
from .penalties import rewarded_penalties
from .modes import Alignment, Anchor, Band, Costs, Ties
from .anti_diagonals import AntiDiagonals, DiagonalCells, GapLanes, lane_bits, straight_deficit, strip_rows, unreachable
from .substitutions import SubstitutionLanes, SubstitutionLookup


comptime ANYWHERE = 0
"""A sweep for a local alignment: it starts at any cell, every cell's best floored at zero, and ends at
any cell."""
comptime FROM_EDGE = 1
"""A sweep for ends-free alignment with a reward: it starts on the first row or column, for nothing
within the letters free there and past them paying a gap, and ends on the last row or column within
the letters free there. With none free at the start it starts at the origin."""
comptime FROM_ORIGIN = 2
"""A sweep for an extension: it starts at the origin and ends at any cell, aligning nothing scoring
zero."""


def best_end[
    pieces: Int, dtype: DType, width: Int, transposed: Bool, kind: Int = ANYWHERE
](
    reference: Span[UInt8, _],
    query: Span[UInt8, _],
    costs: Costs,
    match_score: Int,
    ends: EndsFree = EndsFree(),
    highest: Bool = True,
) -> Tuple[Int, Int, Int, Bool]:
    """The best score of an alignment starting and ending where `kind` allows, where it ends, and whether
    a Z-drop gave the sweep up (see `swept_cells`)."""
    var unused = List[Int]()
    var lookup = SubstitutionLookup.uniform_of(match_score, -costs.mismatch)
    return swept_cells[pieces, dtype, width, transposed, kind, False, True](
        reference, query, costs, ends, highest, lookup, -1, unused
    )


@fieldwise_init
struct SweepBounds(ImplicitlyCopyable, TrivialRegisterPassable):
    """Immutable problem bounds and tie-breaking parameters for a `swept_cells` pass."""

    var rows: Int
    var columns: Int
    var down_start: Int
    var down_end: Int
    var across_start: Int
    var across_end: Int
    var highest: Bool
    var zdrop: Int
    var slack: Int


@always_inline
def make_sweep_bounds[
    local: Bool, transposed: Bool
](rows: Int, columns: Int, costs: Costs, ends: EndsFree, highest: Bool, zdrop: Int) -> SweepBounds:
    """Computes oriented free-end bounds and Z-drop slack for `swept_cells`."""
    return SweepBounds(
        rows=rows,
        columns=columns,
        down_start=Int.max if local else (ends.second_begin if transposed else ends.first_begin),
        down_end=ends.second_end if transposed else ends.first_end,
        across_start=Int.max if local else (ends.first_begin if transposed else ends.second_begin),
        across_end=ends.first_end if transposed else ends.second_end,
        highest=highest,
        zdrop=zdrop,
        slack=costs.cheapest_extension(),
    )


@always_inline
def lane_indices[dtype: DType, width: Int]() -> SIMD[dtype, width]:
    """Vector `[0, 1, ..., width - 1]` for masking partial anti-diagonal tail steps."""
    var idx = SIMD[dtype, width]()
    comptime for lane in range(width):
        idx[lane] = Scalar[dtype](lane)
    return idx


@always_inline
def edge_score[dtype: DType, transposed: Bool](costs: Costs, letters: Int, free: Int, down: Bool) -> Scalar[dtype]:
    """A cell on the first column (`down`) or first row: zero within `free` letters, past them a gap at the
    cheaper piece, a deletion's costs for the reference's letters."""
    if letters <= free:
        return 0
    return Scalar[dtype](-costs.gap(letters - free, down != transposed))


@always_inline
def make_gap_lanes[pieces: Int, dtype: DType, width: Int, transposed: Bool](costs: Costs) -> GapLanes[dtype, width]:
    """Packs gap open/extend penalties into SIMD lanes for a sweep down `down_letters` and across `across_letters`."""
    comptime Lanes = SIMD[dtype, width]
    comptime Value = Scalar[dtype]
    comptime two = pieces == 2
    var down_opening = costs.opening if transposed else costs.deletion_opening
    var down_extension = costs.extension if transposed else costs.deletion_extension
    var down_opening2 = costs.opening2 if transposed else costs.deletion_opening2
    var down_extension2 = costs.extension2 if transposed else costs.deletion_extension2
    var across_opening = costs.deletion_opening if transposed else costs.opening
    var across_extension = costs.deletion_extension if transposed else costs.extension
    var across_opening2 = costs.deletion_opening2 if transposed else costs.opening2
    var across_extension2 = costs.deletion_extension2 if transposed else costs.extension2
    return GapLanes[dtype, width](
        Lanes(Value(-down_opening - down_extension)),
        Lanes(Value(-down_extension)),
        Lanes(Value(-across_opening - across_extension)),
        Lanes(Value(-across_extension)),
        Lanes(Value(-down_opening2 - down_extension2) if two else 0),
        Lanes(Value(-down_extension2) if two else 0),
        Lanes(Value(-across_opening2 - across_extension2) if two else 0),
        Lanes(Value(-across_extension2) if two else 0),
    )


def empty_sweep_result[
    transposed: Bool, kind: Int, columns_kept: Bool
](reference_len: Int, costs: Costs, bounds: SweepBounds, mut kept: List[Int]) -> Tuple[Int, Int, Int, Bool]:
    """Handles `rows == 0 or columns == 0` early exit for `swept_cells`."""
    comptime anywhere_end = kind != FROM_EDGE
    comptime if anywhere_end:
        comptime if columns_kept:
            kept = List[Int](length=reference_len + 1, fill=0)
        var empty_dropped = False
        comptime if kind == FROM_ORIGIN:
            var length = bounds.rows + bounds.columns
            if bounds.zdrop >= 0 and length > 0:
                var along_reference = (bounds.rows > 0) != transposed
                empty_dropped = costs.gap(length, along_reference) > bounds.zdrop + bounds.slack * length
        return (0, 0, 0, empty_dropped)
    var length = bounds.rows + bounds.columns
    var start = bounds.down_start if bounds.rows > 0 else bounds.across_start
    var finish = bounds.down_end if bounds.rows > 0 else bounds.across_end
    var along_reference = (bounds.rows > 0) != transposed
    var top = Int.min
    var reach = 0
    for letters in range(length + 1):
        if length - letters > finish:
            continue
        var value = Int(edge_score[DType.int64, transposed](costs, letters, start, bounds.rows > 0))
        if value > top or (value == top and (along_reference == bounds.highest)):
            top = value
            reach = letters
    var down = reach if bounds.rows > 0 else 0
    var across = reach if bounds.columns > 0 else 0
    if transposed:
        return (top, across, down, False)
    return (top, down, across, False)


@always_inline
def update_edge_ending[
    dtype: DType, transposed: Bool
](
    diagonal: Int,
    first_row: Int,
    last_row: Int,
    bounds: SweepBounds,
    on_last_row: Scalar[dtype],
    on_last_column: Scalar[dtype],
    mut best: Int,
    mut best_row: Int,
    mut best_diagonal: Int,
):
    """Updates the best free-end score from the ends on `diagonal` among rows `first_row ..= last_row`."""
    for side in range(2):
        var row = bounds.rows if side == 0 else diagonal - bounds.columns
        if row < first_row or row > last_row or diagonal - row < 0 or diagonal - row > bounds.columns:
            continue
        if side == 0 and bounds.columns - (diagonal - row) > bounds.across_end:
            continue
        if side == 1 and bounds.rows - row > bounds.down_end:
            continue
        var value = Int(on_last_row if side == 0 else on_last_column)
        var lean = (diagonal - 2 * row) if transposed else (2 * row - diagonal)
        var best_lean = (best_diagonal - 2 * best_row) if transposed else (2 * best_row - best_diagonal)
        var beyond = (lean > best_lean) if bounds.highest else (lean < best_lean)
        if value > best or (value == best and beyond):
            best = value
            best_row = row
            best_diagonal = diagonal


@always_inline
def init_strip_corner[
    pieces: Int, dtype: DType, width: Int, transposed: Bool, anywhere_end: Bool
](
    mut cells: DiagonalCells[dtype, width, pieces, _],
    strip_start: Int,
    height: Int,
    costs: Costs,
    bounds: SweepBounds,
    top_cells: MutPointer[Scalar[dtype], _],
    top_delete_cells: MutPointer[Scalar[dtype], _],
    top_delete2_cells: MutPointer[Scalar[dtype], _],
    mut best: Int,
    mut best_row: Int,
    mut best_diagonal: Int,
):
    """Seeds a strip's diagonal one from the row above and its first-column edge cell."""
    cells.two_back[unsafe_offset=0] = top_cells[unsafe_offset=0]
    cells.one_back[unsafe_offset=0] = top_cells[unsafe_offset=1]
    cells.deletes_back[unsafe_offset=0] = top_delete_cells[unsafe_offset=1]
    comptime if pieces == 2:
        cells.deletes2_back[unsafe_offset=0] = top_delete2_cells[unsafe_offset=1]
    cells.one_back[unsafe_offset=1] = edge_score[dtype, transposed](costs, strip_start + 1, bounds.down_start, True)
    comptime if not anywhere_end:
        update_edge_ending[dtype, transposed](
            strip_start + 1,
            strip_start,
            strip_start + height,
            bounds,
            cells.filled(min(bounds.rows - strip_start, height)),
            cells.filled(max(1 - bounds.columns, 0)),
            best,
            best_row,
            best_diagonal,
        )


@always_inline
def write_strip_borders[
    pieces: Int, dtype: DType, width: Int, transposed: Bool
](
    mut cells: DiagonalCells[dtype, width, pieces, _],
    local_diagonal: Int,
    diagonal: Int,
    height: Int,
    columns: Int,
    below: Bool,
    costs: Costs,
    down_start: Int,
    top_cells: MutPointer[Scalar[dtype], _],
    top_delete_cells: MutPointer[Scalar[dtype], _],
    top_delete2_cells: MutPointer[Scalar[dtype], _],
):
    """Saves a strip's bottom row for the strip below and writes the diagonal's border cells."""
    comptime LOW = unreachable[dtype]()
    comptime two = pieces == 2
    var bottom_column = local_diagonal - height
    if below and bottom_column >= 1 and bottom_column <= columns:
        top_cells[unsafe_offset=bottom_column] = cells.current[unsafe_offset=height]
        top_delete_cells[unsafe_offset=bottom_column] = cells.deletes[unsafe_offset=height]
        comptime if two:
            top_delete2_cells[unsafe_offset=bottom_column] = cells.deletes2[unsafe_offset=height]
    if local_diagonal <= columns:
        cells.current[unsafe_offset=0] = top_cells[unsafe_offset=local_diagonal]
        cells.deletes[unsafe_offset=0] = top_delete_cells[unsafe_offset=local_diagonal]
        comptime if two:
            cells.deletes2[unsafe_offset=0] = top_delete2_cells[unsafe_offset=local_diagonal]
    if local_diagonal <= height:
        cells.current[unsafe_offset=local_diagonal] = edge_score[dtype, transposed](costs, diagonal, down_start, True)
        cells.inserts[unsafe_offset=local_diagonal] = LOW
        comptime if two:
            cells.inserts2[unsafe_offset=local_diagonal] = LOW


def finish_kept_columns[
    dtype: DType, transposed: Bool
](length: Int, columns: Int, column_best: List[Scalar[dtype]], mut kept: List[Int]):
    """Exports per-column best scores ordered along the reference."""
    kept = List[Int](length=length + 1, fill=0)
    for letters in range(length + 1):
        kept[letters] = Int(column_best[(columns - letters) if transposed else letters])


@always_inline
def is_zdrop[
    transposed: Bool
](
    best: Int, most: Int, diagonal: Int, furthest: Int, best_diagonal: Int, best_row: Int, zdrop: Int, slack: Int
) -> Bool:
    """Whether a diagonal's best fell more than `zdrop` plus gap slack below the best so far."""
    var lean = (diagonal - 2 * furthest) if transposed else (2 * furthest - diagonal)
    var best_lean = (best_diagonal - 2 * best_row) if transposed else (2 * best_row - best_diagonal)
    return best - most > zdrop + slack * abs(lean - best_lean)


def sweep_anywhere_strips[
    pieces: Int, dtype: DType, width: Int, transposed: Bool, local: Bool, columns_kept: Bool, compared: Bool
](
    down_letters: ImmSpan[UInt8, _],
    across_letters: ImmSpan[UInt8, _],
    costs: Costs,
    bounds: SweepBounds,
    substitute: SubstitutionLanes[width, dtype, compared],
    gaps: GapLanes[dtype, width],
    mut column_best: List[Scalar[dtype]],
    mut top: List[Scalar[dtype]],
    mut top_deletes: List[Scalar[dtype]],
    mut top_deletes2: List[Scalar[dtype]],
    strip: Int,
) -> Tuple[Int, Int, Int, Bool]:
    """Local/extension strip sweep (`kind != FROM_EDGE`), keeping all hot loop state in locals."""
    comptime Lanes = SIMD[dtype, width]
    comptime Value = Scalar[dtype]
    comptime LOW = unreachable[dtype]()
    var rows, columns = bounds.rows, bounds.columns
    var zdrop, slack, down_start = bounds.zdrop, bounds.slack, bounds.down_start
    var zero = Lanes(0)
    var nothing = zero if local else Lanes(LOW)
    var lane_index = lane_indices[dtype, width]()
    var best, best_row, best_diagonal = 0, 0, 0
    var dropped = False
    var top_cells = top.unsafe_ptr()
    var top_delete_cells = top_deletes.unsafe_ptr()
    var top_delete2_cells = top_deletes2.unsafe_ptr()
    var sweep = AntiDiagonals[dtype, width, pieces](down_letters[0 : min(strip, rows)], across_letters, LOW)
    for strip_start in range(0, rows, strip):
        var height = min(strip, rows - strip_start)
        var strip_end = strip_start + height
        var below = strip_end < rows
        if strip_start > 0:
            sweep.reset_strip(down_letters[strip_start:strip_end], LOW)
        var cells = sweep.cells()
        init_strip_corner[pieces, dtype, width, transposed, True](
            cells,
            strip_start,
            height,
            costs,
            bounds,
            top_cells,
            top_delete_cells,
            top_delete2_cells,
            best,
            best_row,
            best_diagonal,
        )
        for local_diagonal in range(2, height + columns + 1):
            var diagonal = strip_start + local_diagonal
            var low = max(1, local_diagonal - columns)
            var high = min(height, local_diagonal - 1)
            var lag = columns - local_diagonal
            var row = low
            var best_lanes = nothing
            var best_step = zero
            var step = Value(0)
            while row <= high:
                var score = cells.step[local, transposed](row, lag, substitute, gaps)
                var counted = score
                if row + width - 1 > high:
                    counted = lane_index.lt(Lanes(Value(high - row + 1))).select(score, nothing)
                comptime if columns_kept:
                    var whole_row = strip_start + row
                    var at = column_best.unsafe_ptr().unsafe_offset(
                        (columns - diagonal + whole_row) if transposed else whole_row
                    )
                    at.unsafe_store(max(at.unsafe_load[width=width](), counted))
                var later = counted.gt(best_lanes) if transposed else counted.ge(best_lanes)
                best_lanes = later.select(counted, best_lanes)
                best_step = later.select(Lanes(step), best_step)
                step += 1
                row += width
            var most = Int(best_lanes.reduce_max())
            if most > 0 and most >= best or (zdrop >= 0 and most < best):
                var furthest = 0 if not transposed else Int.max
                comptime for lane in range(width):
                    if Int(best_lanes[lane]) == most:
                        var at = strip_start + low + Int(best_step[lane]) * width + lane
                        furthest = min(furthest, at) if transposed else max(furthest, at)
                var further = (furthest < best_row) if transposed else (furthest > best_row)
                var placed = most > 0 and (
                    most > best
                    or (most == best and (diagonal > best_diagonal or (diagonal == best_diagonal and further)))
                )
                if placed:
                    best = most
                    best_row = furthest
                    best_diagonal = diagonal
                elif zdrop >= 0 and most < best:
                    if is_zdrop[transposed](best, most, diagonal, furthest, best_diagonal, best_row, zdrop, slack):
                        dropped = True
                        break
            write_strip_borders[pieces, dtype, width, transposed](
                cells,
                local_diagonal,
                diagonal,
                height,
                columns,
                below,
                costs,
                down_start,
                top_cells,
                top_delete_cells,
                top_delete2_cells,
            )
            cells.advance()
        if dropped:
            break
        top_cells[unsafe_offset=0] = edge_score[dtype, transposed](costs, strip_end, down_start, True)
    return (best, best_row, best_diagonal, dropped)


def sweep_local_score_strips[
    pieces: Int, dtype: DType, width: Int, transposed: Bool, compared: Bool
](
    down_letters: ImmSpan[UInt8, _],
    across_letters: ImmSpan[UInt8, _],
    costs: Costs,
    rows: Int,
    columns: Int,
    substitute: SubstitutionLanes[width, dtype, compared],
    gaps: GapLanes[dtype, width],
    mut top: List[Scalar[dtype]],
    mut top_deletes: List[Scalar[dtype]],
    mut top_deletes2: List[Scalar[dtype]],
    strip: Int,
) -> Int:
    """Score-only local (`ANYWHERE`) strip sweep without end coordinates, keeping all hot loop state local."""
    comptime Lanes = SIMD[dtype, width]
    comptime Value = Scalar[dtype]
    comptime LOW = unreachable[dtype]()
    var zero = Lanes(0)
    var lane_index = lane_indices[dtype, width]()
    var best_lanes = zero
    var top_cells = top.unsafe_ptr()
    var top_delete_cells = top_deletes.unsafe_ptr()
    var top_delete2_cells = top_deletes2.unsafe_ptr()
    var sweep = AntiDiagonals[dtype, width, pieces](down_letters[0 : min(strip, rows)], across_letters, LOW)
    for strip_start in range(0, rows, strip):
        var height = min(strip, rows - strip_start)
        var strip_end = strip_start + height
        var below = strip_end < rows
        if strip_start > 0:
            sweep.reset_strip(down_letters[strip_start:strip_end], LOW)
        var cells = sweep.cells()
        cells.two_back[unsafe_offset=0] = top_cells[unsafe_offset=0]
        cells.one_back[unsafe_offset=0] = top_cells[unsafe_offset=1]
        cells.deletes_back[unsafe_offset=0] = top_delete_cells[unsafe_offset=1]
        comptime if pieces == 2:
            cells.deletes2_back[unsafe_offset=0] = top_delete2_cells[unsafe_offset=1]
        cells.one_back[unsafe_offset=1] = 0
        for local_diagonal in range(2, height + columns + 1):
            var diagonal = strip_start + local_diagonal
            var low = max(1, local_diagonal - columns)
            var high = min(height, local_diagonal - 1)
            var lag = columns - local_diagonal
            var row = low
            while row + width - 1 <= high:
                best_lanes = max(best_lanes, cells.step[True, transposed](row, lag, substitute, gaps))
                row += width
            if row <= high:
                var score = cells.step[True, transposed](row, lag, substitute, gaps)
                var counted = lane_index.lt(Lanes(Value(high - row + 1))).select(score, zero)
                best_lanes = max(best_lanes, counted)
            write_strip_borders[pieces, dtype, width, transposed](
                cells,
                local_diagonal,
                diagonal,
                height,
                columns,
                below,
                costs,
                Int.max,
                top_cells,
                top_delete_cells,
                top_delete2_cells,
            )
            cells.advance()
        top_cells[unsafe_offset=0] = 0
    return Int(best_lanes.reduce_max())


def swept_local_score_cells[
    pieces: Int, dtype: DType, width: Int, transposed: Bool, compared: Bool
](reference: Span[UInt8, _], query: Span[UInt8, _], costs: Costs, lookup: SubstitutionLookup,) -> Int:
    """Best local alignment score without end coordinates (see `sweep_local_score_strips`)."""
    comptime Value = Scalar[dtype]
    comptime LOW = unreachable[dtype]()
    var down_letters = query if transposed else reference
    var across_letters = reference if transposed else query
    var rows = len(down_letters)
    var columns = len(across_letters)
    if rows == 0 or columns == 0:
        return 0
    var gaps = make_gap_lanes[pieces, dtype, width, transposed](costs)
    var substitute = lookup.lanes[width, dtype, compared]()
    var strip = strip_rows[dtype, width, pieces]()
    var top = List[Value](length=columns + 1 + width, fill=0)
    var top_deletes = List[Value](length=columns + 1 + width, fill=LOW)
    var top_deletes2 = List[Value](length=columns + 1 + width if pieces == 2 else 0, fill=LOW)
    return sweep_local_score_strips[pieces, dtype, width, transposed, compared](
        down_letters, across_letters, costs, rows, columns, substitute, gaps, top, top_deletes, top_deletes2, strip
    )


def local_score_only_in[
    dtype: DType, width: Int
](
    reference: Span[UInt8, _],
    query: Span[UInt8, _],
    costs: Costs,
    match_score: Int,
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet: Int,
) -> Int:
    """`local_score_only` in lanes of `dtype`, `width` of them."""
    var transposed = len(query) < len(reference)
    if alphabet > 0:
        var table = SubstitutionLookup(substitutions, alphabet)
        if transposed:
            return swept_local_score_cells[1, dtype, width, True, False](reference, query, costs, table)
        return swept_local_score_cells[1, dtype, width, False, False](reference, query, costs, table)
    var lookup = SubstitutionLookup.uniform_of(match_score, -costs.mismatch)
    if costs.pieces() == 2:
        if transposed:
            return swept_local_score_cells[2, dtype, width, True, True](reference, query, costs, lookup)
        return swept_local_score_cells[2, dtype, width, False, True](reference, query, costs, lookup)
    if transposed:
        return swept_local_score_cells[1, dtype, width, True, True](reference, query, costs, lookup)
    return swept_local_score_cells[1, dtype, width, False, True](reference, query, costs, lookup)


def local_score_only(
    reference: Span[UInt8, _],
    query: Span[UInt8, _],
    costs: Costs,
    match_score: Int,
    bits: Int,
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet: Int,
) -> Int:
    """Best local (`ANYWHERE`) alignment score without end coordinates, in lanes of `bits` (16, 32 or 64)
    along the shorter sequence, reading pair scores from `substitutions` over `alphabet` codes where
    `alphabet > 0`, else a uniform match/mismatch scoring."""
    if bits == 16:
        return local_score_only_in[DType.int16, 32](reference, query, costs, match_score, substitutions, alphabet)
    if bits == 32:
        return local_score_only_in[DType.int32, 16](reference, query, costs, match_score, substitutions, alphabet)
    return local_score_only_in[DType.int64, 8](reference, query, costs, match_score, substitutions, alphabet)


def sweep_edge_strips[
    pieces: Int, dtype: DType, width: Int, transposed: Bool, compared: Bool
](
    down_letters: ImmSpan[UInt8, _],
    across_letters: ImmSpan[UInt8, _],
    costs: Costs,
    bounds: SweepBounds,
    substitute: SubstitutionLanes[width, dtype, compared],
    gaps: GapLanes[dtype, width],
    mut top: List[Scalar[dtype]],
    mut top_deletes: List[Scalar[dtype]],
    mut top_deletes2: List[Scalar[dtype]],
    strip: Int,
) -> Tuple[Int, Int, Int, Bool]:
    """Free-end strip sweep (`kind == FROM_EDGE`), keeping all hot loop state in locals."""
    comptime LOW = unreachable[dtype]()
    var rows = bounds.rows
    var columns = bounds.columns
    var down_start = bounds.down_start
    var best = Int.min
    var best_row = 0
    var best_diagonal = 0
    var top_cells = top.unsafe_ptr()
    var top_delete_cells = top_deletes.unsafe_ptr()
    var top_delete2_cells = top_deletes2.unsafe_ptr()
    var sweep = AntiDiagonals[dtype, width, pieces](down_letters[0 : min(strip, rows)], across_letters, LOW)
    for strip_start in range(0, rows, strip):
        var height = min(strip, rows - strip_start)
        var strip_end = strip_start + height
        var below = strip_end < rows
        if strip_start > 0:
            sweep.reset_strip(down_letters[strip_start:strip_end], LOW)
        var cells = sweep.cells()
        init_strip_corner[pieces, dtype, width, transposed, False](
            cells,
            strip_start,
            height,
            costs,
            bounds,
            top_cells,
            top_delete_cells,
            top_delete2_cells,
            best,
            best_row,
            best_diagonal,
        )
        for local_diagonal in range(2, height + columns + 1):
            var diagonal = strip_start + local_diagonal
            var high = min(height, local_diagonal - 1)
            var lag = columns - local_diagonal
            var row = max(1, local_diagonal - columns)
            while row <= high:
                _ = cells.step[False, transposed](row, lag, substitute, gaps)
                row += width
            write_strip_borders[pieces, dtype, width, transposed](
                cells,
                local_diagonal,
                diagonal,
                height,
                columns,
                below,
                costs,
                down_start,
                top_cells,
                top_delete_cells,
                top_delete2_cells,
            )
            cells.advance()
            update_edge_ending[dtype, transposed](
                diagonal,
                strip_start,
                strip_end,
                bounds,
                cells.filled(min(rows - strip_start, height)),
                cells.filled(max(local_diagonal - columns, 0)),
                best,
                best_row,
                best_diagonal,
            )
        top_cells[unsafe_offset=0] = edge_score[dtype, transposed](costs, strip_end, down_start, True)
    return (best, best_row, best_diagonal, False)


def swept_cells[
    pieces: Int, dtype: DType, width: Int, transposed: Bool, kind: Int, columns_kept: Bool, compared: Bool
](
    reference: Span[UInt8, _],
    query: Span[UInt8, _],
    costs: Costs,
    ends: EndsFree,
    highest: Bool,
    lookup: SubstitutionLookup,
    zdrop: Int,
    mut kept: List[Int],
) -> Tuple[Int, Int, Int, Bool]:
    """Best alignment score and end under `kind` (see `anti_diagonals` and `local_alignment`)."""
    comptime Value = Scalar[dtype]
    comptime LOW = unreachable[dtype]()
    var down_letters = query if transposed else reference
    var across_letters = reference if transposed else query
    var bounds = make_sweep_bounds[kind == ANYWHERE, transposed](
        len(down_letters), len(across_letters), costs, ends, highest, zdrop
    )
    if bounds.rows == 0 or bounds.columns == 0:
        return empty_sweep_result[transposed, kind, columns_kept](len(reference), costs, bounds, kept)
    var gaps = make_gap_lanes[pieces, dtype, width, transposed](costs)
    var substitute = lookup.lanes[width, dtype, compared]()
    var strip = bounds.rows if zdrop >= 0 else strip_rows[dtype, width, pieces]()
    var top = List[Value](length=bounds.columns + 1 + width, fill=LOW)
    var top_deletes = List[Value](length=bounds.columns + 1 + width, fill=LOW)
    var top_deletes2 = List[Value](length=bounds.columns + 1 + width if pieces == 2 else 0, fill=LOW)
    for column in range(bounds.columns + 1):
        top[column] = edge_score[dtype, transposed](costs, column, bounds.across_start, False)
    comptime if kind == FROM_EDGE:
        var res = sweep_edge_strips[pieces, dtype, width, transposed, compared](
            down_letters, across_letters, costs, bounds, substitute, gaps, top, top_deletes, top_deletes2, strip
        )
        return (res[0], res[2] - res[1], res[1], res[3]) if transposed else (res[0], res[1], res[2] - res[1], res[3])
    var column_best = List[Value](length=(len(reference) + 1 + width) if columns_kept else 0, fill=0)
    var res = sweep_anywhere_strips[pieces, dtype, width, transposed, kind == ANYWHERE, columns_kept, compared](
        down_letters,
        across_letters,
        costs,
        bounds,
        substitute,
        gaps,
        column_best,
        top,
        top_deletes,
        top_deletes2,
        strip,
    )
    comptime if columns_kept:
        finish_kept_columns[dtype, transposed](len(reference), bounds.columns, column_best, kept)
    return (res[0], res[2] - res[1], res[1], res[3]) if transposed else (res[0], res[1], res[2] - res[1], res[3])


def sweep_bits[kind: Int](costs: Costs, match_score: Int, rows: Int, columns: Int) -> Int:
    """The narrowest lanes every score of the sweep under `costs` fits (see `anti_diagonals.lane_bits`)."""
    return lane_bits[kind == ANYWHERE](
        match_score, costs.dearest_step(), costs_deficit(costs, costs.mismatch, rows, columns), rows, columns
    )


def costs_deficit(costs: Costs, substitution: Int, rows: Int, columns: Int) -> Int:
    """`anti_diagonals.straight_deficit` under `costs`, a pair costing at most `substitution`: its gaps at their
    first piece, which the cheaper piece never passes, the dearer way, a deletion or an insertion."""
    var first_letter = max(costs.opening + costs.extension, costs.deletion_opening + costs.deletion_extension)
    var further_letter = max(costs.extension, costs.deletion_extension)
    return straight_deficit(substitution, first_letter, further_letter, rows, columns)


def swept[
    kind: Int
](
    reference: Span[UInt8, _],
    query: Span[UInt8, _],
    costs: Costs,
    match_score: Int,
    ends: EndsFree = EndsFree(),
    highest: Bool = True,
) -> Tuple[Int, Int, Int, Bool]:
    """`best_end` with its lanes along the shorter sequence, as narrow as the scores allow (see `sweep`)."""
    var unused = List[Int]()
    var no_table = List[Scalar[SubstitutionDType]]()
    return sweep[kind](
        reference,
        query,
        costs,
        match_score,
        ends,
        highest,
        sweep_bits[kind](costs, match_score, len(reference), len(query)),
        no_table,
        0,
        -1,
        unused,
    )


def sweep[
    kind: Int, columns_kept: Bool = False
](
    reference: Span[UInt8, _],
    query: Span[UInt8, _],
    costs: Costs,
    match_score: Int,
    ends: EndsFree,
    highest: Bool,
    bits: Int,
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet: Int,
    zdrop: Int,
    mut kept: List[Int],
) -> Tuple[Int, Int, Int, Bool]:
    """`swept_cells` with its lanes along the shorter sequence, `bits` to a lane, 16, 32 or 64 (see
    `anti_diagonals.lane_bits`), a register's 64 bytes of them, each pair's score read from `substitutions`
    over an alphabet of `alphabet` codes where it is one, else a match earning `match_score`: the one choice
    of type, pieces, orientation and table every sweep's caller makes."""
    if bits == 16:
        return sweep_in[DType.int16, 32, kind, columns_kept](
            reference, query, costs, match_score, ends, highest, substitutions, alphabet, zdrop, kept
        )
    if bits == 32:
        return sweep_in[DType.int32, 16, kind, columns_kept](
            reference, query, costs, match_score, ends, highest, substitutions, alphabet, zdrop, kept
        )
    return sweep_in[DType.int64, 8, kind, columns_kept](
        reference, query, costs, match_score, ends, highest, substitutions, alphabet, zdrop, kept
    )


def sweep_in[
    dtype: DType, width: Int, kind: Int, columns_kept: Bool
](
    reference: Span[UInt8, _],
    query: Span[UInt8, _],
    costs: Costs,
    match_score: Int,
    ends: EndsFree,
    highest: Bool,
    substitutions: ImmSpan[Scalar[SubstitutionDType], _],
    alphabet: Int,
    zdrop: Int,
    mut kept: List[Int],
) -> Tuple[Int, Int, Int, Bool]:
    """`sweep` in lanes of `dtype`, `width` of them."""
    var transposed = len(query) < len(reference)
    if alphabet > 0:
        var table = SubstitutionLookup(substitutions, alphabet)
        if transposed:
            return swept_cells[1, dtype, width, True, kind, columns_kept, False](
                reference, query, costs, ends, highest, table, zdrop, kept
            )
        return swept_cells[1, dtype, width, False, kind, columns_kept, False](
            reference, query, costs, ends, highest, table, zdrop, kept
        )
    var lookup = SubstitutionLookup.uniform_of(match_score, -costs.mismatch)
    if costs.pieces() == 2:
        if transposed:
            return swept_cells[2, dtype, width, True, kind, columns_kept, True](
                reference, query, costs, ends, highest, lookup, zdrop, kept
            )
        return swept_cells[2, dtype, width, False, kind, columns_kept, True](
            reference, query, costs, ends, highest, lookup, zdrop, kept
        )
    if transposed:
        return swept_cells[1, dtype, width, True, kind, columns_kept, True](
            reference, query, costs, ends, highest, lookup, zdrop, kept
        )
    return swept_cells[1, dtype, width, False, kind, columns_kept, True](
        reference, query, costs, ends, highest, lookup, zdrop, kept
    )


@fieldwise_init
struct LocalScores(ImplicitlyCopyable, Writable):
    """A local alignment's best score and where it ends, and the best score of an alignment ending
    elsewhere, as SSW reports them for a mapping quality: `second_score` the best of any cell whose
    reference letters lie more than the window from `reference_end`, at `second_reference_end`, the
    first such column; zero, at zero, when there is none."""

    var score: Int
    var reference_end: Int
    var query_end: Int
    var second_score: Int
    var second_reference_end: Int


def local_scores(
    reference: Span[UInt8, _], query: Span[UInt8, _], costs: Costs, match_score: Int, window: Int
) -> LocalScores:
    """The best local score and where it ends, by the sweep `end_of` runs, and the best of every
    column more than `window` reference letters from that end (see `LocalScores`), from each column's
    best the same sweep keeps."""
    var kept = List[Int]()
    var no_table = List[Scalar[SubstitutionDType]]()
    var found = sweep[ANYWHERE, True](
        reference,
        query,
        costs,
        match_score,
        EndsFree(),
        True,
        sweep_bits[ANYWHERE](costs, match_score, len(reference), len(query)),
        no_table,
        0,
        -1,
        kept,
    )
    var second = 0
    var second_end = 0
    for letters in range(len(kept)):
        if abs(letters - found[1]) <= window:
            continue
        if kept[letters] > second:
            second = kept[letters]
            second_end = letters
    return LocalScores(found[0], found[1], found[2], second, second_end)


def end_of(
    reference: Span[UInt8, _], query: Span[UInt8, _], costs: Costs, match_score: Int
) -> Tuple[Int, Int, Int, Bool]:
    """A local alignment's best score and where it ends (see `best_end`)."""
    return swept[ANYWHERE](reference, query, costs, match_score)


def latest_local_from_end(
    reference: ImmSpan[UInt8, _],
    query: ImmSpan[UInt8, _],
    costs: Costs,
    match_score: Int,
    score: Int,
    end_column: Int,
    end_row: Int,
    eqx: Bool,
    limit: Int,
) raises AlignmentError -> Alignment:
    """The best local alignment ending at `(end_column, end_row)` with optimal score `score`,
    starting as late as an equally good one allows, the shortest, its CIGAR by the left rule: the
    extension back from its end, traced as it searched (see `gap_affine.traced_extension`)."""
    if score == 0:
        return Alignment(0, 0, String(), 0, 0, 0, 0)
    var two = costs.pieces() == 2
    var penalties = rewarded_penalties(match_score, costs)
    rings_within(penalties, end_column, end_row, kept_bytes(limit))
    var head = reference[:end_column]
    var lead = query[:end_row]
    # The best alignment ending at that cell, and starting wherever pays: an extension back from it,
    # which stops on earning the sweep's score, the best any alignment ending there earns.
    var traced = traced_extension[2](head, lead, penalties, eqx, score, limit) if two else traced_extension[1](
        head, lead, penalties, eqx, score, limit
    )
    var back: AffineExtension
    if traced:
        back = traced.take()
        back.cigar = reversed_cigar(back.cigar)
    else:
        # Too many fronts to keep: the extension's own search and split, by the left rule too, over
        # both sequences reversed from the end.
        var head_back = reversed_list(head)
        var lead_back = reversed_list(lead)
        var mirrored = extension_of[2](
            Span(head_back),
            Span(lead_back),
            penalties,
            eqx,
            Anchor.START,
            Band(),
            Ties.RIGHT,
            score,
            limit,
        ) if two else extension_of[1](
            Span(head_back),
            Span(lead_back),
            penalties,
            eqx,
            Anchor.START,
            Band(),
            Ties.RIGHT,
            score,
            limit,
        )
        mirrored.cigar = reversed_cigar(mirrored.cigar)
        back = mirrored^
    return Alignment(
        match_score * back.matches - back.score,
        back.score,
        back.cigar,
        end_column - back.first_length,
        end_column,
        end_row - back.second_length,
        end_row,
    )


def latest_local(
    reference: ImmSpan[UInt8, _], query: ImmSpan[UInt8, _], costs: Costs, match_score: Int, eqx: Bool, limit: Int
) raises AlignmentError -> Alignment:
    """The best local alignment ending as late as an equally good one allows (see `best_end`) and
    starting as late too, the shortest, its CIGAR by the left rule: the extension back from its end,
    traced as it searched (see `gap_affine.traced_extension`)."""
    var found = end_of(reference, query, costs, match_score)
    if found[0] == 0:
        return Alignment(0, 0, String(), 0, 0, 0, 0)
    return latest_local_from_end(reference, query, costs, match_score, found[0], found[1], found[2], eqx, limit)


def local_alignment_from_end(
    reference: ImmSpan[UInt8, _],
    query: ImmSpan[UInt8, _],
    costs: Costs,
    match_score: Int,
    score: Int,
    end_column: Int,
    end_row: Int,
    ties: Ties,
    eqx: Bool,
    limit: Int,
) raises AlignmentError -> Alignment:
    """`local_alignment` given the sweep's `(score, end_column, end_row)`. For `Ties.RIGHT`,
    `(end_column, end_row)` are end coordinates on the reversed sequences."""
    if score == 0:
        return Alignment(0, 0, String(), 0, 0, 0, 0)
    if ties == Ties.LEFT:
        return latest_local_from_end(reference, query, costs, match_score, score, end_column, end_row, eqx, limit)
    var columns = len(reference)
    var rows = len(query)
    var reference_back = reversed_list(reference[columns - end_column : columns])
    var query_back = reversed_list(query[rows - end_row : rows])
    var mirrored = latest_local_from_end(
        Span(reference_back), Span(query_back), costs, match_score, score, end_column, end_row, eqx, limit
    )
    return mirrored.mirrored(columns, rows)


def local_alignment(
    reference: ImmSpan[UInt8, _],
    query: ImmSpan[UInt8, _],
    costs: Costs,
    match_score: Int,
    ties: Ties,
    eqx: Bool,
    limit: Int,
) raises AlignmentError -> Alignment:
    """The best local alignment, a match earning `match_score` (see `Mode.local`).

    `Ties.LEFT` ends it as late as an equally good alignment allows and starts it as late too, the
    shortest, its CIGAR by the left rule (see `latest_local`); `Ties.RIGHT` is that over both sequences
    reversed, read backwards, as for every other mode: it starts and ends as early as it may, gaps
    right."""
    if ties == Ties.LEFT:
        return latest_local(reference, query, costs, match_score, eqx, limit)
    var columns = len(reference)
    var rows = len(query)
    var reference_back = reversed_list(reference)
    var query_back = reversed_list(query)
    var mirrored = latest_local(Span(reference_back), Span(query_back), costs, match_score, eqx, limit)
    if mirrored.score == 0:
        return mirrored^
    return mirrored.mirrored(columns, rows)


def started_span[
    B: def(List[UInt8], List[UInt8], EndsFree) -> Tuple[Int, Int, Int, Bool]
](
    first: ImmSpan[UInt8, _], second: ImmSpan[UInt8, _], ends: EndsFree, forward: Tuple[Int, Int, Int, Bool], back: B
) -> Tuple[Int, Int, Int, Int, Int]:
    """The span the rule of `Ties.LEFT` names (see `gap_affine.free_ends_alignment`) from a sweep from the edges,
    `forward`, which found the best score and the end on the highest diagonal an optimum reaches: the start on
    the highest of those ending there, by `back`, a sweep over both sequences reversed from that end to the
    letters free at the start, whose lowest diagonal it takes. The score, then the start's and the end's
    columns and rows."""
    var end_column = forward[1]
    var end_row = forward[2]
    var found = back(
        reversed_list(first[:end_column]),
        reversed_list(second[:end_row]),
        EndsFree(0, ends.first_begin, 0, ends.second_begin),
    )
    return (forward[0], end_column - found[1], end_row - found[2], end_column, end_row)


def rewarded_span(
    reference: ImmSpan[UInt8, _], query: ImmSpan[UInt8, _], costs: Costs, match_score: Int, ends: EndsFree
) -> Tuple[Int, Int, Int, Int, Int]:
    """The best score with `ends`' letters free and a match earning `match_score`, and the span the rule
    of `Ties.LEFT` names (see `gap_affine.free_ends_alignment`): its end on the highest diagonal an
    optimum reaches, by a sweep from the edges, and its start on the highest of those ending there, by
    a sweep back from that end over both sequences reversed, to the letters free at the start. The
    score, then the start's and the end's columns and rows."""
    var forward = swept[FROM_EDGE](reference, query, costs, match_score, ends)

    def back(
        head: List[UInt8], lead: List[UInt8], starts: EndsFree
    ) {imm costs, imm match_score} -> Tuple[Int, Int, Int, Bool]:
        """The sweep back, the lowest diagonal of the reversed sequences."""
        return swept[FROM_EDGE](Span(head), Span(lead), costs, match_score, starts, False)

    return started_span(reference, query, ends, forward, back)


def rewarded_alignment(
    reference: ImmSpan[UInt8, _],
    query: ImmSpan[UInt8, _],
    costs: Costs,
    match_score: Int,
    ends: EndsFree,
    ties: Ties,
    eqx: Bool,
    limit: Int,
) raises AlignmentError -> Alignment:
    """The best alignment with the letters `ends` allows free at either end, a match earning
    `match_score` (see `Mode.ends_free`): semi-global with a reward, and with every end free an
    overlap.

    Its span is the one the rule of `ties` names, as for free ends without a reward (see
    `gap_affine.free_ends_alignment`): for `Ties.LEFT` found by sweeps (see `rewarded_span`), for
    `Ties.RIGHT` by the same over both sequences reversed. Between its ends the alignment is a global one
    with a reward, whose letters are fixed, so the reward folds into the costs (see `gap_affine`) and
    the wavefront aligns it, its CIGAR the one `ties` picks. A gap past the free letters at either end
    lies inside the span, as it is paid."""
    var columns = len(reference)
    var rows = len(query)
    var span: Tuple[Int, Int, Int, Int, Int]
    if ties == Ties.RIGHT:
        var reference_back = reversed_list(reference)
        var query_back = reversed_list(query)
        var mirrored = rewarded_span(
            Span(reference_back),
            Span(query_back),
            costs,
            match_score,
            EndsFree(ends.first_end, ends.first_begin, ends.second_end, ends.second_begin),
        )
        span = (mirrored[0], columns - mirrored[3], rows - mirrored[4], columns - mirrored[1], rows - mirrored[2])
    else:
        span = rewarded_span(reference, query, costs, match_score, ends)
    var start_column = span[1]
    var start_row = span[2]
    var end_column = span[3]
    var end_row = span[4]
    if start_column == end_column and start_row == end_row:
        return Alignment(0, span[0], String(), start_column, end_column, start_row, end_row)
    var found = global_rewarded(
        reference[start_column:end_column], query[start_row:end_row], costs, match_score, Band(), ties, eqx, limit
    )
    return Alignment(found[0], span[0], found[1], start_column, end_column, start_row, end_row)


def global_rewarded(
    reference: ImmSpan[UInt8, _],
    query: ImmSpan[UInt8, _],
    costs: Costs,
    match_score: Int,
    band: Band,
    ties: Ties,
    eqx: Bool,
    limit: Int,
) raises AlignmentError -> Tuple[Int, String]:
    """A global alignment with a reward, its letters fixed, so the reward folds into the costs and the
    wavefront finds it, inside `band`, split past `limit` kept diagonals: its cost and CIGAR, or raises
    when none fits the band."""
    var two = costs.pieces() == 2
    var penalties = rewarded_penalties(match_score, costs)
    rings_within(penalties, len(reference), len(query), kept_bytes(limit))
    var found = cigar_within[2](reference, query, penalties, eqx, Int.max, band, ties, limit) if two else cigar_within[
        1
    ](reference, query, penalties, eqx, Int.max, band, ties, limit)
    if not found:
        raise outside(band)
    var cigar = found.take().cigar
    var cost = costs_of_cigar(reference, query, cigar, costs)
    return (cost, cigar^)


def costs_of_cigar(reference: ImmSpan[UInt8, _], query: ImmSpan[UInt8, _], cigar: String, costs: Costs) -> Int:
    """What a CIGAR of `reference` against `query` costs: its substitutions, `M` runs compared letter
    by letter, and each gap run at its direction's cheaper piece."""
    var runs = cigar_runs(cigar)
    var gaps = 0
    for index in range(len(runs[0])):
        var letter = runs[0][index]
        if letter == UInt8(ord("D")) or letter == UInt8(ord("I")):
            gaps += costs.gap(runs[1][index], letter == UInt8(ord("D")))
    return cigar_counts(reference, query, cigar).mismatches * costs.mismatch + gaps
