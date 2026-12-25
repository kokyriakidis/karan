"""
Alignment under gap-affine costs by wavefront, as WFA computes it: every `Costs` in every `Mode` but a
local one, and a `Scoring`'s global score when its table holds one match score and one mismatch score.

The Gotoh recurrence maximizes a score with a reward for every match, which a wavefront cannot
search: it grows by cost, and a match must cost nothing. For a global alignment the reward folds
away (Eizenga and Lindquist, 2022). A path over sequences of `n` and `m` letters with `M`
matches, `X` mismatches, `g` gap runs and `G` gapped letters spends `2M + 2X + G = n + m`, so with
match `a`, mismatch `b`, and a run of `k` costing `o + k e` under the gap penalties,

    a (n + m) - 2 score = 2 (a - b) X + 2 o g + (2 e + a) G,

a sum of non-negative penalties that are zero for a match. Minimizing it is maximizing the score:
mismatch `x = 2 (a - b)`, opening `2 o` and extension `2 e + a`, all divided by their common factor.

The wavefront then runs as in WFA (Marco-Sola et al., 2021): for each cost `s`, three fronts hold
the furthest column every diagonal reaches at exactly that cost, ending in an alignment of two
letters or a gap either way, each built from the fronts `x`, `o + e` and `e` costs back, and the
alignment front slides over matches for free. The work grows with the square of the cost, not with
the matrix, so a close pair costs a small share of a full sweep.

It runs from both ends at once, as BiWFA does (Marco-Sola et al., 2023): a search from the origin
and one from the corner over the reversed sequences, a cost at a time each, until where they
overlap proves the optimum (see `bidirectional`). Each grows to about half the cost, so the two
together step about half the diagonals one search would.

A gap may also cost the least of two affine costs, WFA's two-piece gap-affine model, where one piece
opens cheaply and extends dearly and the other the reverse, so a long gap costs about its length
rather than a short gap's extension a letter. Each piece then has its two gap fronts of its own, built
from its own opening and extension, and the alignment front takes the best of all four; the search,
the meeting inside a gap, which pays that piece's opening once, and the split are otherwise the same.
The number of pieces is a parameter of the search (see `Wavefront`), so a single piece compiles to the
three fronts alone.

A band restricts every move to a range of diagonals (see `Band`): each search clamps its fronts to
it, the backward one mirrored, so the result is the optimum over the alignments inside it, exact,
and a search whose fronts die out proves that none is. Letters left free at the ends start a search
on every diagonal they allow, as WFA2-lib's ends-free alignment starts; an alignment with free ends
finds its span first, by one search from the free side and one back from the end it found, and aligns
the letters between globally (see `free_ends_alignment`). An extension fixes one end of both sequences
and stops wherever the score, with a reward for every match, is best (see `Mode.extension`): the
reward folds into the costs as above, each front knows how far along both sequences it reaches,
and one search from the fixed end finds the best stop, after which the alignment up to it is solved
as a global one.

Of several equally good alignments the CIGAR is always the one a fixed rule picks (see `Ties`), not
whichever the meeting of the two searches happened to give: once they have proved the optimum, the
search from the far end grows on to it, pruned by what the other side kept to the few diagonals an
optimal path passes, and the path is traced back from its end by WFA2-lib's rule. Run from the
corner, that is WFA2-lib's own CIGAR, indels placed right; run from the origin over both sequences
reversed, indels placed left. KSW2's rule (`Ties.KSW2`, the default, minimap2's and plegma's) is a rule of
cells, which a front's furthest reach does not decide; so the forward search keeps its gap layers' columns
too, grows on keeping every front any optimal path passes (see `Wavefront.prune_optimal`), and is walked
back from the corner cell by cell, each test one front's reach (see `ksw2_trace`). A pair split for its
memory, or swept instead, takes WFA2-lib's path, which `ksw_ties` writes again.

For an alignment both searches keep, of every cost, the alignment front's columns and a byte of
which source won each layer (see `History`), five bytes a diagonal where WFA's high-memory mode
keeps twelve, and the path is traced from where they met back to each end (see `trace`). A pair
whose fronts would grow past `HISTORY_LIMIT` is split where an optimal path crosses, which the two
searches find keeping only their last few costs, and each piece is aligned the same way (see
`solve`), so the memory stays bounded whatever the pair.
"""

from .common import UNREACHED
from .cigar import reverse_bytes, reversed_list
from .bit_parallel import append_moves, LEFT
from .errors import AlignmentError, ErrorKind
from .modes import Anchor, Band, Costs, Ties, Mode
from .penalties import (
    ALIGNED,
    along_first,
    ENTRY_MASK,
    FIRST_GAP,
    gap_layer,
    layer_bit,
    layers_of,
    MAX_PIECES,
    MAX_WINDOW,
    Penalties,
    penalties_of,
    rewarded_penalties,
    scaled_penalties,
    SECOND_GAP,
    wavefront_penalties,
)
from .traceback import matched_back, ordered_cigar
from .diagonal import GIVE_UP_SHARE
from .differences import difference_bits, path_bytes, swept_cost, swept_path
from .probes import (
    BACKWARD_STEPS,
    clock,
    FORCE_BIDIRECTIONAL,
    FORCE_NO_SWEEP,
    FORCE_SWEEP,
    ENGINE,
    ENGINE_BIDIRECTIONAL,
    ENGINE_SWEEP,
    ENGINE_WAVEFRONT,
    FORWARD_STEPS,
    MEETS,
    ProbeCounts,
    Tally,
    PROBES,
    SPLITS,
    SWEEP_CELLS,
    SWEEP_NS,
    WAVEFRONT_DIAGONALS,
    WAVEFRONT_NS,
)

from .wavefront import (
    BLOCK_MASK,
    BLOCK_SHIFT,
    BackReach,
    CELLS_PER_STEP,
    CHECK_START,
    CHECK_STRIDE,
    DEFAULT_MAX_MEMORY,
    EndsFree,
    FREE_START,
    Fronts,
    HALTED,
    HISTORY_BLOCK,
    HISTORY_KEPT_PER_LETTER,
    HISTORY_LIMIT,
    History,
    KEPT_BYTES,
    LANES,
    LINE_GUARD,
    MET,
    OPENING,
    ORDINARY_WINDOW,
    OVER,
    OwnLines,
    PADDING,
    ROW_PADDING,
    SEARCH_DIAGONALS,
    SEARCH_MEETS,
    SEARCH_SPLITS,
    SEARCH_STEPS,
    SEARCH_SWEPT_CELLS,
    SEARCH_SWEPT_NS,
    SWEEP,
    SWEEP_INSTEAD,
    Slot,
    Wavefront,
    kept_bytes,
    opened_bit,
    padded,
    padded_into,
    rings_fit,
    rings_refused,
    rings_within,
    step,
    unreach,
)


@fieldwise_init
struct Meeting(ImplicitlyCopyable, TrivialRegisterPassable):
    """A cell an optimal path passes, in one layer, and what it costs from each end: the forward front
    of `forward_cost` reaches it on `diagonal`, and the backward front of `backward_cost` comes back
    to it, in the same layer for a gap, which then pays its opening once for both halves."""

    var cost: Int
    var layer: Int
    var diagonal: Int
    var column: Int
    var forward_cost: Int
    var backward_cost: Int

    @staticmethod
    def none() -> Meeting:
        """No meeting yet, dearer than any."""
        return Meeting(Int.max, ALIGNED, 0, 0, 0, 0)


@always_inline
def meet[
    pieces: Int
](
    mut forward: Wavefront[pieces],
    forward_cost: Int,
    mut backward: Wavefront[pieces],
    backward_cost: Int,
    mut best: Meeting,
):
    """Lowers `best` to where the forward fronts of one cost and the backward fronts of another
    overlap, if that costs less (see `overlap`). Most pairs of costs can do neither, which the two
    checks here show in place: a call apiece was a fifth of a short read's time."""
    forward.probe.add(SEARCH_MEETS, 1)
    if forward_cost + backward_cost - forward.penalties.widest_opening[pieces]() >= best.cost:
        return
    var ahead = forward.fronts.back(forward.cost - forward_cost)
    var behind = backward.fronts.back(backward.cost - backward_cost)
    # A front's furthest anti-diagonal bounds all its layers': the two must add up to the matrix's.
    if forward.fronts.reach[ahead] + backward.fronts.reach[behind] < forward.columns + forward.rows:
        return
    overlap(forward, forward_cost, backward, backward_cost, best)


@inline(.never)
def overlap[
    pieces: Int
](
    mut forward: Wavefront[pieces],
    forward_cost: Int,
    mut backward: Wavefront[pieces],
    backward_cost: Int,
    mut best: Meeting,
):
    """`meet`'s search of the diagonals both fronts hold, for the cheapest place they overlap.

    The backward front's diagonal `target - k` mirrors the forward's `k`, and its column `c` the
    forward's `columns - c`. Two alignment fronts overlap where their columns add up to `columns` or
    more: the forward path reaches a cell the backward one comes back past, and edit costs never fall
    along a diagonal, so the cell costs at most the sum. Two gap fronts of one layer overlap the same
    way, at a cell inside the gap both may hold, and join into one gap of one opening, its piece's.
    """
    var columns = forward.columns
    var rows = forward.rows
    var penalties = forward.penalties
    var total = forward_cost + backward_cost
    var ahead = forward.fronts.back(forward.cost - forward_cost)
    var behind = backward.fronts.back(backward.cost - backward_cost)
    var target = columns - rows
    var low = max(forward.fronts.lows[ahead], target - backward.fronts.highs[behind])
    var high = min(forward.fronts.highs[ahead], target - backward.fronts.lows[behind])
    var aligned = forward.fronts.row(ahead, ALIGNED)
    var back_aligned = backward.fronts.row(behind, ALIGNED)
    var stride = forward.fronts.stride
    var back_stride = backward.fronts.stride

    @inline(.always)
    def check(
        diagonal: Int,
    ) {
        mut best,
        imm aligned,
        imm back_aligned,
        imm stride,
        imm back_stride,
        imm target,
        imm columns,
        imm rows,
        imm total,
        imm penalties,
        imm forward_cost,
        imm backward_cost,
    }:
        """Lowers `best` to a meeting on `diagonal`, by the alignment fronts or a gap both hold, if one costs less."""
        var mirrored = target - diagonal
        var column = Int(aligned[unsafe_offset=diagonal])
        if total < best.cost and column + Int(back_aligned[unsafe_offset=mirrored]) >= columns:
            best = Meeting(total, ALIGNED, diagonal, column, forward_cost, backward_cost)
        comptime for layer in range(1, layers_of[pieces]()):
            var joined = total - penalties.opening_of(layer)
            if joined < best.cost:
                var gap = Int(aligned[unsafe_offset=layer * stride + diagonal])
                var back_gap = Int(back_aligned[unsafe_offset=layer * back_stride + mirrored])
                if gap + back_gap >= columns:
                    comptime if along_first(layer):
                        # A cell inside a gap of the first sequence's letters has consumed one of them either way.
                        var cell = min(gap, min(columns - 1, rows + diagonal))
                        if cell >= max(max(1, diagonal), columns - back_gap):
                            best = Meeting(joined, layer, diagonal, cell, forward_cost, backward_cost)
                    else:
                        # And inside a gap of the second's, one of its rows either way.
                        var cell = min(gap, rows + diagonal - 1)
                        if cell >= max(diagonal + 1, columns - back_gap):
                            best = Meeting(joined, layer, diagonal, cell, forward_cost, backward_cost)

    # A lane group at a time, and the cells of a group that might meet one by one. An alignment front
    # reaches as far as either gap front of its cost, so where no two alignment fronts overlap, no
    # two gap fronts do.
    comptime Lanes = SIMD[DType.int32, LANES]
    var needed = Lanes(Int32(columns))
    var diagonal = low
    while diagonal + LANES - 1 <= high:
        var mirrored = target - diagonal - LANES + 1
        var meets = (
            aligned.unsafe_offset(diagonal).unsafe_load[width=LANES]()
            + back_aligned.unsafe_offset(mirrored).unsafe_load[width=LANES]().reversed()
        ).ge(needed)
        if meets.reduce_or():
            for lane in range(LANES):
                check(diagonal + lane)
        diagonal += LANES
    while diagonal <= high:
        check(diagonal)
        diagonal += 1


@always_inline
def bidirectional_done[
    cost_only: Bool
](
    forward_cost: Int,
    backward_cost: Int,
    o: Int,
    window: Int,
    ceiling: Int,
    best_cost: Int,
    forward_whole: Int,
    backward_whole: Int,
) -> Int:
    """Returns `MET`, `OVER`, or -1 when the bidirectional search must keep growing."""
    var reached = 2 * min(forward_cost, backward_cost)
    # The cap first: an optimum just past it proves itself at the same reach.
    # Subtracted, not added: a ceiling near `Int.max` would wrap past it.
    if best_cost > ceiling and reached - o - window >= ceiling:
        return OVER
    if best_cost != Int.max and reached >= best_cost - 1 + o + window:
        return MET
    comptime if cost_only:
        var whole = max(forward_whole, backward_whole)
        if best_cost <= whole + 1 or (ceiling < Int.max and ceiling <= whole):
            return OVER if best_cost > ceiling else MET
    return -1


@always_inline
def step_bidirectional_forward[
    pieces: Int, record: Bool
](
    mut forward: Wavefront[pieces],
    mut backward: Wavefront[pieces],
    mut best: Meeting,
    window: Int,
    mut forward_whole: Int,
):
    """Advances the forward search by one cost and checks intersections with the backward ring."""
    var before = forward.cost
    forward.advance[record]()
    var ahead = forward.cost
    var lowest = max(0, ahead - window, backward.cost - window)
    # A front that reached no cell meets nothing. Under gap costs far dearer than a mismatch most
    # costs are reachable by no path, and checking each against every cost of the other side's
    # window took a pair of 16 letters a second and a half at an opening of 100,000.
    if forward.reached_at(ahead):
        for behind in range(lowest, backward.cost + 1):
            meet(forward, ahead, backward, behind, best)
    if lowest == 0 and forward_whole == before:
        forward_whole = ahead


@always_inline
def step_bidirectional_backward[
    pieces: Int, record: Bool
](
    mut forward: Wavefront[pieces],
    mut backward: Wavefront[pieces],
    mut best: Meeting,
    window: Int,
    mut backward_whole: Int,
):
    """Advances the backward search by one cost and checks intersections with the forward ring."""
    var before = backward.cost
    backward.advance[record]()
    var behind = backward.cost
    var lowest = max(0, behind - window, forward.cost - window)
    if backward.reached_at(behind):
        for ahead in range(lowest, forward.cost + 1):
            meet(forward, ahead, backward, behind, best)
    if lowest == 0 and backward_whole == before:
        backward_whole = behind


@always_inline
def exceeds_sweep_budget[
    pieces: Int
](forward: Wavefront[pieces], backward: Wavefront[pieces], spent: Int, letters: Int, budget: Int) -> Bool:
    """Whether the projected quadratic wavefront work exceeds the remaining full-sweep budget."""
    var work = forward.work + backward.work
    if work * GIVE_UP_SHARE < budget:
        return False
    var projected = spent * letters // max(forward.furthest + backward.furthest, 1)
    var ratio = Float64(projected) / Float64(spent)
    return Float64(work) * (ratio * ratio - 1.0) > Float64(budget - work)


def bidirectional[
    pieces: Int, record: Bool, cost_only: Bool = False
](
    mut forward: Wavefront[pieces],
    mut backward: Wavefront[pieces],
    mut best: Meeting,
    give_up: Bool,
    limit: Int,
    ceiling: Int = Int.max,
    grown_alone: Bool = False,
) -> Int:
    """Grows the two searches a cost at a time each in turn, lowering `best` to the cheapest place an
    optimal path splits between them, until no cheaper one is left unchecked: `MET`. `OVER` once no
    path can cost `ceiling` or less, or none stays inside the band; `SWEEP` once a full sweep would be
    cheaper, with `give_up`; `HALTED`, with `record`, once the kept fronts would pass `limit` entries, and
    the searches may resume.

    Each new front is checked against the other side's last `window` costs, which its ring holds. Every
    optimal path has a cell, between two moves or inside a gap, whose costs from the two ends differ by
    at most `window`, the dearest single move: the difference rises from `-cost` to `cost` in steps of
    at most twice that. So once both sides have passed half of `best`, plus the dearest gap opening the
    two halves both paid and `window`, no cheaper path is left unchecked. Each side then grows to about
    half the optimum, and the two together about half the diagonals one search grows alone. By the
    same count, once both have passed half of `ceiling` with that margin and found nothing within it,
    nothing is, and a capped search stops there, short of the optimum.

    With `cost_only`, when only `best.cost` matters and not where the path splits, the search may stop
    sooner. The other side's start, its cost-0 front, is where every path ends: so once a side's every
    cost up to `c` has been checked against it, every path costing `c` or less has been found, and a
    best within one of `c` is the optimum. The ring holds that front only while the other side is
    within `window` of its start, so this ends the search on the cheap pairs, two cheap searches where
    the margin above would grow both to past `o + window`, which on short reads differing in a few
    letters was most of their time. Where the path splits may then differ among equally cheap ones, so
    an alignment, which the split decides, keeps the margin.

    With `grown_alone`, the forward search has grown by itself, no further than its ring holds every
    cost it grew, checking at each cost that it had not reached the end (see `alone`): what
    meeting the backward search's start at each of those costs would have checked.
    """
    var columns = forward.columns
    var rows = forward.rows
    var letters = columns + rows
    var o = forward.penalties.widest_opening[pieces]()
    var window = forward.penalties.window[pieces]()
    # Each side's costs, from 0 up, every one of which met the other side's start: -1 for none.
    var forward_whole = -1
    var backward_whole = -1
    if grown_alone:
        forward_whole = forward.cost
        backward_whole = 0
    elif forward.cost == 0 and backward.cost == 0:
        meet(forward, 0, backward, 0, best)
        forward_whole = 0
        backward_whole = 0
    var budget = columns * rows // CELLS_PER_STEP
    var next_check = CHECK_START
    while True:
        # Rings past their cap prove nothing more: the caller refuses the pair (see `WavefrontSpace.cap_rings`).
        if forward.fronts.full or backward.fronts.full:
            return OVER
        var done = bidirectional_done[cost_only](
            forward.cost, backward.cost, o, window, ceiling, best.cost, forward_whole, backward_whole
        )
        if done >= 0:
            return done
        if forward.cost <= backward.cost:
            step_bidirectional_forward[pieces, record](forward, backward, best, window, forward_whole)
        else:
            step_bidirectional_backward[pieces, record](forward, backward, best, window, backward_whole)
        # A band can starve a search: once its last `window` costs reached nothing, no later one will,
        # and the costs the other side may still meet it at have passed.
        if best.cost == Int.max and (
            forward.cost - forward.last_reached > window + 1 or backward.cost - backward.last_reached > window + 1
        ):
            return OVER
        comptime if record:
            if forward.history.kept + backward.history.kept > limit:
                return HALTED
        var spent = forward.cost + backward.cost
        if give_up and spent >= next_check:
            next_check = spent + CHECK_STRIDE
            # Real reads gather their errors at the ends, so an early projection runs high; only once
            # wavefront work reaches a share of the sweep's does a doomed search yield (see `GIVE_UP_SHARE`).
            if exceeds_sweep_budget[pieces](forward, backward, spent, letters, budget):
                return SWEEP


def wavefront_score(first: ImmSpan[UInt8, _], second: ImmSpan[UInt8, _], penalties: Penalties) -> Optional[Int]:
    """The optimal global score of two encoded sequences, or None once a full sweep would be cheaper."""
    var letters = len(first) + len(second)
    if len(first) == 0 or len(second) == 0:
        return penalties.score(gapped_cost[1](penalties, letters, len(second) == 0), letters)
    var forward = Wavefront[1](first, second, penalties, FREE_START, False, False)
    var backward = Wavefront[1](first, second, penalties, FREE_START, False, True)
    var best = Meeting.none()
    var status = bidirectional[1, False, cost_only=True](forward, backward, best, True, Int.max)
    if status == SWEEP and difference_bits[1](penalties) > 0:
        return penalties.score(swept_cost[1](first, second, penalties), letters)
    if status != MET:
        return None
    return penalties.score(best.cost, letters)


def wavefront_distance[
    pieces: Int
](
    first: Span[UInt8, _],
    second: Span[UInt8, _],
    penalties: Penalties,
    ceiling: Int,
    ends_free: EndsFree = EndsFree(),
    band: Band = Band(),
) -> Int:
    """The least cost of a global alignment of two encoded sequences, the letters `ends_free` allows
    left unaligned for nothing, inside `band`, or -1 when every one costs more than `ceiling` or none
    stays inside: the two searches keeping only their rings, no fronts for a traceback."""
    var space = WavefrontSpace()
    return wavefront_distance[pieces](first, second, penalties, ceiling, space, ends_free, band)


def wavefront_distance[
    pieces: Int
](
    first: Span[UInt8, _],
    second: Span[UInt8, _],
    penalties: Penalties,
    ceiling: Int,
    mut space: WavefrontSpace,
    ends_free: EndsFree = EndsFree(),
    band: Band = Band(),
) -> Int:
    """`wavefront_distance` through `space`'s searches, begun afresh over this pair: a batch's worker
    keeps one space for all its pairs, which then allocate nothing."""
    var columns = len(first)
    var rows = len(second)
    if columns == 0 or rows == 0:
        var letters = unpaid_letters(columns, rows, ends_free, band)
        var cost = gapped_cost[pieces](penalties, letters, rows == 0)
        return cost if letters >= 0 and cost <= ceiling else -1
    comptime if pieces == 1:
        return searched_distance[1](space.forward, space.backward, first, second, penalties, ceiling, ends_free, band)
    else:
        return searched_distance[2](space.forward2, space.backward2, first, second, penalties, ceiling, ends_free, band)


def searched_distance[
    pieces: Int
](
    mut forward: Optional[Wavefront[pieces]],
    mut backward: Optional[Wavefront[pieces]],
    first: Span[UInt8, _],
    second: Span[UInt8, _],
    penalties: Penalties,
    ceiling: Int,
    ends_free: EndsFree,
    band: Band,
) -> Int:
    """The two searches of `wavefront_distance`, built the first time and begun afresh after: the
    forward one first by itself, while it may (see `alone`), and the backward one only for a
    pair that has not ended by then."""
    begun(
        forward, first, second, penalties, FREE_START, False, False, ends_free.first_begin, ends_free.second_begin, band
    )
    var whole_end = ends_free.first_end == 0 and ends_free.second_end == 0
    var grown_alone = whole_end and not FORCE_BIDIRECTIONAL
    # A forced sweep takes a pair it can from the start.
    var columns = len(first)
    var rows = len(second)
    var sweepable = (
        whole_end
        and ends_free.first_begin == 0
        and ends_free.second_begin == 0
        and band.covers(columns, rows)
        and difference_bits[pieces](penalties) > 0
        and not FORCE_NO_SWEEP
    )
    if FORCE_SWEEP and sweepable:
        return swept_distance[pieces](forward.value(), first, second, penalties, ceiling)
    if grown_alone:
        var found = alone(forward.value(), ceiling)
        if found != GROWING:
            return found
    var mirrored = band.mirrored(len(first) - len(second))
    begun(
        backward, first, second, penalties, FREE_START, False, True, ends_free.first_end, ends_free.second_end, mirrored
    )
    var best = Meeting.none()
    # A global pair with the whole matrix open may take the sweep in differences once it would finish first.
    var status = bidirectional[pieces, False, cost_only=True](
        forward.value(), backward.value(), best, sweepable, Int.max, ceiling, grown_alone
    )
    if status == SWEEP:
        return swept_distance[pieces](forward.value(), first, second, penalties, ceiling)
    if status != MET:
        return -1
    return best.cost


def swept_distance[
    pieces: Int
](
    mut forward: Wavefront[pieces], first: Span[UInt8, _], second: Span[UInt8, _], penalties: Penalties, ceiling: Int
) -> Int:
    """`swept_cost`, or -1 past `ceiling`, its time and cells in `forward`'s probes (see `probes`)."""
    var started = clock()
    var cost = swept_cost[pieces](first, second, penalties)
    comptime if PROBES:
        forward.probe.add(SEARCH_SWEPT_NS, clock() - started)
        forward.probe.add(SEARCH_SWEPT_CELLS, len(first) * len(second))
    return cost if cost <= ceiling else -1


def begun[
    pieces: Int
](
    mut search: Optional[Wavefront[pieces]],
    first: Span[UInt8, _],
    second: Span[UInt8, _],
    penalties: Penalties,
    origin: Int,
    record: Bool,
    reverse: Bool,
    free_first: Int = 0,
    free_second: Int = 0,
    band: Band = Band(),
    gaps: Bool = False,
):
    """`search` begun over a new pair as `Wavefront.start` begins it, or built the first time."""
    if search:
        search.value().start(first, second, penalties, origin, record, reverse, free_first, free_second, band, gaps)
    else:
        search = Wavefront[pieces](
            first, second, penalties, origin, record, reverse, free_first, free_second, band, gaps
        )


comptime GROWING = -2
"""`alone`'s answer for a pair it leaves to the two searches."""


def alone[pieces: Int, record: Bool = False](mut search: Wavefront[pieces], ceiling: Int) -> Int:
    """The least cost, found by one search alone, either one, its fronts kept with `record`; -1 once it
    passes `ceiling`; or `GROWING` once the search has grown as far as its ring holds every cost it
    grew, `window` of them, and leaves the rest to the two searches (see `bidirectional`'s
    `grown_alone`).

    Costs grow from 0 up, so the first that reaches the end is the least. A pair differing in a few
    letters ends within those costs, and the other search, its sequences copied and its rings cleared,
    need not begin at all: on short reads at 1% error that was a third of their time. A costlier pair
    loses nothing, the search grown no further than the two would have taken it. Only for an end the
    alignment must reach, the last letter of each: there, reaching the end is one diagonal's front
    reaching the last column, its alignment front holding the gaps' too; the backward search's end is
    the forward one's origin, over both sequences reversed, the same test."""
    var target = search.columns - search.rows
    var window = search.penalties.window[pieces]()
    while True:
        if search.fronts.full:
            return -1
        var slot = search.fronts.current
        if search.fronts.lows[slot] <= target and target <= search.fronts.highs[slot]:
            if Int(search.fronts.row(slot, ALIGNED)[unsafe_offset=target]) >= search.columns:
                return search.cost if search.cost <= ceiling else -1
        if search.cost >= ceiling:
            return -1
        if search.cost >= window:
            return GROWING
        search.advance[record]()


def traced_alone[
    pieces: Int
](
    mut search: Wavefront[pieces], ceiling: Int, mirrored: Bool, limit: Int, mut moves: List[UInt8], ksw2: Bool = False
) -> Int:
    """The search `canonical` would trace grown by itself, its fronts kept, and traced back from the end
    the moment it reaches it, as `canonical` traces it, appending the moves right to left; with
    `mirrored` the search is the backward one, and with `ksw2` the forward one walked by KSW2's rule (see
    `walk_ksw2`). The cost, -1 past `ceiling`, or `GROWING`, nothing
    appended, once the two searches would finish the pair for less.

    The two must each grow past half the cost and a margin, the dearest opening and `window`, before
    they may stop (see `bidirectional`), so a pair of cost `d` costs them about `2 W((d + margin) / 2)`,
    `W(c)` the diagonals a search steps to cost `c`, and this search alone `W(d)`. It grows while what it
    has stepped is no more than the two would step for the cheapest cost still possible, its own: the
    first `margin` costs free, as the backward search grows past them either way, and after them while
    `W(c) <= 2 W((c + margin) / 2)`, measured as it grows. Where the fronts widen with the cost, `W`
    grows with its square and the search hands over at about 2.4 margins; where the sequences' ends
    bound them, `W` grows linearly, the two searches would never step fewer, and it grows to the end, as
    WFA does. It also hands over once its kept fronts pass half of `limit`, or a band starves it. Growing
    alone only through `window` costs, 250 bp Illumina reads at (4, 6, 2) took 1.26 µs a pair on the
    Skylake-X through one aligner, and take 1.20 so, the pairs of 9 to 32 a third less, PacBio HiFi and
    nanopore reads unchanged.

    The handover loses nothing. Its ring holds only its last `window` costs, but every optimal path has a
    cell whose cost from this search's start lies among any `window` costs in a row up to the path's,
    and so among these; the other search, growing from its start while it is the cheaper, meets each of
    its costs against all of them, and this one, having checked at each cost that it had not reached the
    other's start, has met that search's cost 0. Grown on by `canonical` after the two met, the search
    would keep only the diagonals an optimal path passes; kept whole here, it holds those and others,
    and the trace from the end, which steps only from a cell to one an optimal path leaves it by, takes
    the same moves."""
    var columns = search.columns
    var rows = search.rows
    var target = columns - rows
    var window = search.penalties.window[pieces]()
    var margin = search.penalties.widest_opening[pieces]() + window
    # The diagonals stepped through each cost so far, in the search's own list (see `Wavefront.stepped`).
    search.stepped.clear()
    while True:
        if search.fronts.full:
            return -1
        var slot = search.fronts.current
        if search.fronts.lows[slot] <= target and target <= search.fronts.highs[slot]:
            if Int(search.fronts.row(slot, ALIGNED)[unsafe_offset=target]) >= columns:
                if search.cost > ceiling:
                    return -1
                if ksw2:
                    walk_ksw2(search, search.cost, moves)
                else:
                    trace_into(search.history, search.penalties, ALIGNED, search.cost, target, columns, mirrored, moves)
                return search.cost
        if search.cost >= ceiling:
            return -1
        search.stepped.append(search.work)
        var cost = search.cost
        if cost >= margin and search.work > 2 * search.stepped[(cost + margin) // 2]:
            return GROWING
        if search.history.kept > limit // 2 or cost - search.last_reached > window + 1:
            return GROWING
        search.advance[True]()


def recap[pieces: Int](mut search: Optional[Wavefront[pieces]], penalties: Penalties, ring_bytes: Int) -> Bool:
    """`search`'s rings capped at `ring_bytes` (see `WavefrontSpace.cap_rings`), the search built the first time;
    whether they had grown past the last cap."""
    if not search:
        # A search is built over a pair; one letter each, which the first pair's `begun` replaces.
        var letter = StaticString("A").as_bytes()
        search = Wavefront[pieces](letter, letter, penalties, FREE_START, False, False)
    ref fronts = search.value().fronts
    var full = fronts.full
    fronts.ring_bytes = ring_bytes
    fronts.full = False
    return full


struct WavefrontSpace(Movable):
    """A batch worker's two searches of each gap shape, kept from pair to pair so a pair reuses the
    memory the last one's sequences, rings and kept fronts took (see `Wavefront.start`), for a distance
    or an alignment alike. `search_space.SearchSpace` holds it beside the other engines' memory."""

    var forward: Optional[Wavefront[1]]
    var backward: Optional[Wavefront[1]]
    var forward2: Optional[Wavefront[2]]
    var backward2: Optional[Wavefront[2]]
    var costs: Optional[Costs]
    """The costs the last pair took, whose `penalties` a batch's next pairs take again."""
    var penalties: Optional[Penalties]
    var moves: List[UInt8]
    """A global alignment's moves (see `cigar_within`), kept the same way."""

    def __init__(out self):
        """No searches yet: the first pair builds them."""
        self.forward = None
        self.backward = None
        self.forward2 = None
        self.backward2 = None
        self.costs = None
        self.penalties = None
        self.moves = List[UInt8]()

    def cap_rings(mut self, penalties: Penalties, pieces: Int, budget: Int) -> Bool:
        """Caps the rings of the two searches of `pieces` at `budget` bytes between them from now on, building
        them the first time; whether either had grown past the cap before. An engine takes a pair `rings_fit`
        refuses with a cap and refuses it only if its rings do pass it, `Int.max` lifting the cap after."""
        if pieces == 2:
            return recap(self.forward2, penalties, budget // 2) | recap(self.backward2, penalties, budget // 2)
        return recap(self.forward, penalties, budget // 2) | recap(self.backward, penalties, budget // 2)

    def penalties_for(mut self, costs: Costs) raises AlignmentError -> Penalties:
        """`penalties_of(costs)`, worked out once for a batch's costs and not again for each pair: their
        common factor's divisions were a tenth of a short read's time."""
        if not self.costs or self.costs.value() != costs:
            self.penalties = penalties_of(costs)
            self.costs = costs
        return self.penalties.value()

    def tally_into(mut self, mut tally: Tally, started: Int):
        """The wavefronts' probes since the last call into `tally`, in a build with probes
        (see `probes`): their steps, diagonals, meetings, splits and any sweep taken instead, the time
        since `started`, a tally's `start()`, less the sweep's, and which engine settled the pair."""
        comptime if PROBES:
            var steps_forward = 0
            var steps_backward = 0
            var diagonals = 0
            var meets = 0
            var splits = 0
            var cells = 0
            var swept_ns = 0
            if self.forward:
                ref search = self.forward.value()
                steps_forward += search.probe.get(SEARCH_STEPS)
                diagonals += search.probe.get(SEARCH_DIAGONALS)
                meets += search.probe.get(SEARCH_MEETS)
                splits += search.probe.get(SEARCH_SPLITS)
                cells += search.probe.get(SEARCH_SWEPT_CELLS)
                swept_ns += search.probe.get(SEARCH_SWEPT_NS)
                search.probe.reset()
            if self.backward:
                ref search = self.backward.value()
                steps_backward += search.probe.get(SEARCH_STEPS)
                diagonals += search.probe.get(SEARCH_DIAGONALS)
                search.probe.reset()
            if self.forward2:
                ref search = self.forward2.value()
                steps_forward += search.probe.get(SEARCH_STEPS)
                diagonals += search.probe.get(SEARCH_DIAGONALS)
                meets += search.probe.get(SEARCH_MEETS)
                splits += search.probe.get(SEARCH_SPLITS)
                cells += search.probe.get(SEARCH_SWEPT_CELLS)
                swept_ns += search.probe.get(SEARCH_SWEPT_NS)
                search.probe.reset()
            if self.backward2:
                ref search = self.backward2.value()
                steps_backward += search.probe.get(SEARCH_STEPS)
                diagonals += search.probe.get(SEARCH_DIAGONALS)
                search.probe.reset()
            tally.add(FORWARD_STEPS, steps_forward)
            tally.add(BACKWARD_STEPS, steps_backward)
            tally.add(WAVEFRONT_DIAGONALS, diagonals)
            tally.add(MEETS, meets)
            tally.add(SPLITS, splits)
            tally.add(SWEEP_CELLS, cells)
            tally.add(SWEEP_NS, swept_ns)
            # The sweep's time is its own phase; its instructions and cycles stay counted here.
            tally.since(WAVEFRONT_NS, started)
            tally.add(WAVEFRONT_NS, -swept_ns)
            if cells > 0:
                tally.set(ENGINE, ENGINE_SWEEP)
            elif steps_forward > 0 and steps_backward > 0:
                tally.set(ENGINE, ENGINE_BIDIRECTIONAL)
            else:
                tally.set(ENGINE, ENGINE_WAVEFRONT)


def unpaid_letters(columns: Int, rows: Int, ends_free: EndsFree, band: Band) -> Int:
    """The letters a pair with one side empty must pay a gap for, or -1 when no path stays inside the
    band: the other side's, less what its two ends may leave unaligned, the start skipping as many as
    the band and the leading allowance let it and the end stopping as soon as they let it."""
    var length = columns + rows
    var begin = ends_free.first_begin if rows == 0 else ends_free.second_begin
    var end = ends_free.first_end if rows == 0 else ends_free.second_end
    # The path runs along the first row, diagonal `p` after `p` letters, or down the first column, `-p`.
    var least = max(band.low, 0) if rows == 0 else max(-band.high, 0)
    var most = min(band.high, length) if rows == 0 else min(-band.low, length)
    var start = min(min(begin, length), most)
    var stop = max(max(length - end, 0), least)
    if start < least or stop > most:
        return -1
    return max(stop - start, 0)


@inline(.always)
def gapped_cost[pieces: Int](penalties: Penalties, letters: Int, deleted: Bool, continued: Int = -1) -> Int:
    """The cost of aligning `letters` letters against nothing, the first sequence's with `deleted`, else
    the second's: one gap of the cheaper piece that way, or none for no letters; or, with `continued` a
    gap layer, the extensions alone of the gap the letters continue if that is cheaper."""
    if letters == 0:
        return 0
    var layer = gap_layer(0, deleted)
    var cost = penalties.opening_of(layer) + penalties.extension_of(layer) * letters
    comptime if pieces == 2:
        var second = gap_layer(1, deleted)
        cost = min(cost, penalties.opening_of(second) + penalties.extension_of(second) * letters)
    if continued >= 0:
        cost = min(cost, penalties.extension_of(continued) * letters)
    return cost


def trace(
    history: History,
    penalties: Penalties,
    layer: Int,
    cost: Int,
    diagonal: Int,
    column: Int,
    mut moves: List[UInt8],
):
    """An optimal path from the origin to a cell in `layer` that the front of `cost` in that layer
    reaches on `diagonal`, as moves right to left, through every cost's kept fronts.

    The cell need not be the front's furthest, as where the two searches met: every cell short of a
    front on its diagonal costs no more than the front, edit costs never falling along a diagonal. So
    the walk holds a layer, a cost and a cell its front of that cost reaches, and each step follows
    the source that won the front there, which reaches at least as far as any other. In the
    alignment layer that is a substitution from the front `x` back, or a gap layer at the same cost,
    entered after the matches back to its column when the cell lies past it. A gap cell came by a
    letter of its sequence from the diagonal beside it, opened from the alignment front `o + e` back
    or extended from its own layer `e` back, at its layer's `o` and `e`. A cell on the first row or
    column has one path left, a gap along it.
    """
    var x = penalties.mismatch
    var spent = cost
    var current = layer
    var k = diagonal
    var c = column
    while True:
        if current == ALIGNED:
            var row = c - k
            if c == 0:
                append_moves(moves, UInt8(SECOND_GAP), row)
                return
            if row == 0:
                append_moves(moves, UInt8(FIRST_GAP), c)
                return
            if spent == 0:
                # Matches back to where the diagonal starts on the first row or column, whose free
                # letters the walk then takes along that edge.
                var start = max(k, 0)
                append_moves(moves, UInt8(ALIGNED), c - start)
                c = start
                continue
            var source = Int(history.flag(spent, k) & ENTRY_MASK)
            # The column the winning source brought the front to, before its matches.
            var entry: Int
            if source == ALIGNED:
                entry = history.column(spent - x, k) + 1
            else:
                # A gap layer's column is where its run opened, and one letter on per extension.
                var o = penalties.opening_of(source)
                var e = penalties.extension_of(source)
                var opened = opened_bit(source)
                var step = 1 if along_first(source) else -1
                var gap_cost = spent
                var gap_diagonal = k
                var letters = 0
                # A run that reaches cost zero continues a gap the origin was inside, at column zero.
                while gap_cost > 0 and history.flag(gap_cost, gap_diagonal) & opened == 0:
                    gap_cost -= e
                    gap_diagonal -= step
                    letters += 1
                if along_first(source):
                    entry = (
                        letters if gap_cost == 0 else history.column(gap_cost - o - e, gap_diagonal - 1) + letters + 1
                    )
                else:
                    entry = 0 if gap_cost == 0 else history.column(gap_cost - o - e, gap_diagonal + 1)
            if entry <= c:
                append_moves(moves, UInt8(ALIGNED), c - entry)
                c = entry
            if source == ALIGNED:
                moves.append(UInt8(ALIGNED))
                c -= 1
                spent -= x
            else:
                current = source
        else:
            var opened = history.flag(spent, k) & opened_bit(current) != 0
            if along_first(current):
                moves.append(UInt8(FIRST_GAP))
                c -= 1
                k -= 1
                if c == 0:
                    append_moves(moves, UInt8(SECOND_GAP), -k)
                    return
            else:
                moves.append(UInt8(SECOND_GAP))
                k += 1
                if c - k == 0:
                    append_moves(moves, UInt8(FIRST_GAP), c)
                    return
            if opened:
                spent -= penalties.opening_of(current) + penalties.extension_of(current)
                current = ALIGNED
            else:
                spent -= penalties.extension_of(current)


def trace_into(
    history: History,
    penalties: Penalties,
    layer: Int,
    cost: Int,
    diagonal: Int,
    column: Int,
    mirrored: Bool,
    mut moves: List[UInt8],
):
    """`trace`'s moves appended to `moves`, turned back to front in place with `mirrored`, for a backward
    search's path: traced into a list a pair and copied over reversed, they took most of a short read's
    allocations."""
    var start = len(moves)
    trace(history, penalties, layer, cost, diagonal, column, moves)
    if mirrored:
        reverse_bytes(moves.unsafe_ptr().unsafe_offset(start), len(moves) - start)


def ksw2_trace[
    pieces: Int
](
    history: History,
    penalties: Penalties,
    cost: Int,
    columns: Int,
    rows: Int,
    first: ImmPointer[UInt8, _],
    second: ImmPointer[UInt8, _],
    mut moves: List[UInt8],
) -> Bool:
    """The path KSW2's rule picks (`Ties.KSW2`), as moves right to left, walked back from the corner, cost
    `cost`, through a forward search's kept fronts and their gap layers (see `History.gap_layers`), every one
    an optimal path passes kept at its own value (`Wavefront.prune_optimal`). False, the moves left as they
    may stand, if the fronts fail it, which they do not.

    At a cell of the alignment layer the walk takes a match back along its diagonal always: no cell costs
    less than the one before it on its diagonal. At a mismatch it takes, in KSW2's order, the substitution,
    then a gap of the first piece of the first sequence's letters (`D`), of the second's (`I`), the second
    piece's of each, the first that brings the cell its cost; inside a gap it goes on along it unless
    opening it at the cell before brings the gap its cost, which is KSW2's strictly cheaper extension. Each
    test reads a cost no less than the cell it asks about could cost, so it holds exactly where the front
    of that cost reaches the cell: one lookup a move. A cell on the first row or column has one path left, a
    gap along it."""
    var x = penalties.mismatch
    # KSW2's order of the gap layers: each way's pieces the cheaper to open and extend once first.
    var order = Array[Int, 2 * MAX_PIECES](fill=0)
    var deletion = gap_layer(0, True)
    var deletion2 = deletion
    var insertion = gap_layer(0, False)
    var insertion2 = insertion
    comptime if pieces == 2:
        deletion2 = gap_layer(1, True)
        insertion2 = gap_layer(1, False)
        if penalties.opening_of(deletion2) + penalties.extension_of(deletion2) < penalties.opening_of(
            deletion
        ) + penalties.extension_of(deletion):
            swap(deletion, deletion2)
        if penalties.opening_of(insertion2) + penalties.extension_of(insertion2) < penalties.opening_of(
            insertion
        ) + penalties.extension_of(insertion):
            swap(insertion, insertion2)
    order[0] = deletion
    order[1] = insertion
    order[2] = deletion2
    order[3] = insertion2
    var state = ALIGNED
    var spent = cost
    var diagonal = columns - rows
    var column = columns
    while True:
        var row = column - diagonal
        if column == 0:
            append_moves(moves, UInt8(SECOND_GAP), row)
            return True
        if row == 0:
            append_moves(moves, UInt8(FIRST_GAP), column)
            return True
        if state == ALIGNED:
            var run = matched_back(first, second, column, row)
            if run > 0:
                append_moves(moves, UInt8(ALIGNED), run)
                column -= run
                continue
            if history.column(spent - x, diagonal) >= column - 1:
                moves.append(UInt8(ALIGNED))
                column -= 1
                spent -= x
                continue
            var entered = -1
            for index in range(2 * pieces):
                if history.gap_column(order[index], spent, diagonal) >= column:
                    entered = order[index]
                    break
            if entered < 0:
                return False
            state = entered
        else:
            if along_first(state):
                moves.append(UInt8(FIRST_GAP))
                column -= 1
                diagonal -= 1
            else:
                moves.append(UInt8(SECOND_GAP))
                diagonal += 1
            var opened = penalties.opening_of(state) + penalties.extension_of(state)
            if history.column(spent - opened, diagonal) >= column:
                spent -= opened
                state = ALIGNED
            else:
                spent -= penalties.extension_of(state)


def walk_ksw2[pieces: Int](mut search: Wavefront[pieces], cost: Int, mut moves: List[UInt8]):
    """Appends, right to left, the path of cost `cost` KSW2's rule picks through the forward `search`'s kept
    fronts (see `ksw2_trace`), and marks the search `walked`; should the fronts fail it, WFA2-lib's path
    instead, unmarked, for the caller to write again."""
    var start = len(moves)
    var lead = LINE_GUARD
    if ksw2_trace[pieces](
        search.history,
        search.penalties,
        cost,
        search.columns,
        search.rows,
        search.first.unsafe_ptr().unsafe_offset(lead),
        search.second.unsafe_ptr().unsafe_offset(lead),
        moves,
    ):
        search.walked = True
        return
    moves.resize(start, 0)
    trace_into(
        search.history, search.penalties, ALIGNED, cost, search.columns - search.rows, search.columns, False, moves
    )


def canonical_ksw2[
    pieces: Int
](mut ahead: Wavefront[pieces], guide: Wavefront[pieces], total: Int, limit: Int, mut moves: List[UInt8]) -> Bool:
    """`canonical` by KSW2's rule: the forward search `ahead` grown on to `total` keeping every front an
    optimal path passes, and walked back from the corner (see `walk_ksw2`). False, appending nothing, when
    the fronts grown would take the two searches' kept entries past `limit`."""
    if not grown_optimal[pieces](ahead, guide, total, limit):
        return False
    walk_ksw2(ahead, total, moves)
    return True


def canonical[
    pieces: Int
](
    mut ahead: Wavefront[pieces],
    guide: Wavefront[pieces],
    total: Int,
    mirrored: Bool,
    limit: Int,
    mut moves: List[UInt8],
) -> Bool:
    """Appends, right to left, the optimal path `Ties` picks, by growing `ahead` on to the cost `total`
    the two searches proved, pruned to the diagonals an optimal path passes (see `Wavefront.prune`),
    and tracing back from its far end, the corner. With `mirrored`, `ahead` is the backward search,
    whose path runs over both sequences reversed. False, appending nothing, when the fronts grown would
    take the two searches' kept entries past `limit`."""
    # The costs still in the ring first, so the costs grown next read narrow fronts.
    if not grown_end[pieces](ahead, guide, total, limit):
        return False
    var columns = ahead.columns
    var rows = ahead.rows
    trace_into(ahead.history, ahead.penalties, ALIGNED, total, columns - rows, columns, mirrored, moves)
    return True


@always_inline
def begin_solve_searches[
    pieces: Int
](
    mut forward_search: Optional[Wavefront[pieces]],
    mut backward_search: Optional[Wavefront[pieces]],
    first: Span[UInt8, _],
    second: Span[UInt8, _],
    penalties: Penalties,
    start: Int,
    finish: Int,
    keep: Bool,
    whole: Bool,
    mirrored: Bool,
    ksw2: Bool,
    ceiling: Int,
    limit: Int,
    band: Band,
    mut moves: List[UInt8],
) -> Int:
    """Initializes the solver wavefronts and attempts a single-sided trace for whole kept pairs.
    Returns `GROWING` when bidirectional search is needed, otherwise the final cost."""
    var mirrored_band = band.mirrored(len(first) - len(second))
    if whole and mirrored:
        begun(backward_search, first, second, penalties, finish, keep, True, 0, 0, mirrored_band)
        comptime if not FORCE_BIDIRECTIONAL:
            var cost = traced_alone(backward_search.value(), ceiling, True, limit, moves)
            if cost != GROWING:
                return cost
    elif whole:
        begun(forward_search, first, second, penalties, start, keep, False, 0, 0, band, ksw2)
        comptime if not FORCE_BIDIRECTIONAL:
            var cost = traced_alone(forward_search.value(), ceiling, False, limit, moves, ksw2)
            if cost != GROWING:
                return cost
    if not whole or mirrored:
        begun(forward_search, first, second, penalties, start, keep, False, 0, 0, band)
    if not whole or not mirrored:
        begun(backward_search, first, second, penalties, finish, keep, True, 0, 0, mirrored_band)
    return GROWING


@always_inline
def solve_two_sided[
    pieces: Int
](
    mut forward_search: Optional[Wavefront[pieces]],
    mut backward_search: Optional[Wavefront[pieces]],
    first: Span[UInt8, _],
    second: Span[UInt8, _],
    penalties: Penalties,
    start: Int,
    finish: Int,
    limit: Int,
    keep: Bool,
    ceiling: Int,
    band: Band,
    rule: Ties,
    ksw2: Bool,
    give_up: Bool,
    mut moves: List[UInt8],
) -> Int:
    """Runs kept bidirectional search, retrying unkept or splitting if fronts exceed `limit`."""
    var best = Meeting.none()
    if keep:
        var outcome = solve_kept[pieces](
            forward_search.value(),
            backward_search.value(),
            len(first),
            len(second),
            penalties,
            start,
            finish,
            limit,
            ceiling,
            give_up,
            ksw2,
            rule,
            best,
            moves,
        )
        if outcome == _RETRY_SPLIT:
            return solve[pieces](
                forward_search,
                backward_search,
                first,
                second,
                penalties,
                start,
                finish,
                limit,
                moves,
                False,
                ceiling,
                band,
                rule,
            )
        if outcome != _CONTINUE_SPLIT:
            return outcome
    return solve_split[pieces](
        forward_search,
        backward_search,
        first,
        second,
        penalties,
        start,
        finish,
        limit,
        ceiling,
        band,
        rule,
        best,
        moves,
    )


def solve[
    pieces: Int
](
    first: Span[UInt8, _],
    second: Span[UInt8, _],
    penalties: Penalties,
    start: Int,
    finish: Int,
    limit: Int,
    mut moves: List[UInt8],
    keep: Bool = True,
    ceiling: Int = Int.max,
    band: Band = Band(),
    ties: Ties = Ties.LEFT,
    give_up: Bool = False,
) -> Int:
    """`solve` with searches of its own."""
    var forward: Optional[Wavefront[pieces]] = None
    var backward: Optional[Wavefront[pieces]] = None
    return solve[pieces](
        forward, backward, first, second, penalties, start, finish, limit, moves, keep, ceiling, band, ties, give_up
    )


comptime _RETRY_SPLIT = -3
comptime _CONTINUE_SPLIT = -4


@always_inline
def solve_empty_sequence[
    pieces: Int
](columns: Int, rows: Int, penalties: Penalties, start: Int, ceiling: Int, band: Band, mut moves: List[UInt8],) -> Int:
    """Solves the base case where either sequence is empty."""
    # An origin inside a gap along the letters left continues it without a second opening.
    var continued = -1
    if start != FREE_START and start < OPENING and along_first(start) == (rows == 0):
        continued = start
    var letters = unpaid_letters(columns, rows, EndsFree(), band)
    var cost = gapped_cost[pieces](penalties, letters, rows == 0, continued)
    if letters < 0 or cost > ceiling:
        return -1
    append_moves(moves, UInt8(FIRST_GAP), columns)
    append_moves(moves, UInt8(SECOND_GAP), rows)
    return cost


@always_inline
def solve_kept[
    pieces: Int
](
    mut forward: Wavefront[pieces],
    mut backward: Wavefront[pieces],
    columns: Int,
    rows: Int,
    penalties: Penalties,
    start: Int,
    finish: Int,
    limit: Int,
    ceiling: Int,
    give_up: Bool,
    ksw2: Bool,
    rule: Ties,
    mut best: Meeting,
    mut moves: List[UInt8],
) -> Int:
    """Attempts to solve while recording fronts. Returns a final cost (>= -2), `_RETRY_SPLIT`, or
    `_CONTINUE_SPLIT` after resetting histories."""
    var status = bidirectional[pieces, True](forward, backward, best, give_up, limit, ceiling)
    if status == OVER:
        return -1
    if status == SWEEP:
        return SWEEP_INSTEAD
    if status == MET and start == FREE_START and finish == FREE_START:
        var traced: Bool
        if ksw2:
            traced = canonical_ksw2[pieces](forward, backward, best.cost, limit, moves)
        elif rule == Ties.RIGHT:
            traced = canonical[pieces](forward, backward, best.cost, False, limit, moves)
        else:
            traced = canonical[pieces](backward, forward, best.cost, True, limit, moves)
        if traced:
            return best.cost
        # Growing the far end on would keep more than `limit`: split from scratch, as a pair too large is.
        return _RETRY_SPLIT
    if status == MET:
        # The backward walk runs from the meeting to the corner, left to right as the forward path goes.
        trace_into(
            backward.history,
            penalties,
            best.layer,
            best.backward_cost,
            columns - rows - best.diagonal,
            columns - best.column,
            True,
            moves,
        )
        trace(forward.history, penalties, best.layer, best.forward_cost, best.diagonal, best.column, moves)
        return best.cost
    # Too large to keep: the searches go on from where they stopped keeping only their rings.
    forward.probe.add(SEARCH_SPLITS, 1)
    forward.history.reset(0)
    backward.history.reset(0)
    return _CONTINUE_SPLIT


def solve_split[
    pieces: Int
](
    mut forward_search: Optional[Wavefront[pieces]],
    mut backward_search: Optional[Wavefront[pieces]],
    first: Span[UInt8, _],
    second: Span[UInt8, _],
    penalties: Penalties,
    start: Int,
    finish: Int,
    limit: Int,
    ceiling: Int,
    band: Band,
    rule: Ties,
    mut best: Meeting,
    mut moves: List[UInt8],
) -> Int:
    """Finds a split point with ring-only bidirectional search and solves both halves recursively."""
    var columns = len(first)
    var rows = len(second)
    var keep_after: Bool
    var keep_before: Bool
    if (
        bidirectional[pieces, False](forward_search.value(), backward_search.value(), best, False, Int.max, ceiling)
        == OVER
    ):
        return -1
    var column = best.column
    var row = column - best.diagonal
    # A crossing at either end splits nothing: such a pair costs too little for its fronts not to fit.
    if (column == 0 and row == 0) or (column == columns and row == rows):
        return solve[pieces](
            forward_search,
            backward_search,
            first,
            second,
            penalties,
            start,
            finish,
            Int.max,
            moves,
            True,
            Int.max,
            band,
            rule,
        )
    # A crossing inside a gap: the piece after begins in it, and the piece before must end opening it.
    var after_start = best.layer
    var before_finish = FREE_START if best.layer == ALIGNED else OPENING + best.layer
    # The pieces take the same searches over, so what they need of these is read first.
    keep_after = backward_search.value().work // 2 <= limit
    keep_before = forward_search.value().work // 2 <= limit
    _ = solve[pieces](
        forward_search,
        backward_search,
        first[column:],
        second[row:],
        penalties,
        after_start,
        finish,
        limit,
        moves,
        keep_after,
        Int.max,
        band.shifted(column - row),
        rule,
    )
    _ = solve[pieces](
        forward_search,
        backward_search,
        first[:column],
        second[:row],
        penalties,
        start,
        before_finish,
        limit,
        moves,
        keep_before,
        Int.max,
        band,
        rule,
    )
    return best.cost


def solve[
    pieces: Int
](
    mut forward_search: Optional[Wavefront[pieces]],
    mut backward_search: Optional[Wavefront[pieces]],
    first: Span[UInt8, _],
    second: Span[UInt8, _],
    penalties: Penalties,
    start: Int,
    finish: Int,
    limit: Int,
    mut moves: List[UInt8],
    keep: Bool = True,
    ceiling: Int = Int.max,
    band: Band = Band(),
    ties: Ties = Ties.LEFT,
    give_up: Bool = False,
) -> Int:
    """Appends an optimal path's moves right to left and returns its cost, from an origin as `start`
    allows and to a corner the backward search's origin `finish` allows (see `FREE_START`), a global
    alignment inside `band`; or, when every path costs more than `ceiling` or none stays inside, appends
    nothing and returns -1. Free ends take `free_ends_alignment`, which comes here for the letters
    between its span's ends.

    With `keep`, both searches keep every cost's fronts while they stay within `limit` entries. The path
    is then the one `ties` picks, the search from the far end grown on, pruned to an optimal path's
    diagonals, and traced back (see `canonical`); for a piece of a split inside a gap, traced from where
    the searches met instead: back to the origin through the forward fronts, and to the corner through
    the backward ones. A split itself lies where the searches met, so an alignment split once or more
    follows `ties` within each piece, not across. A pair too large is split instead where an optimal
    path crosses, which the two searches find keeping only their rings, as BiWFA does; a crossing inside
    a gap leaves the piece before it to end in that gap and the piece after it to begin there, the
    opening paid once, its piece's. A piece is about a quarter of the pair, its two searches about half
    of the diagonals the pair's search grew from its end, so one that cannot fit skips keeping at once.

    With `give_up`, a pair kept whole whose searches project a full sweep of the matrix finishing first
    appends nothing and returns `SWEEP_INSTEAD`.
    """
    var columns = len(first)
    var rows = len(second)
    if columns == 0 or rows == 0:
        return solve_empty_sequence[pieces](columns, rows, penalties, start, ceiling, band, moves)
    # A whole alignment kept for its traceback begins with the one search `canonical` would trace, the
    # backward one for `Ties.LEFT`, grown by itself while it may (see `traced_alone`); the other begins
    # only for a pair that has not ended by then.
    var whole = keep and start == FREE_START and finish == FREE_START
    # KSW2's rule is walked through the forward search's fronts, a whole pair's alone; a piece of a split,
    # or a pair split after all, takes WFA2-lib's, for the caller to write again (see `Wavefront.walked`).
    var ksw2 = whole and ties == Ties.KSW2
    var rule = Ties.RIGHT if ties == Ties.KSW2 else ties
    var mirrored = rule == Ties.LEFT
    var alone = begin_solve_searches[pieces](
        forward_search,
        backward_search,
        first,
        second,
        penalties,
        start,
        finish,
        keep,
        whole,
        mirrored,
        ksw2,
        ceiling,
        limit,
        band,
        moves,
    )
    if alone != GROWING:
        return alone
    return solve_two_sided[pieces](
        forward_search,
        backward_search,
        first,
        second,
        penalties,
        start,
        finish,
        limit,
        keep,
        ceiling,
        band,
        rule,
        ksw2,
        give_up,
        moves,
    )


def wavefront_align(
    first: ImmSpan[UInt8, _],
    second: ImmSpan[UInt8, _],
    penalties: Penalties,
    alphabet: String,
    limit: Int = HISTORY_LIMIT,
) -> Tuple[Int, String, String]:
    """The optimal global score of two encoded sequences and the gapped rows of an alignment that earns
    it, keeping at most `limit` entries of fronts at once (see `solve`)."""
    var letters = len(first) + len(second)
    var moves = List[UInt8](capacity=letters)
    var forward: Optional[Wavefront[1]] = None
    var backward: Optional[Wavefront[1]] = None
    var cost = global_path[1](forward, backward, first, second, penalties, limit, moves)
    comptime GAP = UInt8(ord("-"))
    var symbols = alphabet.as_bytes()
    var top = List[UInt8](capacity=len(moves))
    var bottom = List[UInt8](capacity=len(moves))
    var column = 0
    var row = 0
    for index in range(len(moves) - 1, -1, -1):
        var move = Int(moves[index])
        if move == ALIGNED:
            top.append(symbols[Int(first[column])])
            bottom.append(symbols[Int(second[row])])
            column += 1
            row += 1
        elif move == FIRST_GAP:
            top.append(symbols[Int(first[column])])
            bottom.append(GAP)
            column += 1
        else:
            top.append(GAP)
            bottom.append(symbols[Int(second[row])])
            row += 1
    return (penalties.score(cost, letters), String(unsafe_from_utf8=top), String(unsafe_from_utf8=bottom))


@fieldwise_init
struct AffineCigar(Copyable, Movable, Writable):
    """The least cost of an alignment of two sequences and an optimal alignment's CIGAR, its free
    letters at either end `D` and `I` runs (see `Alignment` for the CIGAR); `walked` when asked for
    `Ties.KSW2` and the search walked its rule itself, else the CIGAR is another rule's for the caller to
    write again (see `ksw_ties`)."""

    var cost: Int
    var cigar: String
    var walked: Bool


def outside(band: Band) -> AlignmentError:
    """The error of a pair no alignment inside `band` fits, naming its diagonals."""
    return AlignmentError(ErrorKind.OUTSIDE_BAND, String("diagonals ", band.low, "..=", band.high))


def cigar_within[
    pieces: Int
](
    first: ImmSpan[UInt8, _],
    second: ImmSpan[UInt8, _],
    penalties: Penalties,
    eqx: Bool,
    ceiling: Int,
    band: Band = Band(),
    ties: Ties = Ties.LEFT,
    limit: Int = HISTORY_LIMIT,
) -> Optional[AffineCigar]:
    """An optimal global alignment's cost and CIGAR, the one `ties` picks, or None when its cost, in
    `penalties`' units, would pass `ceiling`, or none fits `band`; split past `limit` kept diagonals
    (see `solve`)."""
    var space = WavefrontSpace()
    return cigar_within[pieces](first, second, penalties, eqx, ceiling, space, band, ties, limit)


def cigar_within[
    pieces: Int
](
    first: ImmSpan[UInt8, _],
    second: ImmSpan[UInt8, _],
    penalties: Penalties,
    eqx: Bool,
    ceiling: Int,
    mut space: WavefrontSpace,
    band: Band = Band(),
    ties: Ties = Ties.LEFT,
    limit: Int = HISTORY_LIMIT,
) -> Optional[AffineCigar]:
    """`cigar_within` through `space`'s searches, as `wavefront_distance` takes them (see `global_path`)."""
    # UTF-8 never holds the sentinels' bytes, so the text's own bytes serve as codes. The moves go in the
    # space's buffer, kept from pair to pair, which had been a list a pair, most of a short read's allocations.
    ref moves = space.moves
    moves.clear()
    moves.reserve(len(first) + len(second))
    # KSW2's walk keeps each gap layer's columns too on the search it walks (see `History.gap_layers`): the
    # entries allowed shrink so the bytes stay within the same memory.
    var ksw2 = ties == Ties.KSW2
    var kept = limit * KEPT_BYTES // (KEPT_BYTES + 8 * pieces) if ksw2 else limit
    var cost: Int
    var walked: Bool
    comptime if pieces == 1:
        cost = global_path[1](
            space.forward,
            space.backward,
            first,
            second,
            penalties,
            kept,
            moves,
            ceiling,
            band,
            ties,
        )
        walked = ksw2 and walked_ksw2[1](space.forward, len(first), len(second))
    else:
        cost = global_path[2](
            space.forward2,
            space.backward2,
            first,
            second,
            penalties,
            kept,
            moves,
            ceiling,
            band,
            ties,
        )
        walked = ksw2 and walked_ksw2[2](space.forward2, len(first), len(second))
    if cost < 0:
        return None
    return AffineCigar(cost * penalties.scale, cigar_of_moves(first, second, moves, cost, penalties, eqx), walked)


def global_path[
    pieces: Int
](
    mut forward_search: Optional[Wavefront[pieces]],
    mut backward_search: Optional[Wavefront[pieces]],
    first: Span[UInt8, _],
    second: Span[UInt8, _],
    penalties: Penalties,
    limit: Int,
    mut moves: List[UInt8],
    ceiling: Int = Int.max,
    band: Band = Band(),
    ties: Ties = Ties.LEFT,
) -> Int:
    """`solve` of a whole global alignment, appending an optimal path's moves right to left and returning its
    cost, or -1 past `ceiling` or outside `band`. A pair whose searches project a full sweep of the matrix
    finishing first, the whole matrix open and its flags within `limit`'s bytes, takes the sweep in
    differences instead (see `differences`), which picks the same path by the same rule; `Ties.KSW2`'s it
    leaves to `walked_ksw2`'s caller."""
    var columns = len(first)
    var rows = len(second)
    var sweepable = (
        columns > 0
        and rows > 0
        and band.covers(columns, rows)
        and difference_bits[pieces](penalties) > 0
        and path_bytes(columns, rows) <= limit * KEPT_BYTES
        and not FORCE_NO_SWEEP
    )
    var cost = SWEEP_INSTEAD
    # A forced sweep takes the pair from the start; its search is begun only to hold the probes.
    if FORCE_SWEEP and sweepable:
        begun(forward_search, first, second, penalties, FREE_START, False, False, 0, 0, band)
    else:
        cost = solve[pieces](
            forward_search,
            backward_search,
            first,
            second,
            penalties,
            FREE_START,
            FREE_START,
            limit,
            moves,
            True,
            ceiling,
            band,
            ties,
            sweepable,
        )
    if cost != SWEEP_INSTEAD:
        return cost
    var started = clock()
    cost = swept_path[pieces](first, second, penalties, ties, moves)
    comptime if PROBES:
        forward_search.value().probe.add(SEARCH_SWEPT_NS, clock() - started)
        forward_search.value().probe.add(SEARCH_SWEPT_CELLS, columns * rows)
    return cost if cost <= ceiling else -1


def walked_ksw2[pieces: Int](forward_search: Optional[Wavefront[pieces]], columns: Int, rows: Int) -> Bool:
    """Whether the last `global_path` of a `columns` by `rows` pair under `Ties.KSW2` walked KSW2's rule itself
    (see `Wavefront.walked`), so its path needs no writing again: a pair with no letter on a side has one."""
    if columns == 0 or rows == 0:
        return True
    return Bool(forward_search) and forward_search.value().walked


def cigar_of(
    first: String, second: String, var moves: List[UInt8], cost: Int, penalties: Penalties, eqx: Bool
) -> String:
    """`cigar_of` over the two sequences' bytes."""
    return cigar_of(first.as_bytes(), second.as_bytes(), moves^, cost, penalties, eqx)


def cigar_of(
    first: ImmSpan[UInt8, _],
    second: ImmSpan[UInt8, _],
    var moves: List[UInt8],
    cost: Int,
    penalties: Penalties,
    eqx: Bool,
) -> String:
    """The CIGAR of the moves `solve` appended for two sequences, at that cost."""
    return cigar_of_moves(first, second, moves, cost, penalties, eqx)


def cigar_of_moves(
    first: ImmSpan[UInt8, _],
    second: ImmSpan[UInt8, _],
    mut moves: List[UInt8],
    cost: Int,
    penalties: Penalties,
    eqx: Bool,
) -> String:
    """`cigar_of` over moves the caller keeps, turned left to right in place, which a reused space's buffer
    takes from pair to pair rather than a list a pair."""
    # The CIGAR's room is bounded by the edits: every gapped letter, and a substitution per mismatch cost.
    # Counted 32 moves at a time: a move at a time, the count was most of a short read's CIGAR time.
    comptime CHUNK = 32
    var gapped = 0
    var count = len(moves)
    var at = moves.unsafe_ptr()
    var index = 0
    while index + CHUNK <= count:
        var chunk = at.unsafe_offset(index).unsafe_load[width=CHUNK]()
        gapped += Int(chunk.ne(UInt8(ALIGNED)).cast[DType.uint8]().reduce_add())
        index += CHUNK
    while index < count:
        if at[unsafe_offset=index] != UInt8(ALIGNED):
            gapped += 1
        index += 1
    # Each substitution costs a mismatch, so the cost bounds them; free ones only the moves do.
    var substitutions = cost // penalties.mismatch if penalties.mismatch > 0 else len(moves)
    # Appended right to left: turned in place, then written as they stand, with no copy to order them.
    reverse_bytes(moves.unsafe_ptr(), count)
    return ordered_cigar(first, second, moves.unsafe_ptr(), count, gapped + substitutions, eqx)


@fieldwise_init
struct Spanned(Copyable, Movable, Writable):
    """An optimal alignment with free ends: its cost, and its CIGAR over `first[first_start:first_end]`
    against `second[second_start:second_end]` alone, the letters outside left unaligned for nothing."""

    var cost: Int
    var cigar: String
    var first_start: Int
    var first_end: Int
    var second_start: Int
    var second_end: Int


def first_reached[
    pieces: Int
](
    mut searched: Optional[Wavefront[pieces]],
    first: Span[UInt8, _],
    second: Span[UInt8, _],
    penalties: Penalties,
    reverse: Bool,
    starts: EndsFree,
    band: Band,
    ceiling: Int,
    highest: Bool,
) -> Optional[Tuple[Int, Int, Int]]:
    """The least cost of a path from a start to a stop, both as `starts` allows (its `_begin` letters free
    at the origin's end, its `_end` letters at the far end), by one search from the starts a cost at a
    time, and of the stops it reaches at that cost the one on the highest diagonal, or with `highest`
    false the lowest: the cost, column and row, in the search's own frame, over both sequences reversed
    with `reverse`. None past `ceiling` or when no path stays inside `band`. Both sequences must hold a
    letter.

    One search, not two meeting halfway, because the stop must be the furthest any optimal path
    reaches, which only a front grown to the optimum shows: with wide starts, as a read placed in a
    reference has, the fronts are as wide at every cost and the one search does the two halves' work;
    from one start it does twice theirs, on fronts that are narrow. The search is `searched`'s, begun
    afresh (see `begun`)."""
    var columns = len(first)
    var rows = len(second)
    begun(searched, first, second, penalties, FREE_START, False, reverse, starts.first_begin, starts.second_begin, band)
    # The search taken out while it runs, a value of its own rather than one reached through `searched`.
    var search = searched.take()
    var found = reached_from[pieces](search, columns, rows, penalties, starts, ceiling, highest)
    searched = search^
    return found


def reached_from[
    pieces: Int
](
    mut search: Wavefront[pieces],
    columns: Int,
    rows: Int,
    penalties: Penalties,
    starts: EndsFree,
    ceiling: Int,
    highest: Bool,
) -> Optional[Tuple[Int, Int, Int]]:
    """`first_reached`'s search, begun: grown a cost at a time until a stop is reached."""
    var window = penalties.window[pieces]()
    while True:
        if search.fronts.full:
            return None
        var slot = search.fronts.current
        var low = search.fronts.lows[slot]
        var high = search.fronts.highs[slot]
        if low <= high:
            var front = search.fronts.row(slot, ALIGNED)
            for index in range(high - low + 1):
                var diagonal = high - index if highest else low + index
                var column = Int(front[unsafe_offset=diagonal])
                if column < 0:
                    continue
                var row = column - diagonal
                if (row >= rows and columns - column <= starts.first_end) or (
                    column >= columns and rows - row <= starts.second_end
                ):
                    return (search.cost, column, row)
        if search.cost >= ceiling or search.cost - search.last_reached > window + 1:
            return None
        search.advance[False]()


def grown_end[
    pieces: Int
](mut ahead: Wavefront[pieces], guide: Wavefront[pieces], total: Int, limit: Int = Int.max) -> Bool:
    """Grows `ahead` on to `total`, pruned to the diagonals a path of that cost passes, as the other
    side's kept fronts tell (see `Wavefront.prune`); false once the two keep more than `limit` entries."""
    for lag in range(min(ahead.fronts.slots - 1, ahead.cost) + 1):
        ahead.prune(ahead.fronts.back(lag), ahead.cost - lag, guide.history, total)
    while ahead.cost < total:
        ahead.advance[True]()
        ahead.prune(ahead.fronts.current, ahead.cost, guide.history, total)
        if ahead.history.kept + guide.history.kept > limit or ahead.fronts.full:
            return False
    return True


def grown_optimal[
    pieces: Int
](mut ahead: Wavefront[pieces], guide: Wavefront[pieces], total: Int, limit: Int = Int.max) -> Bool:
    """`grown_end` keeping every front an optimal path passes (see `Wavefront.prune_optimal`), for KSW2's walk."""
    # The reaches are read while `ahead` grows, so held apart from it meanwhile, their memory kept.
    var reach = BackReach()
    swap(reach, ahead.back_reach)
    reach.build(guide.history)
    var grown = True
    for lag in range(min(ahead.fronts.slots - 1, ahead.cost) + 1):
        ahead.prune_optimal(ahead.fronts.back(lag), ahead.cost - lag, reach, total)
    while ahead.cost < total:
        ahead.advance[True]()
        ahead.prune_optimal(ahead.fronts.current, ahead.cost, reach, total)
        if ahead.history.kept + guide.history.kept > limit or ahead.fronts.full:
            grown = False
            break
    swap(reach, ahead.back_reach)
    return grown


def edge_span(length: Int, along_first: Bool, ends_free: EndsFree, band: Band) -> Optional[Tuple[Int, Int]]:
    """With one sequence empty, the alignment lies along the other's edge: where on it the span starts
    and ends, in that sequence's letters, under the rule `free_ends_alignment` follows. The fewest letters
    paid for, the start within the leading allowance and the end within the trailing one, every cell
    on the band; then the end on the highest diagonal, then the start. None when no path fits the band.
    """
    # A cell `p` letters along lies on diagonal `p` along the first sequence, `-p` along the second.
    var lowest = max(band.low, 0) if along_first else max(-band.high, 0)
    var most = min(band.high, length) if along_first else min(-band.low, length)
    var begin = ends_free.first_begin if along_first else ends_free.second_begin
    var finish = ends_free.first_end if along_first else ends_free.second_end
    # The starts allowed, `lowest ..= start_high`, and the stops, `stop_low ..= most`.
    var start_high = min(begin, most)
    var stop_low = max(length - finish, lowest)
    if start_high < lowest or stop_low > most:
        return None
    if stop_low > start_high:
        # Letters to pay for: the fewest is from the last start to the first stop, the only such pair.
        return (start_high, stop_low)
    # Nothing to pay: the start and the end one cell, the highest diagonal both allow, the furthest
    # along the first sequence or the nearest along the second.
    var cell = start_high if along_first else stop_low
    return (cell, cell)


def free_ends_alignment[
    pieces: Int
](
    first: ImmSpan[UInt8, _],
    second: ImmSpan[UInt8, _],
    penalties: Penalties,
    eqx: Bool,
    ceiling: Int,
    ends_free: EndsFree,
    band: Band,
    ties: Ties,
    limit: Int = HISTORY_LIMIT,
) -> Optional[Spanned]:
    """An optimal alignment with the letters `ends_free` allows left unaligned for nothing at either end,
    inside `band`, or None past `ceiling`, in `penalties`' units, or when none fits the band.

    Of the equally good alignments the span comes first, by the rule `Ties.LEFT` names, decided from the
    end back: the end on the highest diagonal an optimal alignment reaches, the furthest along the first
    sequence less the second, and of those ending there the start on the highest diagonal too;
    `Ties.RIGHT` is that over both sequences reversed, the start on the lowest diagonal, then the end.
    The letters between are then a global alignment, its CIGAR the one `ties` picks (see `solve`). A
    search from the starts finds the end (see `first_reached`), none when it is the corner; one back
    from that end alone, narrow, finds the start, none when it is the origin; and a global search the
    CIGAR, which proves the cost when neither search ran. The bit-parallel searches pick the same span
    (see `edit_search`)."""
    var forward: Optional[Wavefront[pieces]] = None
    var backward: Optional[Wavefront[pieces]] = None
    return free_ends_alignment[pieces](
        forward, backward, first, second, penalties, eqx, ceiling, ends_free, band, ties, limit
    )


def empty_free_ends_span[
    pieces: Int
](columns: Int, rows: Int, penalties: Penalties, ceiling: Int, frame_ends: EndsFree, frame_band: Band) -> Optional[
    Tuple[Int, Int, Int, Int]
]:
    """Computes `(start_column, start_row, end_column, end_row)` when either sequence is empty."""
    var found = edge_span(columns + rows, rows == 0, frame_ends, frame_band)
    if not found:
        return None
    var letters = found.value()[1] - found.value()[0]
    if gapped_cost[pieces](penalties, letters, rows == 0) > ceiling:
        return None
    var start_column = found.value()[0] if rows == 0 else 0
    var end_column = found.value()[1] if rows == 0 else 0
    var start_row = found.value()[0] if columns == 0 else 0
    var end_row = found.value()[1] if columns == 0 else 0
    return (start_column, start_row, end_column, end_row)


def find_free_ends_span[
    pieces: Int
](
    mut forward: Optional[Wavefront[pieces]],
    mut backward: Optional[Wavefront[pieces]],
    a: ImmSpan[UInt8, _],
    b: ImmSpan[UInt8, _],
    penalties: Penalties,
    left: Bool,
    frame_ends: EndsFree,
    frame_band: Band,
    ceiling: Int,
) -> Optional[Tuple[Int, Int, Int, Int]]:
    """Finds the optimal free-ends `(start_column, start_row, end_column, end_row)` in the rule's frame."""
    var columns = len(a)
    var rows = len(b)
    # In the rule's frame, both sequences reversed for `Ties.RIGHT`: first the end, a corner when no
    # letter at the far end is free, else the stop on the highest diagonal of a search from the
    # starts, narrow when they are one origin; then the start, the origin when no letter there is
    # free, else the stop on the highest diagonal of a search back from that end alone.
    var cost = -1
    var end_column: Int
    var end_row: Int
    if frame_ends.first_end == 0 and frame_ends.second_end == 0:
        end_column = columns
        end_row = rows
    else:
        var reached = first_reached[pieces](forward, a, b, penalties, left, frame_ends, frame_band, ceiling, True)
        if not reached:
            return None
        cost = reached.value()[0]
        end_column = reached.value()[1]
        end_row = reached.value()[2]
    var start_column: Int
    var start_row: Int
    if frame_ends.first_begin == 0 and frame_ends.second_begin == 0:
        start_column = 0
        start_row = 0
    elif end_column == 0 or end_row == 0:
        # The end on an edge: the path ran along it, from the edge cell the fewest paid letters allow.
        var along = edge_span(
            end_column + end_row,
            end_row == 0,
            EndsFree(frame_ends.first_begin, 0, frame_ends.second_begin, 0),
            frame_band,
        )
        if not along:
            return None
        start_column = along.value()[0] if end_row == 0 else 0
        start_row = along.value()[0] if end_column == 0 else 0
    else:
        var head = a[columns - end_column :] if left else a[:end_column]
        var lead = b[rows - end_row :] if left else b[:end_row]
        var back_starts = EndsFree(0, frame_ends.first_begin, 0, frame_ends.second_begin)
        var back_band = frame_band.mirrored(end_column - end_row)
        var back_ceiling = cost if cost >= 0 else ceiling
        var back = first_reached[pieces](
            backward, head, lead, penalties, not left, back_starts, back_band, back_ceiling, False
        )
        if not back or (cost >= 0 and back.value()[0] != cost):
            return None
        start_column = end_column - back.value()[1]
        start_row = end_row - back.value()[2]
    return (start_column, start_row, end_column, end_row)


def free_ends_alignment[
    pieces: Int
](
    mut forward: Optional[Wavefront[pieces]],
    mut backward: Optional[Wavefront[pieces]],
    first: ImmSpan[UInt8, _],
    second: ImmSpan[UInt8, _],
    penalties: Penalties,
    eqx: Bool,
    ceiling: Int,
    ends_free: EndsFree,
    band: Band,
    ties: Ties,
    limit: Int = HISTORY_LIMIT,
) -> Optional[Spanned]:
    """`free_ends_alignment` through the searches given, built the first time and begun afresh after,
    as a batch's worker keeps them (see `WavefrontSpace`)."""
    var a = first
    var b = second
    var columns = len(a)
    var rows = len(b)
    # The rule runs left to right for `Ties.RIGHT`: its own frame is both sequences reversed, its
    # allowances swapped end for end, and its band seen from the corner.
    var left = ties == Ties.RIGHT
    var frame_ends = EndsFree(
        ends_free.first_end, ends_free.first_begin, ends_free.second_end, ends_free.second_begin
    ) if left else ends_free
    var frame_band = band.mirrored(columns - rows) if left else band
    var found = empty_free_ends_span[pieces](columns, rows, penalties, ceiling, frame_ends, frame_band) if (
        columns == 0 or rows == 0
    ) else find_free_ends_span[pieces](forward, backward, a, b, penalties, left, frame_ends, frame_band, ceiling)
    if not found:
        return None
    var start_column = found.value()[0]
    var start_row = found.value()[1]
    var end_column = found.value()[2]
    var end_row = found.value()[3]
    if left:
        # Found over both sequences reversed: the span turned back.
        var mirrored_start = (columns - end_column, rows - end_row)
        end_column = columns - start_column
        end_row = rows - start_row
        start_column = mirrored_start[0]
        start_row = mirrored_start[1]
    var moves = List[UInt8](capacity=(end_column - start_column) + (end_row - start_row))
    var cost = solve[pieces](
        forward,
        backward,
        a[start_column:end_column],
        b[start_row:end_row],
        penalties,
        FREE_START,
        FREE_START,
        limit,
        moves,
        True,
        Int.max,
        band.shifted(start_column - start_row),
        ties,
    )
    if cost < 0 or cost > ceiling:
        return None
    return Spanned(
        cost * penalties.scale,
        cigar_of(a[start_column:end_column], b[start_row:end_row], moves^, cost, penalties, eqx),
        start_column,
        end_column,
        start_row,
        end_row,
    )


@fieldwise_init
struct AffineExtension(Copyable, Movable, Writable):
    """The best score of an alignment fixed at one end of both sequences and free to stop anywhere, the
    letters of each it covers from that end, the matches among them, the alignment as a CIGAR over
    those letters alone (see `Alignment`), and whether a Z-drop gave the search up."""

    var score: Int
    var first_length: Int
    var second_length: Int
    var matches: Int
    var cigar: String
    var dropped: Bool


def front_top[pieces: Int](mut search: Wavefront[pieces], reward: Int, scale: Int) -> Tuple[Int, Int]:
    """The best score any layer of the current front reaches, gaps' included, and its diagonal; `Int.min` for a
    front reaching nothing. A point inside a gap is a cell an alignment passes, which KSW2's Z-drop weighs as it
    does any other (`ksw_extd2` takes each anti-diagonal's best over all its states)."""
    var slot = search.fronts.current
    var cost = search.cost
    var top = Int.min
    var top_diagonal = 0
    comptime for layer in range(layers_of[pieces]()):
        var front = search.fronts.row(slot, layer)
        for diagonal in range(search.fronts.lows[slot], search.fronts.highs[slot] + 1):
            var column = Int(front[unsafe_offset=diagonal])
            if column < 0:
                continue
            var value = reward * (2 * column - diagonal) - scale * cost
            if value > top:
                top = value
                top_diagonal = diagonal
    return (top, top_diagonal)


def front_best[pieces: Int](mut search: Wavefront[pieces], reward: Int, scale: Int) -> Tuple[Int, Int, Int]:
    """The best score an extension's current front reaches, a match earning `reward` and its cost in units of
    `scale`, on its first diagonal to reach it, and that diagonal's column; `Int.min` for a front reaching
    nothing."""
    var slot = search.fronts.current
    var cost = search.cost
    var front = search.fronts.row(slot, ALIGNED)
    var top = Int.min
    var top_diagonal = 0
    var top_column = 0
    for diagonal in range(search.fronts.lows[slot], search.fronts.highs[slot] + 1):
        var column = Int(front[unsafe_offset=diagonal])
        if column < 0:
            continue
        var value = reward * (2 * column - diagonal) - scale * cost
        if value > top:
            top = value
            top_diagonal = diagonal
            top_column = column
    return (top, top_diagonal, top_column)


@always_inline
def extend_column_zero[
    pieces: Int
](rows: Int, penalties: Penalties, band: Band, zdrop: Int, drop_extension: Int) -> Tuple[Int, Int, Int, Bool, Int, Int]:
    """Handles extension when the first sequence is empty, checking column-0 Z-drop."""
    if zdrop >= 0:
        # Column 0 alone: a gap of `j` query letters drops by `costs.gap(j, False) - drop_extension * j`,
        # non-decreasing in `j` since `drop_extension` is the cheapest extension, so its peak lies at the end.
        var reach_j = min(rows, -band.low)
        if reach_j > 0:
            var gap_wfa = gapped_cost[pieces](penalties, reach_j, False)
            var drop2 = Int128(penalties.scale) * Int128(gap_wfa) - Int128(penalties.reward) * Int128(reach_j)
            if drop2 > Int128(2) * (Int128(zdrop) + Int128(drop_extension) * Int128(reach_j)):
                return (0, 0, 0, True, -1, -1)
    return (0, 0, 0, False, -1, -1)


@always_inline
def extend_beyond(
    reward: Int, scale: Int, columns: Int, rows: Int, shortest: Int, cheapest: Int, threshold: Int, next: Int
) -> Bool:
    """Whether no point a cost of `next` or more reaches scores past `threshold`, twice over: none
    covers more than every letter, and `i + j` is at most twice the shorter sequence plus `|i - j|`,
    which a path pays at least the cheapest extension a letter to reach. The products in 128 bits: an
    end bonus far past any score puts `threshold` far below them."""
    var limit = Int128(threshold)
    return Int128(reward) * Int128(columns + rows) - Int128(scale) * Int128(next) <= limit or (
        Int128(2) * Int128(reward) * Int128(shortest) - limit
    ) * Int128(cheapest) <= Int128(next) * (Int128(scale) * Int128(cheapest) - Int128(reward))


@always_inline
def update_zdrop_best[
    pieces: Int
](
    mut search: Wavefront[pieces],
    reward: Int,
    scale: Int,
    zdrop: Int,
    drop_extension: Int,
    ring: Int,
    mut recent: List[Int],
    mut recent_diagonal: List[Int],
    mut best: Int,
    mut best_cost: Int,
    mut best_column: Int,
    mut best_row: Int,
) -> Bool:
    """Updates the rolling Z-drop ring and best stop; returns True when Z-drop terminates the search."""
    var cost = search.cost
    var reach = search.fronts.reach[search.fronts.current]
    var any_layer = front_top(search, reward, scale)
    recent[cost % ring] = any_layer[0]
    recent_diagonal[cost % ring] = any_layer[1]
    if reach > Int.min // 4:
        var found = front_best(search, reward, scale)
        if found[0] > best:
            best = found[0]
            best_cost = cost
            best_column = found[2]
            best_row = best_column - found[1]
    # How far below the best so far every alignment still growing lies.
    var top = Int.min
    var top_diagonal = 0
    for k in range(ring):
        if recent[k] > top:
            top = recent[k]
            top_diagonal = recent_diagonal[k]
    return top > Int.min and best - top > 2 * (zdrop + drop_extension * abs(top_diagonal - (best_column - best_row)))


@always_inline
def update_second_end[
    pieces: Int
](
    mut search: Wavefront[pieces],
    rows: Int,
    reward: Int,
    scale: Int,
    latest_end: Bool,
    mut best_end: Int,
    mut best_end_cost: Int,
    mut best_end_column: Int,
):
    """Updates the best alignment running through the second sequence's last row from the current front."""
    var slot = search.fronts.current
    var cost = search.cost
    var front = search.fronts.row(slot, ALIGNED)
    for diagonal in range(max(search.fronts.lows[slot], -rows), search.fronts.highs[slot] + 1):
        var column = Int(front[unsafe_offset=diagonal])
        if column < 0 or column - diagonal != rows:
            continue
        var value = reward * (2 * column - diagonal) - scale * cost
        if (
            value > best_end
            or value == best_end
            and (column > best_end_column if latest_end else column < best_end_column)
        ):
            best_end = value
            best_end_cost = cost
            best_end_column = column


def extend[
    pieces: Int
](
    first: Span[UInt8, _],
    second: Span[UInt8, _],
    penalties: Penalties,
    band: Band,
    reverse: Bool,
    known: Int = -1,
    zdrop: Int = -1,
    drop_extension: Int = 0,
    end_bonus: Int = -1,
    latest_end: Bool = True,
) -> Tuple[Int, Int, Int, Bool, Int, Int]:
    """Where the best-scoring alignment fixed at the origin ends, the end of both sequences with
    `reverse`: its cost, the letters of each sequence up to it, whether the Z-drop gave the search up,
    and with an `end_bonus` the best alignment that runs through the whole second sequence, its cost
    and the first sequence's letters it covers, -1 for none. A `known` best score, when the caller has
    one, ends the search at the first alignment earning it, the one it would keep.

    The alignment running through the second sequence is the best of the front points on its last row,
    of equally good ones the one covering the most of the first sequence, or with `latest_end` false
    the least: the end the rule for ties names for those free ends (see `scored.rewarded_alignment`).
    The search goes on while such an alignment could still both improve and come within `end_bonus` of
    the best stop, so one search serves the bonus.

    A `zdrop` of zero or more gives up as KSW2's does: once every alignment the search is still growing
    scores more than `zdrop` plus `drop_extension` a diagonal between it and the best so far below that best,
    in the costs' own units, the best so far stands. The alignments still growing are those of the last
    `window` costs, every layer's (`front_top`): one cost's front alone, as WFA2-lib gauges it, lies far below
    them inside a long gap, where the best path runs in a gap layer, and at every cost the best path jumps over
    between two edits, so it gave up where KSW2 never would (after 851 letters of an extension whose best path
    never fell more than 54).

    With the match reward folded into the costs, an alignment of `i` and `j` letters costing `s`
    scores `(reward (i + j) - scale s) / 2`, and the front of each cost holds how far along `i + j`
    every diagonal reaches, so the best end is found a cost at a time, exactly, by one search from the
    origin. It stops once no later cost can win: `i + j` is at most twice the shorter sequence plus
    `|i - j|`, which a path pays at least the cheapest extension a letter to reach, so each further
    cost lowers the best score still possible."""
    var columns = len(first)
    var rows = len(second)
    if rows == 0:
        return (0, 0, 0, False, -1, -1)
    if columns == 0:
        return extend_column_zero[pieces](rows, penalties, band, zdrop, drop_extension)
    if penalties.reward == 0 and not (end_bonus > 0 and zdrop >= 0):
        return (0, 0, 0, False, -1, -1)
    var search = Wavefront[pieces](first, second, penalties, FREE_START, False, reverse, 0, 0, band)
    var reward = penalties.reward
    var scale = penalties.scale
    var cheapest = penalties.cheapest_extension[pieces]()
    var shortest = min(columns, rows)
    var window = penalties.window[pieces]()
    # Twice the best score so far, the empty alignment's nothing to begin with.
    var best = 0
    var best_cost = 0
    var best_column = 0
    var best_row = 0
    var dropped = False
    # Twice the best score of an alignment through the whole second sequence, and where it ends.
    var tracking = end_bonus > 0
    var best_end = Int.min
    var best_end_cost = -1
    var best_end_column = -1
    # The last `window` + 1 costs' best scores over every layer, and their diagonals, for the Z-drop.
    var ring = window + 1
    var recent = List[Int](length=ring, fill=Int.min)
    var recent_diagonal = List[Int](length=ring, fill=0)
    while True:
        var cost = search.cost
        var reach = search.fronts.reach[search.fronts.current]
        if zdrop >= 0:
            if update_zdrop_best[pieces](
                search,
                reward,
                scale,
                zdrop,
                drop_extension,
                ring,
                recent,
                recent_diagonal,
                best,
                best_cost,
                best_column,
                best_row,
            ):
                dropped = True
                break
        elif reach > Int.min // 4 and reward * reach - scale * cost > best:
            var found = front_best(search, reward, scale)
            if found[0] > best:
                best = found[0]
                best_cost = cost
                best_column = found[2]
                best_row = found[2] - found[1]
        if tracking and reach >= rows and reward * reach - scale * cost >= best_end:
            update_second_end[pieces](search, rows, reward, scale, latest_end, best_end, best_end_cost, best_end_column)
        var next = cost + 1
        if (known >= 0 and best >= 2 * known) or cost - search.last_reached > window:
            break
        var through = best - 2 * end_bonus if best_end == Int.min else max(best_end - 1, best - 2 * end_bonus)
        if extend_beyond(reward, scale, columns, rows, shortest, cheapest, best, next) and (
            not tracking or extend_beyond(reward, scale, columns, rows, shortest, cheapest, through, next)
        ):
            break
        search.advance[False]()
    return (best_cost, best_column, best_row, dropped, best_end_cost, best_end_column)


def matches_along(first: ImmSpan[UInt8, _], second: ImmSpan[UInt8, _], moves: List[UInt8]) -> Int:
    """The matches among the letters an alignment pairs, its moves right to left from the end of both."""
    var matches = 0
    var column = len(first)
    var row = len(second)
    for move in moves:
        if move == UInt8(ALIGNED):
            column -= 1
            row -= 1
            if first[column] == second[row]:
                matches += 1
        elif move == UInt8(FIRST_GAP):
            column -= 1
        else:
            row -= 1
    return matches


def traced_extension[
    pieces: Int
](
    first: ImmSpan[UInt8, _],
    second: ImmSpan[UInt8, _],
    penalties: Penalties,
    eqx: Bool,
    known: Int,
    limit: Int = HISTORY_LIMIT,
) -> Optional[AffineExtension]:
    """The best extension fixed at both sequences' ends, as `extend` finds it searching back from there
    with a `known` best score, its fronts kept as it grows and traced back from where it stops, so
    no second search aligns the letters it covers. None when the kept fronts would pass half of
    `limit`, for `extension_of`'s search and split instead.

    The trace takes WFA2-lib's rule over the search's own sequences, both reversed, read backwards:
    the alignment `Ties.LEFT` names. The search stops at the first alignment earning `known`, the one
    `extend` keeps of several."""
    var a = first
    var b = second
    var columns = len(a)
    var rows = len(b)
    if columns == 0 or rows == 0 or penalties.reward == 0 or known <= 0:
        return AffineExtension(0, 0, 0, 0, String(), False)
    var search = Wavefront[pieces](a, b, penalties, FREE_START, True, True, 0, 0, Band())
    var reward = penalties.reward
    var scale = penalties.scale
    var window = penalties.window[pieces]()
    var best = 0
    var best_cost = 0
    var best_column = 0
    var best_row = 0
    while True:
        var slot = search.fronts.current
        var cost = search.cost
        var reach = search.fronts.reach[slot]
        if reach > Int.min // 4 and reward * reach - scale * cost > best:
            var found = front_best(search, reward, scale)
            if found[0] > best:
                best = found[0]
                best_cost = cost
                best_column = found[2]
                best_row = found[2] - found[1]
        if best >= 2 * known or cost - search.last_reached > window:
            break
        if search.history.kept > limit // 2:
            return None
        search.advance[True]()
    var moves = List[UInt8](capacity=best_column + best_row)
    trace(search.history, penalties, ALIGNED, best_cost, best_column - best_row, best_column, moves)
    # The search's sequences run back from the end, so the letters it covers are the last of each,
    # and its moves, right to left over those reversed, read left to right over them as they stand.
    var covered_first = reversed_list(a[columns - best_column :])
    var covered_second = reversed_list(b[rows - best_row :])
    var matches = matches_along(Span(covered_first), Span(covered_second), moves)
    var cigar = cigar_of(Span(covered_first), Span(covered_second), moves^, best_cost, penalties, eqx)
    return AffineExtension(
        penalties.score(best_cost, best_column + best_row), best_column, best_row, matches, cigar^, False
    )


def extension_of[
    pieces: Int
](
    first: ImmSpan[UInt8, _],
    second: ImmSpan[UInt8, _],
    penalties: Penalties,
    eqx: Bool,
    anchor: Anchor,
    band: Band,
    ties: Ties,
    known: Int = -1,
    limit: Int = HISTORY_LIMIT,
    zdrop: Int = -1,
    drop_extension: Int = 0,
    end_bonus: Int = -1,
) raises AlignmentError -> AffineExtension:
    """The best extension from `anchor` inside `band`, found by `extend` and aligned by `solve` over the
    letters it covers, as a global alignment of those, split past `limit` kept diagonals, so its memory
    stays bounded however long. A `known` best score ends the search once it is reached, and a `zdrop`
    of zero or more gives it up once it falls that far (see `extend`).

    With an `end_bonus`, the same search finds the best alignment running through the whole second
    sequence, the end `ties` names of equally good ones, and when it scores within the bonus of the
    best stop, and the Z-drop did not give up, the letters it covers are aligned instead (see
    `Mode.extension`)."""
    if not band.holds(0):
        raise outside(band)
    var a = first
    var b = second
    var at_end = anchor == Anchor.END
    # From the start the rule's end is the latest of equally good ones; searched from the end, the
    # earliest, which mirrored is the latest start.
    var latest_end = (ties == Ties.LEFT) != at_end
    var found = extend[pieces](a, b, penalties, band, at_end, known, zdrop, drop_extension, end_bonus, latest_end)
    var columns = found[1]
    var rows = found[2]
    if (
        end_bonus > 0
        and not found[3]
        and found[5] >= 0
        and penalties.score(found[4], found[5] + len(b)) + end_bonus > penalties.score(found[0], columns + rows)
    ):
        columns = found[5]
        rows = len(b)
    var covered_first = a[len(a) - columns :] if at_end else a[:columns]
    var covered_second = b[len(b) - rows :] if at_end else b[:rows]
    # From the end the band counts diagonals back from the corner, which the covered letters' own
    # forward diagonals mirror.
    var covered_band = band.mirrored(columns - rows) if at_end else band
    var moves = List[UInt8](capacity=columns + rows)
    var cost = solve[pieces](
        covered_first,
        covered_second,
        penalties,
        FREE_START,
        FREE_START,
        limit,
        moves,
        True,
        Int.max,
        covered_band,
        ties,
    )
    # The moves run right to left; the matches among the aligned pairs give the cost from the score.
    var matches = matches_along(Span(covered_first), Span(covered_second), moves)
    return AffineExtension(
        penalties.score(cost, columns + rows),
        columns,
        rows,
        matches,
        cigar_of(covered_first, covered_second, moves^, cost, penalties, eqx),
        found[3],
    )
