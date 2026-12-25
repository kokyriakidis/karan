"""
Core wavefront storage and stepping primitives for affine and two-piece gap alignment: ends-free
specifications (`EndsFree`), padded sequence views (`padded`, `padded_into`), compact backtrace
history (`History`), ring-buffered fronts (`Fronts`, `step`), backward reach pruning (`BackReach`),
and the `Wavefront` search state. The bidirectional and single-search alignment algorithms live in
`gap_affine` above this module.
"""

from std.sys import size_of

from .cigar import reversed_into
from .common import FIRST_SENTINEL, SECOND_SENTINEL, UNREACHED
from .errors import AlignmentError, ErrorKind
from .modes import Band, Costs, Mode, Ties
from .penalties import (
    ALIGNED,
    ENTRY_MASK,
    FIRST_GAP,
    MAX_PIECES,
    Penalties,
    SECOND_GAP,
    along_first,
    gap_layer,
    layer_bit,
    layers_of,
)
from .probes import ProbeCounts
from .slides import GATHERED_SLIDES, gathered_slides, slide

comptime Slot = MutPointer[Int32, MutUntrackedOrigin]
"""A front read or written by `step`, indexed by diagonal: a source and its destination may share a row."""


comptime PADDING = 16
"""Sentinels after each sequence's codes, so a slide reads eight letters at a time past the end."""


comptime LANES = 8
"""Diagonals a front step computes at once."""

comptime CHECK_STRIDE = 64
"""Costs between the search's checks of its projected work."""

comptime CHECK_START = 128
"""The cost from which the search judges its projection, so it has a few edits to go on."""

comptime HISTORY_LIMIT = 1 << 24
"""Diagonals the two searches' kept fronts may hold together by default, 80 MB, past which the pair is
split (see `solve`); `align`'s `max_memory` sets another."""

comptime KEPT_BYTES = 5
"""Bytes a kept diagonal takes: its alignment column and the flag of which source won it."""

comptime DEFAULT_MAX_MEMORY = HISTORY_LIMIT * KEPT_BYTES
"""The bytes of kept fronts an alignment may hold by default, about 80 MB (see `HISTORY_LIMIT`)."""

comptime HISTORY_KEPT_PER_LETTER = 8
"""Diagonals a recording search makes room for per letter of the pair before its kept fronts first grow."""

comptime CELLS_PER_STEP = 7
"""Cells of the full sweep in differences (see `differences`) that one diagonal step of the fronts costs
about as much as: the exchange rate by which the wavefront judges a sweep would finish first. Measured, not
derived, since a step's slide along the matches is as long as the pair's runs make it. On the Skylake-X,
over 1 to 10 kbp pairs 10 to 30% apart at affine costs (4, 6, 2), a step took 1.7 to 2.6 ns and a cell,
its flag, the kept diagonals and the walk included, 0.18 to 0.24 ns: 9.4 to 12 cells a step near where the
two cross, at 15 to 20% apart, on 1 to 5 kbp pairs, and 7 on 10 kbp ones. The 10 kbp rate, as 10 handed
QuickEd's 10 kbp pairs at 20% to a sweep that took a fifth longer than their wavefronts, and unrelated
pairs of 1 to 5 kbp lose 5% to it. No answer depends on it: both give the same cost and the same
alignment."""

comptime MET = 0
"""`bidirectional`'s answer when the searches proved where an optimal path splits."""
comptime OVER = 1
"""Its answer when they proved every path dearer than the ceiling."""
comptime HALTED = 2
"""Its answer when they stopped first: the kept fronts would pass the memory allowed."""
comptime SWEEP = 3
"""Its answer when a full sweep of the matrix would finish first (see `CELLS_PER_STEP`)."""
comptime SWEEP_INSTEAD = -2
"""`solve`'s answer, with `give_up`, when a full sweep of the matrix would finish first."""

comptime FREE_START = 0
"""A search's origin as a whole alignment's: any first move, each at its own cost. An origin of a gap
layer `g` instead lies inside a gap of that layer, which a first move along it continues for an
extension alone: the piece after a split inside that gap."""
comptime OPENING = 8
"""An origin of `OPENING + g` must open a gap of layer `g` with its first move: the backward search of
the piece before a split inside that gap, which must end in it."""


comptime ORDINARY_WINDOW = 64
"""The most costs a search's rings span that are never weighed against the memory allowed: every aligner's
costs span fewer, and their rings grow with the pair as every wavefront's fronts do."""


def rings_fit(penalties: Penalties, columns: Int, rows: Int, budget: Int, ends: EndsFree = EndsFree()) -> Bool:
    """Whether the two searches' rings for a `columns` by `rows` pair, `ends` its free letters, stay within
    `budget` bytes, or span an ordinary window (see `ORDINARY_WINDOW`).

    A ring holds a front for each of the last `window` costs, the dearest move's, every layer as wide as
    the diagonals a search reaches. A search climbs past the optimum by the dearest opening and the
    window, and the optimum costs no more than the letters along the diagonal and a gap for the rest; a
    front at a cost reaches no further off its diagonal than that cost pays in its cheapest extension.
    Free letters start a search on every diagonal they reach at no cost, so its fronts are that much wider
    from the first. Dear gaps took a pair of a thousand letters gigabytes of rings.

    The bound is the worst the lengths allow, not what the pair takes: a pair it refuses is searched with its
    rings capped at `budget` instead (see `WavefrontSpace.cap_rings`), so two alike sequences of 80 kbp at
    asm5's costs align in 2 GiB where the bound asks more."""
    var two = penalties.extension2 > 0 or penalties.deletion_extension2 > 0
    var window = penalties.window[2]() if two else penalties.window[1]()
    # An empty side is a gap, which no search grows.
    if window <= ORDINARY_WINDOW or columns == 0 or rows == 0:
        return True
    var layers = layers_of[2]() if two else layers_of[1]()
    var cheapest = max(penalties.cheapest_extension[2]() if two else penalties.cheapest_extension[1](), 1)
    var opening = penalties.widest_opening[2]() if two else penalties.widest_opening[1]()
    var shorter = min(columns, rows)
    var rest = max(columns, rows) - shorter
    var dearest_gap = max(penalties.extension, penalties.deletion_extension)
    var bound = shorter * penalties.mismatch + (opening + rest * dearest_gap if rest > 0 else 0)
    var climb = (bound + opening + 2 * window) // cheapest
    # The rows double as they outgrow their diagonals, so they may hold twice those they need.
    var free = (
        min(ends.first_begin, columns)
        + min(ends.second_begin, rows)
        + min(ends.first_end, columns)
        + min(ends.second_end, rows)
    )
    var width = max(4 * LANES, 2 * (min(columns, climb) + min(rows, climb) + free + 1)) + ROW_PADDING
    var per_diagonal = 2 * (window + 1) * layers * 4
    return width <= budget // per_diagonal


def rings_refused(budget: Int) -> AlignmentError:
    """The refusal of a pair whose searches' rings grew past `budget` bytes (see `WavefrontSpace.cap_rings`)."""
    return AlignmentError(
        ErrorKind.SEQUENCE_TOO_LONG,
        String("this pair's fronts grew past ", budget, " bytes; a larger max_memory allows it"),
    )


def kept_bytes(limit: Int) -> Int:
    """The bytes `limit` kept fronts' entries take, `Int.max` past what an `Int` counts."""
    return Int.max if limit >= Int.max // KEPT_BYTES else limit * KEPT_BYTES


def rings_within(
    penalties: Penalties, columns: Int, rows: Int, budget: Int, ends: EndsFree = EndsFree()
) raises AlignmentError:
    """Refuses a pair whose searches' rings could pass `budget` bytes (see `rings_fit`)."""
    if not rings_fit(penalties, columns, rows, budget, ends):
        raise AlignmentError(
            ErrorKind.SEQUENCE_TOO_LONG,
            String(
                "costs this dear may keep more than ",
                budget,
                " bytes of fronts for this pair; a larger max_memory allows it",
            ),
        )


@fieldwise_init
struct EndsFree(ImplicitlyCopyable, TrivialRegisterPassable, Writable):
    """How many letters at each end of each sequence an alignment may leave unaligned for nothing, as
    WFA2-lib's ends-free alignment counts them: all zero is a global alignment, the first sequence's
    both ends at its length a read placed anywhere inside it, and one sequence's end with the other's
    start an overlap. Letters past an allowance pay as a gap would."""

    var first_begin: Int
    var first_end: Int
    var second_begin: Int
    var second_end: Int

    def __init__(out self):
        """A global alignment: every letter aligned or paid for."""
        self.first_begin = 0
        self.first_end = 0
        self.second_begin = 0
        self.second_end = 0

    @staticmethod
    def of(mode: Mode, columns: Int, rows: Int) -> Self:
        """`mode`'s free letters for a reference of `columns` letters and a query of `rows`, none past its
        sequence's length."""
        return Self(
            min(mode.reference_start, columns),
            min(mode.reference_end, columns),
            min(mode.query_start, rows),
            min(mode.query_end, rows),
        )


def padded(codes: Span[UInt8, _], sentinel: UInt8, reverse: Bool) -> List[UInt8]:
    """The codes, back to front with `reverse`, and `PADDING` sentinels after them."""
    var out = List[UInt8]()
    padded_into(out, codes, sentinel, reverse)
    return out^


comptime LINE_GUARD = 128
"""The bytes kept clear before and after memory one worker writes as it goes, its search's copies of
the sequences and its slots' bounds (see `OwnLines`), so it shares no cache line with another worker's.
Two lines, not one: x86's L2 fetches lines in aligned pairs, so a worker writing one line of a pair
takes the other from whichever core holds it. With one line clear, ten threads on the Skylake-X still
fetched 3.4 million lines from other cores over 2 million short reads; with two, 0.3 million, and they
spent as many cycles a pair as one thread does."""


def padded_into(mut out: List[UInt8], codes: Span[UInt8, _], sentinel: UInt8, reverse: Bool, lead: Int = 0):
    """`padded` written over `out`, whose memory is kept: the next pair of a batch allocates nothing.
    The codes start `lead` bytes in, and as many follow the sentinels."""
    var count = len(codes)
    out.resize(unsafe_uninit_length=lead + count + PADDING + lead)
    var source = codes.unsafe_ptr()
    var destination = out.unsafe_ptr().unsafe_offset(lead)
    for index in range(count, count + PADDING):
        destination[unsafe_offset=index] = sentinel
    if reverse:
        reversed_into(destination, source, count)
    else:
        Span(unsafe_ptr=destination, length=count).copy_from(codes)


def opened_bit(layer: Int) -> UInt8:
    """A flag bit: gap layer `layer` came from an opening, not an extension."""
    return layer_bit(layer)


struct History(Movable):
    """What the traceback needs of every cost's fronts: the alignment front's column on each diagonal
    kept, and a flag of which source won each layer there (see `ENTRY_MASK` and `opened_bit`). Cost `s`
    holds diagonals `lows[s] ..= highs[s]`, its columns and flags from `starts[s]`; elsewhere it reads
    as unreached. The step writes both as it goes (see `begin`), so the fronts are
    never copied out of the rings, and they go into blocks that are never moved either: a list grown
    by doubling would copy everything kept so far each time, a tenth of an alignment's time.
    """

    var starts: List[Int]
    """Each cost's block, above `BLOCK_SHIFT`, and its first diagonal's place in the block below."""
    var lows: List[Int]
    var highs: List[Int]
    var columns: List[List[Int32]]
    var flags: List[List[UInt8]]
    var gaps: List[List[Int32]]
    """With `gap_layers`, each block's gap layers' columns beside its alignment ones, layer `g`'s from
    `(g - 1) * len(columns[block])`: what KSW2's walk reads (see `ksw2_trace`). A block of these takes
    `gap_layers` times its alignment block."""
    var gap_layers: Int
    """The gap layers kept a diagonal, none unless asked (see `reset`)."""
    var filled: Int
    """The blocks in use, the first of `columns`; those after are a batch's earlier pairs', kept for the next."""
    var used: Int
    """Entries taken from the last block in use."""
    var kept: Int
    """Diagonals kept in all, what `HISTORY_LIMIT` bounds."""
    var next_block: Int
    """The entries the next block holds, doubling up to `HISTORY_BLOCK`."""
    var pending_start: Int
    """Where the cost `begin` made room for starts in the last block, and the diagonal it starts at."""
    var pending_low: Int

    def __init__(out self, capacity: Int = 0):
        """Kept fronts whose first block holds `capacity` diagonals."""
        self.starts = List[Int]()
        self.lows = List[Int]()
        self.highs = List[Int]()
        self.columns = List[List[Int32]]()
        self.flags = List[List[UInt8]]()
        self.gaps = List[List[Int32]]()
        self.gap_layers = 0
        self.filled = 0
        self.used = 0
        self.kept = 0
        self.next_block = max(capacity, 1024)
        self.pending_start = 0
        self.pending_low = 0

    def reset(mut self, capacity: Int, gap_layers: Int = 0):
        """As new, its first block to hold `capacity` diagonals, the blocks it holds kept for the costs
        to come: a batch's worker then takes no memory for a pair's kept fronts once it is warm. With
        `gap_layers`, each cost's gap layers' columns are kept too (see `keep_gaps`)."""
        self.gap_layers = gap_layers
        self.starts.clear()
        self.lows.clear()
        self.highs.clear()
        self.filled = 0
        self.used = 0
        self.kept = 0
        self.next_block = max(capacity, 1024)

    def begin(mut self, low: Int, high: Int) -> Tuple[Slot, MutPointer[UInt8, MutUntrackedOrigin]]:
        """Room for the next cost's columns and flags on `low ..= high` and a lane group past, each
        indexed by diagonal, which the step fills before `finish` keeps them."""
        var needed = high - low + 1 + LANES
        if self.filled == 0 or self.used + needed > len(self.columns[self.filled - 1]):
            if self.filled == len(self.columns) or len(self.columns[self.filled]) < needed:
                # A block is only ever written, never filled first, so its pages arrive as the step reaches them.
                var size = max(self.next_block, needed)
                var block = List[Int32](capacity=size)
                block.resize(unsafe_uninit_length=size)
                var block_flags = List[UInt8](capacity=size)
                block_flags.resize(unsafe_uninit_length=size)
                if self.filled == len(self.columns):
                    self.columns.append(block^)
                    self.flags.append(block_flags^)
                    self.gaps.append(List[Int32]())
                else:
                    self.columns[self.filled] = block^
                    self.flags[self.filled] = block_flags^
            # The gap layers' room beside the block, made the first time a search keeping them reaches it.
            var gap_size = self.gap_layers * len(self.columns[self.filled])
            if len(self.gaps[self.filled]) < gap_size:
                self.gaps[self.filled].resize(unsafe_uninit_length=gap_size)
            self.filled += 1
            self.used = 0
            self.next_block = min(2 * self.next_block, HISTORY_BLOCK)
        var last = self.filled - 1
        self.pending_start = self.used
        self.pending_low = low
        return (
            self.columns[last].unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]().unsafe_offset(self.used - low),
            self.flags[last].unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]().unsafe_offset(self.used - low),
        )

    def finish(mut self, low: Int, high: Int):
        """Keeps the cost `begin` made room for on `low ..= high`, inside that room; none when `low > high`."""
        var block = (self.filled - 1) << BLOCK_SHIFT
        self.lows.append(low)
        self.highs.append(high)
        if low > high:
            self.starts.append(block)
            return
        self.starts.append(block + self.pending_start + low - self.pending_low)
        self.used = self.pending_start + high - self.pending_low + 1
        self.kept += high - low + 1

    def keep_gaps[layers: Int](mut self, mut fronts: Fronts[layers], slot: Int, low: Int, high: Int):
        """The gap layers of `slot`'s fronts on `low ..= high`, the room `begin` made, kept beside its
        alignment columns, when this history keeps them; before `finish`."""
        if self.gap_layers == 0 or low > high:
            return
        var last = self.filled - 1
        var size = len(self.columns[last])
        var room = self.gaps[last].unsafe_ptr().unsafe_offset(self.pending_start - self.pending_low)
        for layer in range(1, self.gap_layers + 1):
            Span(unsafe_ptr=room.unsafe_offset((layer - 1) * size + low), length=high - low + 1).copy_from(
                Span(unsafe_ptr=fronts.row(slot, layer).unsafe_offset(low), length=high - low + 1)
            )

    def skip(mut self):
        """The next cost reached nothing."""
        self.starts.append(0)
        self.lows.append(1)
        self.highs.append(0)

    @inline(.always)
    def column(self, cost: Int, diagonal: Int) -> Int:
        """The alignment front's furthest column on `diagonal` at `cost`, or `UNREACHED`."""
        if cost < 0 or cost >= len(self.lows) or diagonal < self.lows[cost] or diagonal > self.highs[cost]:
            return Int(UNREACHED)
        var start = self.starts[cost]
        return Int(self.columns[start >> BLOCK_SHIFT][(start & BLOCK_MASK) + diagonal - self.lows[cost]])

    @inline(.always)
    def gap_column(self, layer: Int, cost: Int, diagonal: Int) -> Int:
        """Gap layer `layer`'s furthest column on `diagonal` at `cost`, or `UNREACHED`; kept only with
        `gap_layers`."""
        if cost < 0 or cost >= len(self.lows) or diagonal < self.lows[cost] or diagonal > self.highs[cost]:
            return Int(UNREACHED)
        var start = self.starts[cost]
        var block = start >> BLOCK_SHIFT
        var size = len(self.columns[block])
        return Int(self.gaps[block][(layer - 1) * size + (start & BLOCK_MASK) + diagonal - self.lows[cost]])

    @inline(.always)
    def flag(self, cost: Int, diagonal: Int) -> UInt8:
        """The flag of `diagonal` at `cost`, which the traceback reads only where a front reached."""
        var start = self.starts[cost]
        return self.flags[start >> BLOCK_SHIFT][(start & BLOCK_MASK) + diagonal - self.lows[cost]]


comptime ROW_PADDING = 16
"""Diagonals, one cache line, between the end of one ring row and the start of the next.

The rows' widths double from a power of two, so without it every row of a wide ring started at the
same place modulo 4 KB: a step's stores and its loads from the sources a few rows away then matched
in their low twelve address bits, which x86 checks first for a store a load might depend on, and
the rows shared their L1 sets. On the Skylake-X that blocked 1.5 billion loads over ten 100 kbp
pairs, as `ld_blocks_partial.address_alias` counts them."""

comptime HISTORY_BLOCK = 1 << 22
"""The most diagonals one block of kept fronts holds, 20 MB, unless one cost needs more."""
comptime BLOCK_SHIFT = 40
"""Where a kept cost's block number starts in its `starts` entry, above its place in the block."""
comptime BLOCK_MASK = (1 << BLOCK_SHIFT) - 1


@always_inline
def unreach(cells: MutPointer[Int32, _], count: Int):
    """Marks `count` cells from `cells` unreached, a vector at a time: a pair's rings are cleared once
    a search, which on a short pair costing a few gaps was a quarter of its time one cell at a time."""
    comptime WIDTH = 16
    var index = 0
    while index + WIDTH <= count:
        cells.unsafe_offset(index).unsafe_store(SIMD[DType.int32, WIDTH](UNREACHED))
        index += WIDTH
    while index < count:
        cells[unsafe_offset=index] = UNREACHED
        index += 1


struct OwnLines(Movable):
    """`Int`s indexed as a list's, on cache lines no other allocation shares: `LINE_GUARD` bytes of
    nothing either side of them.

    `Fronts` writes its slots' bounds and reaches at every cost. As lists of their own, a few words
    each, the allocator packed them beside another thread's, and a batch's workers took the line
    from each other at every write: on the Skylake-X ten threads spent twice one thread's cycles a
    pair, 40 lines fetched from another core a pair, where ten processes ran as one does."""

    comptime GUARD = LINE_GUARD // size_of[Int]()
    var items: List[Int]

    def __init__(out self, length: Int, fill: Int):
        """`length` entries, each `fill`."""
        self.items = List[Int](length=length + 2 * Self.GUARD, fill=fill)

    @always_inline
    def __getitem__(ref self, index: Int) -> ref[self.items[0]] Int:
        """Entry `index`, unchecked past the list's own bounds."""
        return self.items.unsafe_get(index + Self.GUARD)

    def reset(mut self, length: Int, fill: Int):
        """As new with `length` entries, each `fill`, the memory kept."""
        self.items.resize(unsafe_uninit_length=length + 2 * Self.GUARD)
        for index in range(length):
            self[index] = fill


struct Fronts[layers: Int](Movable):
    """The last `slots` costs' fronts, `layers` a cost, in rings indexed by cost, each over the
    diagonals reached.

    Diagonal `k` holds the cells whose column minus row is `k`, from `-rows` to `columns`, stored
    at `k + base` of each of the `layers slots` rows of one buffer, a slot's layers side by side. The rows
    cover only the diagonals the fronts have reached, about `2 s / e` of them at cost `s`, and double
    towards whichever side they outgrow, so the memory grows with the score rather than the
    sequences. A slot holds its cost's values on `lows[slot] ..= highs[slot]` and reads as unreached
    everywhere else, so a front reads its sources' neighbours unchecked: the rows start unreached,
    and a slot reused for a later cost has the old cost's diagonals outside the new range cleared.
    """

    var slots: Int
    var current: Int
    """The slot of the last cost grown."""
    var width: Int
    var stride: Int
    """Where each row starts after the last: `width` and a cache line more (see `ROW_PADDING`)."""
    var base: Int
    var buffer: List[Int32]
    var spare: List[Int32]
    """The memory `grow` widens the rows into, the old rows' afterwards: a batch's worker keeps both, so
    its pairs allocate nothing once it is warm, where memory freed on one core and taken on another
    would have to be fetched from that core's cache."""
    var lows: OwnLines
    var highs: OwnLines
    var reach: OwnLines
    """Each slot's furthest anti-diagonal, `2 column - diagonal`, over its alignment front."""
    var dirty_lows: OwnLines
    """The diagonals each slot has held anything on since it was last cleared, `dirty_lows ..= dirty_highs`,
    a lane group and a diagonal either side: all a pair's search wrote there, so the next pair's `reset`
    clears just these and keeps the rows as wide as they grew."""
    var dirty_highs: OwnLines
    var least: Int
    """The diagonals a front may ever read: the matrix's and two either side, and a lane group past."""
    var most: Int
    var ring_bytes: Int
    """The bytes the rows may take, the spare's included, past which `grow` refuses and sets `full`: no bound
    unless a caller sets one (see `WavefrontSpace.cap_rings`), and neither is reset with a new pair."""
    var full: Bool

    def __init__(out self, slots: Int, columns: Int, rows: Int):
        """Rings of `slots` costs for a `columns` by `rows` matrix, every row unreached and narrow to start."""
        self.slots = slots
        self.current = 0
        self.least = -rows - 2
        self.most = columns + LANES + 2
        self.width = 4 * LANES
        self.stride = self.width + ROW_PADDING
        self.base = self.width // 2
        self.buffer = List[Int32](length=Self.layers * slots * self.stride, fill=UNREACHED)
        self.spare = List[Int32]()
        self.lows = OwnLines(slots, 1)
        self.highs = OwnLines(slots, 0)
        self.reach = OwnLines(slots, Int.min // 2)
        self.dirty_lows = OwnLines(slots, 1)
        self.dirty_highs = OwnLines(slots, 0)
        self.ring_bytes = Int.max
        self.full = False

    def reset(mut self, slots: Int, columns: Int, rows: Int):
        """As new for `slots` costs over a `columns` by `rows` matrix, the memory the rings held kept. With
        as many slots as before the rows keep their width, only what the last pair wrote cleared: a batch's
        pairs had each grown the rows from narrow again, every doubling copying them, an eighth of a 1 kbp
        pair's time at two-piece costs."""
        self.current = 0
        self.least = -rows - 2
        self.most = columns + LANES + 2
        if slots == self.slots and len(self.buffer) == Self.layers * slots * self.stride:
            for slot in range(slots):
                var low = max(self.dirty_lows[slot], -self.base)
                var high = min(self.dirty_highs[slot], self.width - 1 - self.base)
                if low <= high:
                    comptime for layer in range(Self.layers):
                        unreach(self.row(slot, layer).unsafe_offset(low), high - low + 1)
        else:
            self.slots = slots
            self.width = 4 * LANES
            self.stride = self.width + ROW_PADDING
            self.base = self.width // 2
            var size = Self.layers * slots * self.stride
            self.buffer.resize(unsafe_uninit_length=size)
            unreach(self.buffer.unsafe_ptr(), size)
        self.lows.reset(slots, 1)
        self.highs.reset(slots, 0)
        self.reach.reset(slots, Int.min // 2)
        self.dirty_lows.reset(slots, 1)
        self.dirty_highs.reset(slots, 0)

    @inline(.always)
    def back(self, lag: Int) -> Int:
        """The slot of the cost `lag` before the last one grown, `lag < slots`; before the first cost,
        one no cost has taken yet."""
        var slot = self.current - lag
        return slot + self.slots if slot < 0 else slot

    @inline(.always)
    def row(mut self, slot: Int, layer: Int) -> Slot:
        """A slot's front of one layer, indexed by diagonal."""
        return (
            self.buffer.unsafe_ptr()
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_offset((Self.layers * slot + layer) * self.stride + self.base)
        )

    def ready(mut self, low: Int, high: Int) -> Bool:
        """Makes every row cover `low ..= high`, within the diagonals a front may read; false, the rows as they
        were and `full` set, past `ring_bytes`."""
        if max(low, self.least) + self.base < 0 or min(high, self.most) + self.base >= self.width:
            return self.grow(max(low, self.least), min(high, self.most))
        return True

    def grow(mut self, low: Int, high: Int) -> Bool:
        """Widens every row to cover `low ..= high`, doubling towards the side outgrown, and moves
        what they hold with it; the rest reads as unreached. False, nothing moved and `full` set, once the
        rows and their spare would pass `ring_bytes`."""
        var size = self.width
        var first = -self.base
        var last = size - 1 - self.base
        var new_first = first
        var new_last = last
        if low < first:
            new_first = max(min(low, first - size), self.least)
        if high > last:
            new_last = min(max(high, last + size), self.most)
        var new_size = new_last - new_first + 1
        var shift = first - new_first
        var rows = Self.layers * self.slots
        var new_stride = new_size + ROW_PADDING
        if 2 * rows * new_stride * 4 > self.ring_bytes:
            self.full = True
            return False
        self.spare.resize(unsafe_uninit_length=rows * new_stride)
        var source = self.buffer.unsafe_ptr()
        var destination = self.spare.unsafe_ptr()
        unreach(destination, rows * new_stride)
        for row in range(rows):
            Span(unsafe_ptr=destination.unsafe_offset(row * new_stride + shift), length=size).copy_from(
                Span(unsafe_ptr=source.unsafe_offset(row * self.stride), length=size)
            )
        swap(self.buffer, self.spare)
        self.width = new_size
        self.stride = new_stride
        self.base = -new_first
        return True

    def claim(mut self, slot: Int, low: Int, high: Int):
        """Hands `slot` to a new cost over `low ..= high`, clearing what its old cost left outside."""
        var old_low = self.lows[slot]
        var old_high = self.highs[slot]
        if old_low <= old_high:
            # Only the old diagonals outside the new range: the new cost writes over the rest.
            var below_end = min(old_high, low - 1) if low <= high else old_high
            var above_start = max(old_low, high + 1) if low <= high else old_high + 1
            comptime for layer in range(Self.layers):
                var values = self.row(slot, layer)
                for diagonal in range(old_low, below_end + 1):
                    values[unsafe_offset=diagonal] = UNREACHED
                for diagonal in range(above_start, old_high + 1):
                    values[unsafe_offset=diagonal] = UNREACHED
        self.lows[slot] = low
        self.highs[slot] = high
        if low <= high:
            # What the step may write: whole lane groups from `low`, and a lane group past `high` cleared.
            var dirty_low = low - 1
            var dirty_high = high + 2 * LANES + 1
            if self.dirty_lows[slot] <= self.dirty_highs[slot]:
                dirty_low = min(dirty_low, self.dirty_lows[slot])
                dirty_high = max(dirty_high, self.dirty_highs[slot])
            self.dirty_lows[slot] = dirty_low
            self.dirty_highs[slot] = dirty_high


@fieldwise_init
struct _GapStep(ImplicitlyCopyable, TrivialRegisterPassable):
    """One gap piece's source and resulting lane vectors during a `step` lane group."""

    var first_gap: SIMD[DType.int32, LANES]
    var second_gap: SIMD[DType.int32, LANES]
    var opened_below: SIMD[DType.int32, LANES]
    var extended_below: SIMD[DType.int32, LANES]
    var opened_above: SIMD[DType.int32, LANES]
    var extended_above: SIMD[DType.int32, LANES]

    @staticmethod
    @always_inline
    def unreached() -> Self:
        var u = SIMD[DType.int32, LANES](UNREACHED)
        return Self(u, u, u, u, u, u)


@always_inline
def _step_gap_piece[
    bounded: Bool
](
    opening: ImmPointer[Int32, _],
    opening_second: ImmPointer[Int32, _],
    first_gaps: ImmPointer[Int32, _],
    second_gaps: ImmPointer[Int32, _],
    opened_first: Slot,
    opened_second: Slot,
    diagonal: Int,
    diagonals: SIMD[DType.int32, LANES],
    column_limit: SIMD[DType.int32, LANES],
    row_limit: SIMD[DType.int32, LANES],
) -> _GapStep:
    """Loads, clamps (when `bounded`), and stores one gap piece's deletion and insertion fronts."""
    var opened_below = opening.unsafe_offset(diagonal - 1).unsafe_load[width=LANES]()
    var extended_below = first_gaps.unsafe_offset(diagonal - 1).unsafe_load[width=LANES]()
    var opened_above = opening_second.unsafe_offset(diagonal + 1).unsafe_load[width=LANES]()
    var extended_above = second_gaps.unsafe_offset(diagonal + 1).unsafe_load[width=LANES]()
    var below = max(opened_below, extended_below)
    var above = max(opened_above, extended_above)
    var first_gap: SIMD[DType.int32, LANES]
    var second_gap: SIMD[DType.int32, LANES]
    comptime if bounded:
        var unreached = SIMD[DType.int32, LANES](UNREACHED)
        first_gap = below.lt(column_limit).select(below + 1, unreached)
        second_gap = (above - diagonals).le(row_limit).select(above, unreached)
    else:
        first_gap = below + 1
        second_gap = above
    opened_first.unsafe_offset(diagonal).unsafe_store(first_gap)
    opened_second.unsafe_offset(diagonal).unsafe_store(second_gap)
    return _GapStep(first_gap, second_gap, opened_below, extended_below, opened_above, extended_above)


@always_inline
def _step_flags[
    pieces: Int
](
    substituted: SIMD[DType.int32, LANES],
    gapped: SIMD[DType.int32, LANES],
    piece1: _GapStep,
    piece2: _GapStep,
) -> SIMD[
    DType.uint8, LANES
]:
    """Tie-broken backtrace flags for one lane group (see `ENTRY_MASK` and `opened_bit`).

    Ties go as WFA2-lib's backtrace breaks them: a substitution, then a letter of the first sequence
    alone before one of the second, the second gap piece before the first, and an extension before an
    opening."""
    comptime Lanes = SIMD[DType.int32, LANES]

    @always_inline
    def bit(won: SIMD[DType.bool, LANES], layer: Int) -> Lanes:
        """`opened_bit(layer)` in each lane where the opening won, zero elsewhere."""
        return won.select(Lanes(Int32(opened_bit(layer))), Lanes(0))

    var deleted = piece1.first_gap
    var inserted = piece1.second_gap
    var deletion = Lanes(Int32(FIRST_GAP))
    var insertion = Lanes(Int32(SECOND_GAP))
    var opened = bit(piece1.opened_below.gt(piece1.extended_below), FIRST_GAP) | bit(
        piece1.opened_above.gt(piece1.extended_above), SECOND_GAP
    )
    comptime if pieces == 2:
        deletion = piece2.first_gap.ge(piece1.first_gap).select(Lanes(Int32(gap_layer(1, True))), deletion)
        insertion = piece2.second_gap.ge(piece1.second_gap).select(Lanes(Int32(gap_layer(1, False))), insertion)
        deleted = max(deleted, piece2.first_gap)
        inserted = max(inserted, piece2.second_gap)
        opened |= bit(piece2.opened_below.gt(piece2.extended_below), gap_layer(1, True)) | bit(
            piece2.opened_above.gt(piece2.extended_above), gap_layer(1, False)
        )
    var entry = deleted.ge(inserted).select(deletion, insertion)
    entry = substituted.ge(gapped).select(Lanes(0), entry)
    return (entry | opened).cast[DType.uint8]()


@inline(.never)
def step[
    record: Bool, pieces: Int, bounded: Bool = True
](
    mismatched: ImmPointer[Int32, _],
    opening: ImmPointer[Int32, _],
    opening_second: ImmPointer[Int32, _],
    first_gaps: ImmPointer[Int32, _],
    second_gaps: ImmPointer[Int32, _],
    opening2: ImmPointer[Int32, _],
    opening_second2: ImmPointer[Int32, _],
    first_gaps2: ImmPointer[Int32, _],
    second_gaps2: ImmPointer[Int32, _],
    aligned: Slot,
    opened_first: Slot,
    opened_second: Slot,
    opened_first2: Slot,
    opened_second2: Slot,
    kept: Slot,
    flags: MutPointer[UInt8, MutUntrackedOrigin],
    first: ImmPointer[UInt8, _],
    second: ImmPointer[UInt8, _],
    low: Int,
    high: Int,
    columns: Int,
    rows: Int,
) -> Int:
    """One cost's fronts on diagonals `low ..= high`, every pointer indexed by diagonal, and with
    `record` each diagonal's alignment column again in `kept` and its flag (see `ENTRY_MASK`).

    `mismatched` is the alignment front a mismatch back, `opening` the one an opened gap of the first
    sequence's letters back and `opening_second` the one an opened gap of the second's back, the same
    front when both cost alike, and the gap fronts are their own layers an extension back. A letter of
    the first sequence against a gap comes from the diagonal below and moves one column; one of the
    second, from the diagonal above, stays in its column and moves one row. Each only where it stays
    inside the matrix. With two `pieces` the second piece's sources and layers, the ones ending in `2`,
    step the same way; with one they are never read.

    Each lane group's alignment front then slides over its matches straight away, the eight slides
    independent of each other, and the furthest anti-diagonal, `2 column - diagonal`, comes back.

    Without `bounded` the caller has shown no source lies on the matrix's last column or row (see
    `Wavefront.advance`), so no move is tested against them: an unreached source stays far below zero,
    which every reader takes as unreached, a few units off `UNREACHED`.
    """
    comptime Lanes = SIMD[DType.int32, LANES]
    var lane_diagonals = Lanes()
    comptime for lane in range(LANES):
        lane_diagonals[lane] = Int32(lane)
    var column_limit = Lanes(Int32(columns))
    var row_limit = Lanes(Int32(rows))
    var unreached = Lanes(UNREACHED)
    var reach = Int.min // 2
    # The gathered slides keep their furthest anti-diagonals a lane each, reduced once after the loop:
    # reducing every group put a chain of shuffles and maxima on each one's path.
    var reaches = Lanes(Int32.min // 2)
    var diagonal = low
    while diagonal <= high:
        var diagonals = lane_diagonals + Int32(diagonal)
        var same = mismatched.unsafe_offset(diagonal).unsafe_load[width=LANES]()
        var piece1 = _step_gap_piece[bounded](
            opening,
            opening_second,
            first_gaps,
            second_gaps,
            opened_first,
            opened_second,
            diagonal,
            diagonals,
            column_limit,
            row_limit,
        )
        var substituted: Lanes
        comptime if bounded:
            substituted = (same.lt(column_limit) & (same - diagonals).lt(row_limit)).select(same + 1, unreached)
        else:
            substituted = same + 1
        var gapped = max(piece1.first_gap, piece1.second_gap)
        var piece2 = _GapStep.unreached()
        comptime if pieces == 2:
            piece2 = _step_gap_piece[bounded](
                opening2,
                opening_second2,
                first_gaps2,
                second_gaps2,
                opened_first2,
                opened_second2,
                diagonal,
                diagonals,
                column_limit,
                row_limit,
            )
            gapped = max(gapped, max(piece2.first_gap, piece2.second_gap))
        var front = aligned.unsafe_offset(diagonal)
        comptime if GATHERED_SLIDES:
            var slid = gathered_slides(first, second, max(substituted, gapped), diagonals)
            front.unsafe_store(slid)
            reaches = max(reaches, slid + slid - diagonals)
        else:
            front.unsafe_store(max(substituted, gapped))
            comptime for lane in range(LANES):
                var column = Int(front[unsafe_offset=lane])
                if column >= 0:
                    column = slide(first, second, column, diagonal + lane)
                    front[unsafe_offset=lane] = Int32(column)
                    reach = max(reach, 2 * column - diagonal - lane)
        comptime if record:
            kept.unsafe_offset(diagonal).unsafe_store(front.unsafe_load[width=LANES]())
            flags.unsafe_offset(diagonal).unsafe_store(_step_flags[pieces](substituted, gapped, piece1, piece2))
        diagonal += LANES
    return max(reach, Int(reaches.reduce_max()))


comptime SEARCH_STEPS = 0
comptime SEARCH_DIAGONALS = 1
comptime SEARCH_MEETS = 2
comptime SEARCH_SPLITS = 3
comptime SEARCH_SWEPT_CELLS = 4
comptime SEARCH_SWEPT_NS = 5
"""The slots of a `Wavefront`'s probes (see `Wavefront.probe`)."""


struct BackReach(Movable):
    """A search's kept alignment fronts as the furthest column each diagonal reached at any cost up to each:
    where it reached at that cost or less, which an exact cost's front alone does not tell, a cost reaching
    no cell of a diagonal it passed through on the way."""

    var starts: List[Int]
    var lows: List[Int]
    var highs: List[Int]
    var columns: List[Int32]

    def __init__(out self):
        self.starts = List[Int]()
        self.lows = List[Int]()
        self.highs = List[Int]()
        self.columns = List[Int32]()

    def build(mut self, history: History):
        """These reaches from `history`'s kept fronts, every cost it kept."""
        self.starts.clear()
        self.lows.clear()
        self.highs.clear()
        self.columns.clear()
        var low = 1
        var high = 0
        var previous = 0
        for cost in range(len(history.lows)):
            var kept_low = history.lows[cost]
            var kept_high = history.highs[cost]
            var new_low = low
            var new_high = high
            if kept_low <= kept_high:
                new_low = kept_low if low > high else min(low, kept_low)
                new_high = kept_high if low > high else max(high, kept_high)
            var start = len(self.columns)
            self.starts.append(start)
            self.lows.append(new_low)
            self.highs.append(new_high)
            if new_low <= new_high:
                self.columns.resize(unsafe_uninit_length=start + new_high - new_low + 1)
                var base = self.columns.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
                var out = base.unsafe_offset(start - new_low)
                if low <= high:
                    # Two stretches of the same list, apart: one after the other in it; clear only new margins.
                    if new_low < low:
                        unreach(out.unsafe_offset(new_low), low - new_low)
                    Span(unsafe_ptr=out.unsafe_offset(low), length=high - low + 1).copy_from(
                        Span(unsafe_ptr=base.unsafe_offset(previous), length=high - low + 1)
                    )
                    if new_high > high:
                        unreach(out.unsafe_offset(high + 1), new_high - high)
                else:
                    unreach(out.unsafe_offset(new_low), new_high - new_low + 1)
                if kept_low <= kept_high:
                    var block_start = history.starts[cost]
                    var kept = (
                        history.columns[block_start >> BLOCK_SHIFT]
                        .unsafe_ptr()
                        .unsafe_offset((block_start & BLOCK_MASK) - kept_low)
                    )
                    comptime Lanes = SIMD[DType.int32, LANES]
                    var diagonal = kept_low
                    while diagonal + LANES <= kept_high + 1:
                        var at = out.unsafe_offset(diagonal)
                        at.unsafe_store(
                            max(at.unsafe_load[width=LANES](), kept.unsafe_offset(diagonal).unsafe_load[width=LANES]())
                        )
                        diagonal += LANES
                    while diagonal <= kept_high:
                        out[unsafe_offset=diagonal] = max(out[unsafe_offset=diagonal], kept[unsafe_offset=diagonal])
                        diagonal += 1
            low = new_low
            high = new_high
            previous = start

    @always_inline
    def costs(self) -> Int:
        """The costs these reaches cover, `0 ..< costs()`."""
        return len(self.lows)

    @always_inline
    def row(self, cost: Int) -> ImmPointer[Int32, ImmUntrackedOrigin]:
        """The reaches of `cost` indexed by diagonal, `lows[cost] ..= highs[cost]` of them."""
        return (
            self.columns.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
            .unsafe_offset(self.starts[cost] - self.lows[cost])
        )

    @always_inline
    def at(self, cost: Int, diagonal: Int) -> Int:
        """The furthest column `diagonal` reached at `cost` or less, or `UNREACHED`."""
        if diagonal < self.lows[cost] or diagonal > self.highs[cost]:
            return Int(UNREACHED)
        return Int(self.columns[self.starts[cost] + diagonal - self.lows[cost]])


struct Wavefront[pieces: Int](Movable):
    """One direction's search over two encoded sequences: the fronts of each cost in turn, from cost
    zero at the origin, and, for the costs grown recording, what the traceback needs of each (see
    `History`). A gap costs the least over its `pieces`, one or two (see `MAX_PIECES`).

    The backward search is the same search over both sequences reversed, whose origin is the corner.
    """

    var first: List[UInt8]
    var second: List[UInt8]
    var columns: Int
    var rows: Int
    var penalties: Penalties
    var fronts: Fronts[layers_of[Self.pieces]()]
    var history: History
    var cost: Int
    """The last cost whose fronts are grown."""
    var furthest: Int
    """The furthest anti-diagonal, `2 column - diagonal`, any alignment front has reached."""
    var work: Int
    """Diagonals stepped so far."""
    var origin: Int
    """What the origin allows, `FREE_START` or one of the constants after it."""
    var band_low: Int
    """The diagonals the band and the matrix allow, `band_low ..= band_high`."""
    var band_high: Int
    var last_reached: Int
    """The last cost any front reached a diagonal at: past `window` costs more, none will again."""
    var stepped: List[Int]
    """`traced_alone`'s diagonals stepped through each cost, kept from pair to pair: a list a pair had been
    one of a short read's two allocations."""
    var walked: Bool
    """Whether this pair's path was walked by KSW2's rule through these fronts (see `ksw2_trace`), which
    `start` clears."""
    var back_reach: BackReach
    """The other search's fronts as `prune_optimal` reads them, kept from pair to pair."""
    var probe: ProbeCounts
    """In a build with probes (see `probes`), over every pair since they were last read (`start` keeps them,
    unlike `work`): cost steps grown, diagonals stepped, meeting checks against the other search, splits for the
    memory limit, and the cells and nanoseconds of any sweep in differences taken instead (`SEARCH_*`)."""

    def __init__(
        out self,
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
        """The fronts of cost zero over two encoded sequences, both back to front with `reverse`: the
        matches from the origin, unless its first move must open a gap, kept with `record`, and with
        `gaps` the gap layers' columns too (see `History.gap_layers`). Both sequences must hold a letter.

        With up to `free_first` letters of the first sequence or `free_second` of the second left
        unaligned at the origin's end for nothing, cost zero holds every diagonal such a start lies
        on, each from its cell on the first row or column, as WFA2-lib's ends-free alignment starts.
        Every front stays inside `band`, in this search's own diagonals."""
        self.columns = 0
        self.rows = 0
        self.first = List[UInt8]()
        self.second = List[UInt8]()
        self.penalties = penalties
        self.origin = origin
        self.band_low = 0
        self.band_high = 0
        self.last_reached = 0
        self.stepped = List[Int]()
        self.walked = False
        self.back_reach = BackReach()
        self.fronts = Fronts[layers_of[Self.pieces]()](penalties.window[Self.pieces]() + 1, len(first), len(second))
        self.history = History(0)
        self.cost = 0
        self.work = 0
        self.furthest = Int.min // 2
        self.probe = ProbeCounts()
        self.start(first, second, penalties, origin, record, reverse, free_first, free_second, band, gaps)

    def start(
        mut self,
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
        """This search begun afresh over a new pair, as `__init__` begins one, the memory its sequences
        and rings held kept for the next pair of a batch (see `WavefrontSpace`)."""
        self.columns = len(first)
        self.rows = len(second)
        self.walked = False
        padded_into(self.first, first, FIRST_SENTINEL, reverse, LINE_GUARD)
        padded_into(self.second, second, SECOND_SENTINEL, reverse, LINE_GUARD)
        self.penalties = penalties
        self.origin = origin
        self.band_low = max(band.low, -self.rows)
        self.band_high = min(band.high, self.columns)
        self.last_reached = 0
        # Every source a cost reads lies at most this far back, and a slot is reused after as many.
        self.fronts.reset(penalties.window[Self.pieces]() + 1, self.columns, self.rows)
        # A search keeps a few diagonals a letter on close pairs, so its lists rarely grow on them.
        self.history.reset(
            min(HISTORY_KEPT_PER_LETTER * (self.columns + self.rows), HISTORY_LIMIT // 2) if record else 0,
            2 * Self.pieces if record and gaps else 0,
        )
        self.cost = 0
        self.work = 0
        self.furthest = Int.min // 2
        # Inside the narrowest rows, so never refused.
        _ = self.fronts.ready(-1 - LANES, 1 + LANES)
        if origin > OPENING:
            # Nothing at cost zero: the opening gap enters at its own cost (see `advance`). The kept
            # fronts still hold the origin at column zero, where that gap's walk back ends.
            if record:
                self.history.begin(0, 0)[0][unsafe_offset=0] = 0
                self.history.keep_gaps(self.fronts, 0, 0, 0)
                self.history.finish(0, 0)
            return
        var low = max(-min(free_second, self.rows), self.band_low)
        var high = min(min(free_first, self.columns), self.band_high)
        if low > high:
            # No start inside the band: the search reaches nothing, and soon proves it.
            if record:
                self.history.skip()
            return
        if not self.fronts.ready(low - 1 - LANES, high + 1 + LANES):
            # Free starts wider than the rings may grow: the search reaches nothing, and its caller refuses.
            if record:
                self.history.skip()
            return
        var front = self.fronts.row(0, ALIGNED)
        self.fronts.claim(0, low, high)
        # The flags of cost zero are never read: the traceback stops there.
        var kept = front
        if record:
            kept = self.history.begin(low, high)[0]
        var reach = Int.min // 2
        for diagonal in range(low, high + 1):
            var column = slide(
                self.first.unsafe_ptr().unsafe_offset(LINE_GUARD),
                self.second.unsafe_ptr().unsafe_offset(LINE_GUARD),
                max(diagonal, 0),
                diagonal,
            )
            front[unsafe_offset=diagonal] = Int32(column)
            kept[unsafe_offset=diagonal] = Int32(column)
            reach = max(reach, 2 * column - diagonal)
        # Inside a gap, its layer holds the origin too, which extends without a second opening.
        if origin != FREE_START and low <= 0 and 0 <= high:
            self.fronts.row(0, origin)[unsafe_offset=0] = 0
        self.fronts.reach[0] = reach
        self.furthest = reach
        if record:
            self.history.keep_gaps(self.fronts, 0, low, high)
            self.history.finish(low, high)

    @always_inline
    def reached_at(self, cost: Int) -> Bool:
        """Whether this search's front of `cost`, one of the last `window` it grew, reached any cell."""
        var slot = self.fronts.back(self.cost - cost)
        return self.fronts.lows[slot] <= self.fronts.highs[slot]

    @always_inline
    def _advance_bounds(
        self,
        mut opening_slots: Array[Int, layers_of[MAX_PIECES]()],
        mut extension_slots: Array[Int, layers_of[MAX_PIECES]()],
    ) -> Tuple[Int, Int, Int, Int, Int]:
        """Source ring slots and clamped diagonal range for the current cost, plus any forced opening."""
        var cost = self.cost
        var x = self.penalties.mismatch
        # A source before the first cost reads a slot no cost has taken yet, which reads as unreached.
        var mismatch_slot = self.fronts.back(x)
        var low = Int.max
        var high = Int.min
        if cost >= x and self.fronts.lows[mismatch_slot] <= self.fronts.highs[mismatch_slot]:
            low = min(low, self.fronts.lows[mismatch_slot])
            high = max(high, self.fronts.highs[mismatch_slot])
        # Each gap layer's opening and extension sources, its gaps a diagonal either side.
        comptime layers = layers_of[Self.pieces]()
        comptime for layer in range(1, layers):
            var o = self.penalties.opening_of(layer)
            var e = self.penalties.extension_of(layer)
            opening_slots[layer] = self.fronts.back(o + e)
            extension_slots[layer] = self.fronts.back(e)
            var source = opening_slots[layer]
            if cost >= o + e and self.fronts.lows[source] <= self.fronts.highs[source]:
                low = min(low, self.fronts.lows[source] - 1)
                high = max(high, self.fronts.highs[source] + 1)
            source = extension_slots[layer]
            if cost >= e and self.fronts.lows[source] <= self.fronts.highs[source]:
                low = min(low, self.fronts.lows[source] - 1)
                high = max(high, self.fronts.highs[source] + 1)
        # An origin that must open a gap reaches the gap's first letter at the opening's cost.
        var opened = 0
        var opened_layer = self.origin - OPENING
        if self.origin > OPENING:
            var diagonal = 1 if along_first(opened_layer) else -1
            var due = self.penalties.opening_of(opened_layer) + self.penalties.extension_of(opened_layer)
            if cost == due and self.band_low <= diagonal and diagonal <= self.band_high:
                opened = diagonal
                low = min(low, opened)
                high = max(high, opened)
        return (mismatch_slot, max(low, self.band_low), min(high, self.band_high), opened, opened_layer)

    @always_inline
    def _step_slot[
        record: Bool
    ](
        mut self,
        slot: Int,
        mismatch_slot: Int,
        opening_slots: Array[Int, layers_of[MAX_PIECES]()],
        extension_slots: Array[Int, layers_of[MAX_PIECES]()],
        front: Slot,
        kept: Slot,
        flags: MutPointer[UInt8, MutUntrackedOrigin],
        low: Int,
        high: Int,
    ) -> Int:
        """Dispatches `step` unbounded when all sources lie strictly inside the matrix, else bounded."""
        # With one piece the second's sources and layers stand for the first's, and the step reads none.
        comptime last = Self.pieces - 1
        comptime first_last = gap_layer(last, True)
        comptime second_last = gap_layer(last, False)
        var columns = self.columns
        var rows = self.rows
        # No source on the matrix's last column or row, and so no move to test against them: every source
        # cell lies on an anti-diagonal, `2 column - diagonal`, at most the furthest reached, and on diagonals
        # `low - 1 ..= high + 1`, which bounds its column and its row. Bidirectional searches meet in the
        # middle, so on a long pair nearly every cost steps unbounded.
        var interior = self.furthest + high + 1 < 2 * (columns - 1) and self.furthest - (low - 1) < 2 * (rows - 1)
        if interior:
            return step[record, Self.pieces, False](
                self.fronts.row(mismatch_slot, ALIGNED),
                self.fronts.row(opening_slots[FIRST_GAP], ALIGNED),
                self.fronts.row(opening_slots[SECOND_GAP], ALIGNED),
                self.fronts.row(extension_slots[FIRST_GAP], FIRST_GAP),
                self.fronts.row(extension_slots[SECOND_GAP], SECOND_GAP),
                self.fronts.row(opening_slots[first_last], ALIGNED),
                self.fronts.row(opening_slots[second_last], ALIGNED),
                self.fronts.row(extension_slots[first_last], first_last),
                self.fronts.row(extension_slots[second_last], second_last),
                front,
                self.fronts.row(slot, FIRST_GAP),
                self.fronts.row(slot, SECOND_GAP),
                self.fronts.row(slot, gap_layer(last, True)),
                self.fronts.row(slot, gap_layer(last, False)),
                kept,
                flags,
                self.first.unsafe_ptr().unsafe_offset(LINE_GUARD),
                self.second.unsafe_ptr().unsafe_offset(LINE_GUARD),
                low,
                high,
                columns,
                rows,
            )
        return step[record, Self.pieces, True](
            self.fronts.row(mismatch_slot, ALIGNED),
            self.fronts.row(opening_slots[FIRST_GAP], ALIGNED),
            self.fronts.row(opening_slots[SECOND_GAP], ALIGNED),
            self.fronts.row(extension_slots[FIRST_GAP], FIRST_GAP),
            self.fronts.row(extension_slots[SECOND_GAP], SECOND_GAP),
            self.fronts.row(opening_slots[first_last], ALIGNED),
            self.fronts.row(opening_slots[second_last], ALIGNED),
            self.fronts.row(extension_slots[first_last], first_last),
            self.fronts.row(extension_slots[second_last], second_last),
            front,
            self.fronts.row(slot, FIRST_GAP),
            self.fronts.row(slot, SECOND_GAP),
            self.fronts.row(slot, gap_layer(last, True)),
            self.fronts.row(slot, gap_layer(last, False)),
            kept,
            flags,
            self.first.unsafe_ptr().unsafe_offset(LINE_GUARD),
            self.second.unsafe_ptr().unsafe_offset(LINE_GUARD),
            low,
            high,
            columns,
            rows,
        )

    @always_inline
    def _apply_opened_origin[
        record: Bool
    ](
        mut self,
        slot: Int,
        front: Slot,
        kept: Slot,
        flags: MutPointer[UInt8, MutUntrackedOrigin],
        opened: Int,
        opened_layer: Int,
        reach: Int,
    ) -> Int:
        """Enters and slides a gap that a split-interior origin must open at this cost."""
        var column = 1 if opened == 1 else 0
        self.fronts.row(slot, opened_layer)[unsafe_offset=opened] = Int32(column)
        comptime if record:
            flags[unsafe_offset=opened] = UInt8(opened_layer) | opened_bit(opened_layer)
        if Int(front[unsafe_offset=opened]) < column:
            column = slide(
                self.first.unsafe_ptr().unsafe_offset(LINE_GUARD),
                self.second.unsafe_ptr().unsafe_offset(LINE_GUARD),
                column,
                opened,
            )
            front[unsafe_offset=opened] = Int32(column)
            comptime if record:
                kept[unsafe_offset=opened] = Int32(column)
            return max(reach, 2 * column - opened)
        return reach

    @always_inline
    def _trim_front[record: Bool](mut self, slot: Int, low: Int, high: Int):
        """Drops diagonals no layer reached at either end, and records the kept range."""
        var base = self.fronts.row(slot, ALIGNED)
        var stride = self.fronts.stride

        @inline(.always)
        def dead(diagonal: Int) {imm base, imm stride} -> Bool:
            """Whether no layer of this cost's fronts reached `diagonal`."""
            var reached = base[unsafe_offset=diagonal]
            comptime for layer in range(1, layers_of[Self.pieces]()):
                reached = max(reached, base[unsafe_offset=layer * stride + diagonal])
            return reached < 0

        var kept_low = low
        var kept_high = high
        while kept_low <= kept_high and dead(kept_low):
            kept_low += 1
        while kept_high >= kept_low and dead(kept_high):
            kept_high -= 1
        if kept_low > kept_high:
            self.fronts.claim(slot, 1, 0)
            self.fronts.reach[slot] = Int.min // 2
            comptime if record:
                self.history.finish(1, 0)
            return
        self.fronts.lows[slot] = kept_low
        self.fronts.highs[slot] = kept_high
        self.last_reached = self.cost
        comptime if record:
            self.history.finish(kept_low, kept_high)

    def advance[record: Bool](mut self):
        """Grows the next cost's fronts from the ring, and with `record` keeps what the traceback needs
        of them."""
        self.cost += 1
        self.fronts.current = self.fronts.back(self.fronts.slots - 1)
        var slot = self.fronts.current
        var opening_slots = Array[Int, layers_of[MAX_PIECES]()](fill=0)
        var extension_slots = Array[Int, layers_of[MAX_PIECES]()](fill=0)
        var bounds = self._advance_bounds(opening_slots, extension_slots)
        var mismatch_slot = bounds[0]
        var low = bounds[1]
        var high = bounds[2]
        var opened = bounds[3]
        var opened_layer = bounds[4]
        if low > high:
            self.empty[record](slot)
            return
        # The step reads a lane group past `high` and a diagonal either side of the range.
        if not self.fronts.ready(low - 1, high + LANES + 1):
            # Past the rings' cap: nothing more is grown, and the search's caller refuses the pair.
            self.empty[record](slot)
            return
        self.fronts.claim(slot, low, high)
        var front = self.fronts.row(slot, ALIGNED)
        # Without `record` the step writes neither, and these stand for nothing.
        var kept = front
        var flags = front.unsafe_bitcast[UInt8]()
        comptime if record:
            var room = self.history.begin(low, high)
            kept = room[0]
            flags = room[1]
        var reach = self._step_slot[record](
            slot, mismatch_slot, opening_slots, extension_slots, front, kept, flags, low, high
        )
        # The step wrote whole lane groups; past `high` the slot must read unreached again, a lane group
        # a layer, within the room `ready` made.
        comptime for layer in range(layers_of[Self.pieces]()):
            self.fronts.row(slot, layer).unsafe_offset(high + 1).unsafe_store(SIMD[DType.int32, LANES](UNREACHED))
        # The gap an origin must open enters past the step, and slides as the step's columns did.
        if opened != 0:
            reach = self._apply_opened_origin[record](slot, front, kept, flags, opened, opened_layer, reach)
        comptime if record:
            if self.history.gap_layers > 0:
                self.history.keep_gaps(self.fronts, slot, low, high)
        self.fronts.reach[slot] = reach
        self.furthest = max(self.furthest, reach)
        self.work += high - low + 1
        self.probe.add(SEARCH_STEPS, 1)
        self.probe.add(SEARCH_DIAGONALS, high - low + 1)
        # Diagonals no layer reached at either end are dropped, as WFA trims them, so the range
        # tracks the paths alive rather than every diagonal the gap costs allow.
        self._trim_front[record](slot, low, high)

    def prune(mut self, slot: Int, cost: Int, guide: History, total: Int):
        """Unreaches every diagonal of the fronts of `cost`, in `slot`, that no path costing `total`
        passes, as the other side's kept fronts tell: one passes the front on diagonal `k` only where
        the other side comes back as far at the rest of `total`, or that and a gap layer's opening, for
        a gap both halves opened.

        What is left still holds every front a backtrace by `Ties` reaches on any optimal path, at its
        own value: each step of it follows the source that reached furthest, which lies on an optimal
        path too, so a front grown from what is left reaches as far as before. The kept fronts keep
        what was pruned, which such a backtrace never reads, and which reaches no end."""
        var low = self.fronts.lows[slot]
        var high = self.fronts.highs[slot]
        var rest = total - cost
        var last = len(guide.lows) - 1
        if low > high or rest < 0 or rest > last:
            return
        # The other side's kept fronts that could meet these, each as a row indexed by its diagonal.
        var front = self.fronts.row(slot, ALIGNED)
        comptime layers = layers_of[Self.pieces]()
        var row_lows = Array[Int, layers_of[MAX_PIECES]()](fill=1)
        var row_highs = Array[Int, layers_of[MAX_PIECES]()](fill=0)
        var row_columns = Array[Slot, layers_of[MAX_PIECES]()](fill=front)
        var row_costs = Array[Int, layers_of[MAX_PIECES]()](fill=-1)
        var count = 0
        comptime for layer in range(layers):
            var back = rest if layer == ALIGNED else rest + self.penalties.opening_of(layer)
            # Each cost once: gap layers that open alike meet the same front.
            var seen = False
            for index in range(count):
                seen = seen or row_costs[index] == back
            if not seen and back <= last and guide.lows[back] <= guide.highs[back]:
                row_costs[count] = back
                var start = guide.starts[back]
                row_lows[count] = guide.lows[back]
                row_highs[count] = guide.highs[back]
                row_columns[count] = (
                    guide.columns[start >> BLOCK_SHIFT]
                    .unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                    .unsafe_offset((start & BLOCK_MASK) - guide.lows[back])
                )
                count += 1
        comptime Lanes = SIMD[DType.int32, LANES]
        var lanes = Lanes()
        comptime for lane in range(LANES):
            lanes[lane] = Int32(lane)
        var target = self.columns - self.rows
        var needed = Lanes(Int32(self.columns))
        var kept_low = Int.max
        var kept_high = Int.min
        # A lane group at a time; the slot has room for one past `high`, which reads unreached.
        var diagonal = low
        while diagonal <= high:
            var columns = front.unsafe_offset(diagonal).unsafe_load[width=LANES]()
            var live = SIMD[DType.bool, LANES](fill=False)
            # Lane `i` meets the other side's diagonal `target - diagonal - i`, a reversed run of its row.
            var first = target - diagonal - (LANES - 1)
            var final = target - diagonal
            for index in range(count):
                var back: Lanes
                if row_lows[index] <= first and final <= row_highs[index]:
                    back = row_columns[index].unsafe_offset(first).unsafe_load[width=LANES]().reversed()
                else:
                    back = Lanes(UNREACHED)
                    comptime for lane in range(LANES):
                        var mirrored = final - lane
                        if row_lows[index] <= mirrored and mirrored <= row_highs[index]:
                            back[lane] = row_columns[index][unsafe_offset=mirrored]
                live |= (columns + back).ge(needed)
            live &= columns.ge(Lanes(0)) & (lanes + Int32(diagonal)).le(Lanes(Int32(high)))
            if live.reduce_or():
                kept_low = min(kept_low, diagonal + Int(live.select(lanes, Lanes(LANES)).reduce_min()))
                kept_high = diagonal + Int(live.select(lanes, Lanes(-1)).reduce_max())
            if not live.reduce_and():
                comptime for layer in range(layers_of[Self.pieces]()):
                    var values = self.fronts.row(slot, layer).unsafe_offset(diagonal)
                    values.unsafe_store(live.select(values.unsafe_load[width=LANES](), Lanes(UNREACHED)))
            diagonal += LANES
        if kept_low > kept_high:
            self.fronts.lows[slot] = 1
            self.fronts.highs[slot] = 0
            return
        self.fronts.lows[slot] = kept_low
        self.fronts.highs[slot] = kept_high

    def prune_optimal(mut self, slot: Int, cost: Int, reach: BackReach, total: Int):
        """Unreaches, layer by layer, every front of `cost`, in `slot`, that no path costing `total` can
        pass, as `reach` tells of the other side: a front's furthest cell is the cheapest to finish from on
        its diagonal, costs never rising toward the corner, so a path passes the front only if the other
        side reaches that cell at the rest of `total`, or that and the layer's opening for a gap it goes
        on with. Every front any optimal path passes is left, at its own value, which KSW2's walk needs
        (see `ksw2_trace`) where `prune` keeps only those WFA2-lib's backtrace passes; a cost the other
        side never grew to prunes nothing."""
        var low = self.fronts.lows[slot]
        var high = self.fronts.highs[slot]
        var rest = total - cost
        if low > high or rest < 0:
            return
        var target = self.columns - self.rows
        var kept_low = Int.max
        var kept_high = Int.min
        comptime layers = layers_of[Self.pieces]()
        comptime Lanes = SIMD[DType.int32, LANES]
        var lanes = Lanes()
        comptime for lane in range(LANES):
            lanes[lane] = Int32(lane)
        var needed = Lanes(Int32(self.columns))
        var unreached = Lanes(UNREACHED)
        # Each layer's cost back on the other side, and its reaches as a row by diagonal, or none past them.
        var backs = Array[Int, layers_of[MAX_PIECES]()](fill=-1)
        comptime for layer in range(layers):
            var back = rest if layer == ALIGNED else rest + self.penalties.opening_of(layer)
            backs[layer] = back if back < reach.costs() else -1
        # A lane group at a time; the slot has room for one past `high`, which reads unreached.
        var diagonal = low
        while diagonal <= high:
            var inside = (lanes + Int32(diagonal)).le(Lanes(Int32(high)))
            var live_any = SIMD[DType.bool, LANES](fill=False)
            # Lane `i` meets the other side's diagonal `target - diagonal - i`, a reversed run of its row.
            var first = target - diagonal - (LANES - 1)
            var final = target - diagonal
            comptime for layer in range(layers):
                var row = self.fronts.row(slot, layer).unsafe_offset(diagonal)
                var columns = row.unsafe_load[width=LANES]()
                var live = columns.ge(Lanes(0)) & inside
                var back_cost = backs[layer]
                if back_cost >= 0:
                    var back: Lanes
                    if reach.lows[back_cost] <= first and final <= reach.highs[back_cost]:
                        back = reach.row(back_cost).unsafe_offset(first).unsafe_load[width=LANES]().reversed()
                    else:
                        back = unreached
                        comptime for lane in range(LANES):
                            back[lane] = Int32(reach.at(back_cost, final - lane))
                    live &= (columns + back).ge(needed)
                if not live.reduce_and():
                    row.unsafe_store(live.select(columns, unreached))
                live_any |= live
            if live_any.reduce_or():
                kept_low = min(kept_low, diagonal + Int(live_any.select(lanes, Lanes(LANES)).reduce_min()))
                kept_high = diagonal + Int(live_any.select(lanes, Lanes(-1)).reduce_max())
            diagonal += LANES
        if kept_low > kept_high:
            self.fronts.lows[slot] = 1
            self.fronts.highs[slot] = 0
            return
        self.fronts.lows[slot] = kept_low
        self.fronts.highs[slot] = kept_high

    def empty[record: Bool](mut self, slot: Int):
        """Leaves the cost just begun with no diagonal reached."""
        self.fronts.claim(slot, 1, 0)
        self.fronts.reach[slot] = Int.min // 2
        comptime if record:
            self.history.skip()
