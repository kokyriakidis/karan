"""
A batch of global distances many pairs at once, a pair a lane of one SIMD register, each over a band
of diagonals its own cost proves wide enough: the inter-sequence vectorization SeqAn's and parasail's
batch modes sweep whole matrices with, here over the band alone.

The pairs of a group share a register, one lane each, the group's references down the rows and its
queries across, their letters laid side by side, position by position, so one load holds a position of
every pair. Gotoh's recurrence then runs a row at a time over the band of diagonals, column minus row,
from `low` to `high`, every lane at once; a lane's cost is its own corner, read on its own last row.
Cells past a lane's sequences hold whatever the padding gives them, and no cell past a pair's sequences
feeds its corner. The pairs are dealt by their end diagonal, columns less rows, so a group's lanes share
a band.

A band is proven by the cost found in it. A path that visits diagonal `k` past the end diagonal and the
main one must run a gap out to `k` and another back, each at least an opening and its letters'
extensions: whatever else it does, it costs at least that (`off_band`). So a cost no dearer than any
path through the diagonals just outside the band is the least; a pair whose cost passes the cap, with
every path off the band past it too, is past it. A pair the first band does not prove is scored again
over every diagonal a cheaper path could visit, which proves itself, its cost the less of the two.

The lanes come in two sizes, as SSW's and parasail's do. First every pair goes into a byte, 64 to an
AVX-512 register, whose additions saturate: a cost under 255 is exact, 255 is 255 or more, and stands
for a cell no path inside the band reaches, so a pair whose cost passes it is left. Then every pair left
goes into 16 bits, whose dearest path must stay under what they hold (see `fits`); the rest are left to
the caller.

Free ends take the lanes too, for a distance (see `LaneEnds`): each lane's first row and column cost
nothing over its free letters and a gap past them, and its cost is the least over every cell it may
end on, its last column on the rows its free reference letters reach and its last row over its free
query letters. A path off the band then runs out from the nearest start's diagonal and back to the
nearest end's. A read placed in a window may start and end on any row, and its band is the whole
matrix, swept 64 pairs at a time.

A local score takes the lanes in 16 bits, the whole matrix swept (see `lane_local_scores`): each lane
padded past its letters with bytes that match nothing, so no cell there beats its best. A table of more
than one mismatch score that fits a register, DNA's, is read by byte shuffle over the alphabet's codes
(see `CodeTexts`), each lane's pair at once.

An alignment takes the bytes alone (see `lane_alignments`). Its band must hold every optimal path, so a
path off it must cost more, not merely as much; each cell then keeps a flag naming the source the
wavefront's backtrace would take there, and a lane's path is traced from its corner through them, the
CIGAR `Ties` picks. The flags of a group's whole band would pass the caches on long pairs and fault in
fresh pages for every group, so the band's sweep keeps a row of every layer every few rows, and the
traceback sweeps each stretch between two again, from the last, keeping its flags alone.
"""

from std.bit import count_leading_zeros
from std.math import ceildiv, gcd
from std.memory import bitcast
from std.sys import llvm_intrinsic, simd_width_of, size_of
from std.atomic import Atomic

from .ablation import ABLATE_CERTIFIED
from .cigar import ordered_moves_into_buf, reverse_bytes, reversed_into
from .substitutions import SHUFFLED_ENTRIES, looked_up
from .common import FIRST_SENTINEL, short_workers, spread
from .wavefront import EndsFree
from .penalties import ALIGNED, ENTRY_MASK, Penalties, FIRST_GAP, SECOND_GAP, gap_layer, layer_bit
from .modes import Alignment, Band, Costs, Mode


trait Texts(ImplicitlyCopyable, TrivialRegisterPassable):
    """A batch's sequences, each its bytes and their count: `List[String]`'s, one span's, or a C caller's."""

    def length(self, index: Int) -> Int:
        """Sequence `index`'s bytes."""
        ...

    def letters(self, index: Int) -> ImmPointer[UInt8, ImmUntrackedOrigin]:
        """Sequence `index`'s first byte."""
        ...

    @always_inline
    @staticmethod
    def is_broadcast() -> Bool:
        """Whether every index refers to the same byte sequence (`SpanTexts`)."""
        return False


@fieldwise_init
struct StringTexts(Texts, TrivialRegisterPassable):
    """A `List[String]`'s sequences, through its storage."""

    var items: ImmPointer[String, ImmUntrackedOrigin]

    @staticmethod
    def of(items: List[String]) -> Self:
        """`items`' sequences, which must outlive the texts: a list read only through them is destroyed
        after its last use by name, so its owner keeps it to the end of the texts' use (`_ = items^`)."""
        return Self(items.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]())

    @always_inline
    def length(self, index: Int) -> Int:
        return self.items[unsafe_offset=index].byte_length()

    @always_inline
    def letters(self, index: Int) -> ImmPointer[UInt8, ImmUntrackedOrigin]:
        return self.items[unsafe_offset=index].unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()


@fieldwise_init
struct SpanTexts(Texts, TrivialRegisterPassable):
    """One sequence's bytes as a batch of it alone, a single pair the lanes take (see `api.distance_in_lanes`),
    read where they lie rather than copied into a `List[String]`."""

    var bytes: ImmPointer[UInt8, ImmUntrackedOrigin]
    var count: Int

    @staticmethod
    def of(bytes: ImmSpan[UInt8, _]) -> Self:
        """`bytes`, which must outlive the texts."""
        return Self(bytes.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin](), len(bytes))

    @always_inline
    def length(self, index: Int) -> Int:
        return self.count

    @always_inline
    def letters(self, index: Int) -> ImmPointer[UInt8, ImmUntrackedOrigin]:
        return self.bytes

    @always_inline
    @staticmethod
    def is_broadcast() -> Bool:
        return True


@fieldwise_init
struct IndexedTexts[T: Texts](Texts, TrivialRegisterPassable):
    """Zero-copy indexed view over another `Texts`: item `index` reads `base[indices[index]]`."""

    var base: Self.T
    var indices: ImmPointer[Int, ImmUntrackedOrigin]

    @always_inline
    def length(self, index: Int) -> Int:
        return self.base.length(self.indices[unsafe_offset=index])

    @always_inline
    def letters(self, index: Int) -> ImmPointer[UInt8, ImmUntrackedOrigin]:
        return self.base.letters(self.indices[unsafe_offset=index])


@fieldwise_init
struct SlicedTexts[T: Texts](Texts, TrivialRegisterPassable):
    """Zero-copy sub-spans of another `Texts`, each pair `index` sliced to `[spans[4*index+field] :
    spans[4*index+field+1]]`. Safe for arbitrary non-UTF-8 bytes."""

    var base: Self.T
    var spans: ImmPointer[Int, ImmUntrackedOrigin]
    var field: Int

    @always_inline
    def length(self, index: Int) -> Int:
        var start = self.spans[unsafe_offset=4 * index + self.field]
        var end = self.spans[unsafe_offset=4 * index + self.field + 1]
        return end - start

    @always_inline
    def letters(self, index: Int) -> ImmPointer[UInt8, ImmUntrackedOrigin]:
        var start = self.spans[unsafe_offset=4 * index + self.field]
        return self.base.letters(index).unsafe_offset(start)


@always_inline
def lanes_of[value: DType]() -> Int:
    """Pairs a group: 64 bytes' worth of `value`s, one native register under AVX-512 and several where the
    CPU's are narrower, each step four registers' work with none waiting on another (see `local_width`): on
    the M2's 128 bits, 1 kbp pairs at 10% took 73 us a pair under affine costs where one register's 16 took
    132, and 32 at unit costs where they took 60."""
    return max(simd_width_of[value](), 64 // size_of[value]())


@always_inline
def far_of[value: DType]() -> Int:
    """A cell no path inside the band reaches: a byte's 255, which its additions saturate at; 16 bits'
    16384, which any cost a lane may hold stays under (see `fits`)."""
    return 255 if value == DType.uint8 else 16384


@always_inline
def added[value: DType, width: Int](left: SIMD[value, width], right: SIMD[value, width]) -> SIMD[value, width]:
    """A sum of costs: a byte's saturating at 255, 16 bits' plain."""
    comptime if value == DType.uint8:
        return llvm_intrinsic["llvm.uadd.sat", SIMD[value, width]](left, right)
    else:
        return left + right


comptime HELD = 16000
"""The dearest path a pair may have for a lane: FAR plus the most any chain of the recurrence adds to
it stays inside 16 bits."""

comptime UNHELD_END = Int.max
"""Sentinel diagonal in `dealt` for a pair the lanes do not take; cannot collide with any valid diagonal."""

comptime MAX_DISTANCE_LANE_LENGTH = 1536
"""Longest sequence a lane distance sweep takes: past this length, sparse wavefronts beat row-by-row SIMD DP
across typical error rates while avoiding wasted saturated byte sweeps on long reads."""

comptime MAX_ALIGNMENT_LANE_LENGTH = 768
"""Longest sequence a lane alignment sweep takes: byte-only lane tracebacks lose to wavefronts at every error
rate at 1 kbp and above."""

comptime MAX_UNIT_LANE_LENGTH = 384
"""Longest sequence a unit-cost lane distance sweep takes when bit-parallel edit distance applies: past this
length Myers/Hyyro bit-parallel beats 64-lane byte DP at every divergence."""


comptime TABLE_ENTRIES = SHUFFLED_ENTRIES
"""Entries a table holds at most for the lanes: one 16-byte register a byte shuffle reads, a four-letter
alphabet's, DNA's."""


@fieldwise_init
struct CodeTexts(Texts, TrivialRegisterPassable):
    """Sequences as an alphabet's codes, one after another in one buffer, sequence `i` from `starts[i]` to
    `starts[i + 1]`."""

    var codes: ImmPointer[UInt8, ImmUntrackedOrigin]
    var starts: ImmPointer[Int, ImmUntrackedOrigin]

    @always_inline
    def length(self, index: Int) -> Int:
        return self.starts[unsafe_offset=index + 1] - self.starts[unsafe_offset=index]

    @always_inline
    def letters(self, index: Int) -> ImmPointer[UInt8, ImmUntrackedOrigin]:
        return self.codes.unsafe_offset(self.starts[unsafe_offset=index])


@fieldwise_init
struct ByteTexts(Texts, TrivialRegisterPassable):
    """Raw sequence bytes packed end-to-end in one flat buffer, sequence `i` from `starts[i]` to
    `starts[i + 1]`."""

    var bytes: ImmPointer[UInt8, ImmUntrackedOrigin]
    var starts: ImmPointer[Int, ImmUntrackedOrigin]

    @always_inline
    def length(self, index: Int) -> Int:
        return self.starts[unsafe_offset=index + 1] - self.starts[unsafe_offset=index]

    @always_inline
    def letters(self, index: Int) -> ImmPointer[UInt8, ImmUntrackedOrigin]:
        return self.bytes.unsafe_offset(self.starts[unsafe_offset=index])


struct PackedTexts(Movable):
    """Flat packed storage for batch-derived sequences: one byte buffer and one prefix-summed `starts`
    array instead of one heap `String` per sequence."""

    var bytes: List[UInt8]
    var starts: List[Int]

    def __init__(out self, var bytes: List[UInt8], var starts: List[Int]):
        self.bytes = bytes^
        self.starts = starts^

    @always_inline
    def texts(self) -> ByteTexts:
        """Read-only view over this buffer; `self` must outlive every use of the returned view."""
        return ByteTexts(
            self.bytes.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin](),
            self.starts.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin](),
        )


@fieldwise_init
struct _PackedPair(Movable):
    """Matched reference and query `PackedTexts` reversed in a single parallel pass."""

    var firsts: PackedTexts
    var seconds: PackedTexts


def _pack_reversed_pair[
    T: Texts
](
    pairs: Int,
    firsts: T,
    seconds: T,
    var first_starts: List[Int],
    var second_starts: List[Int],
    workers: Int,
) -> _PackedPair:
    """Reverses each pair's slices (`first_starts[i + 1] - first_starts[i]` and similarly for `seconds`)
    into two flat packed buffers using 16-byte SIMD `.reversed()`, in a single parallel barrier."""
    var total_first = first_starts[pairs]
    var total_second = second_starts[pairs]
    var first_bytes = List[UInt8](capacity=max(total_first, 1))
    first_bytes.resize(unsafe_uninit_length=total_first)
    var second_bytes = List[UInt8](capacity=max(total_second, 1))
    second_bytes.resize(unsafe_uninit_length=total_second)
    if total_first > 0 or total_second > 0:
        var first_starts_ptr = first_starts.unsafe_ptr().as_imm()
        var second_starts_ptr = second_starts.unsafe_ptr().as_imm()
        var first_bytes_ptr = first_bytes.unsafe_ptr()
        var second_bytes_ptr = second_bytes.unsafe_ptr()
        var rev_workers = max(min(short_workers(workers), pairs // REVERSAL_PAIRS_PER_WORKER), 1)

        def fill(
            stretch: Int,
        ) {
            imm pairs,
            imm rev_workers,
            imm firsts,
            imm seconds,
            imm first_starts_ptr,
            imm second_starts_ptr,
            imm first_bytes_ptr,
            imm second_bytes_ptr,
        }:
            """Reverses stretch `stretch`'s sequences directly into disjoint slices."""
            for index in range(pairs * stretch // rev_workers, pairs * (stretch + 1) // rev_workers):
                var first_at = first_starts_ptr[unsafe_offset=index]
                var first_len = first_starts_ptr[unsafe_offset=index + 1] - first_at
                if first_len > 0:
                    reversed_into(first_bytes_ptr.unsafe_offset(first_at), firsts.letters(index), first_len)
                var second_at = second_starts_ptr[unsafe_offset=index]
                var second_len = second_starts_ptr[unsafe_offset=index + 1] - second_at
                if second_len > 0:
                    reversed_into(second_bytes_ptr.unsafe_offset(second_at), seconds.letters(index), second_len)

        if rev_workers == 1:
            fill(0)
        else:
            spread(fill, rev_workers, rev_workers)
    return _PackedPair(PackedTexts(first_bytes^, first_starts^), PackedTexts(second_bytes^, second_starts^))


@fieldwise_init
struct LaneEnds(ImplicitlyCopyable, TrivialRegisterPassable):
    """A pair's letters an alignment may leave unaligned for nothing, in the lanes' terms: reference
    rows and query columns at the start and at the end. All none is a global alignment."""

    var start_rows: Int
    var end_rows: Int
    var start_columns: Int
    var end_columns: Int

    @staticmethod
    def of(mode: Mode, rows: Int, columns: Int) -> Self:
        """`mode`'s free letters for a pair of `rows` reference letters and `columns` query letters (see
        `EndsFree.of`)."""
        var ends = EndsFree.of(mode, rows, columns)
        return Self(ends.first_begin, ends.first_end, ends.second_begin, ends.second_end)

    @always_inline
    def start_low(self) -> Int:
        """The lowest diagonal a path may start on: past the free reference letters, down the first column."""
        return -self.start_rows

    @always_inline
    def start_high(self) -> Int:
        """The highest: past the free query letters, along the first row."""
        return self.start_columns

    @always_inline
    def end_low(self, end: Int) -> Int:
        """The lowest diagonal a path may end on, the corner on diagonal `end`: short of the free query letters."""
        return end - self.end_columns

    @always_inline
    def end_high(self, end: Int) -> Int:
        """The highest: short of the free reference letters."""
        return end + self.end_rows


@fieldwise_init
struct LaneCosts(ImplicitlyCopyable, TrivialRegisterPassable):
    """One or two gap pieces' costs either way, and a mismatch's: a deletion is a run of reference letters
    alone, down the rows; an insertion a run of query letters alone, across. A gap costs the cheaper of
    its direction's pieces; with one piece the second's fields are unused."""

    var mismatch: Int
    var deletion_opening: Int
    var deletion_extension: Int
    var insertion_opening: Int
    var insertion_extension: Int
    var pieces: Int
    var deletion_opening2: Int
    var deletion_extension2: Int
    var insertion_opening2: Int
    var insertion_extension2: Int
    var letters: Int
    """With a table, the alphabet's size, the sequences then its codes; zero to compare letters, a match
    free and a mismatch `mismatch`."""
    var table: SIMD[DType.uint8, TABLE_ENTRIES]
    """Pair `(a, b)`'s cost at `a letters + b`, `mismatch` the dearest."""

    @staticmethod
    def one_piece(
        mismatch: Int, deletion_opening: Int, deletion_extension: Int, insertion_opening: Int, insertion_extension: Int
    ) -> Self:
        """Costs of one gap piece."""
        return Self(
            mismatch,
            deletion_opening,
            deletion_extension,
            insertion_opening,
            insertion_extension,
            1,
            0,
            0,
            0,
            0,
            0,
            SIMD[DType.uint8, TABLE_ENTRIES](0),
        )

    def tabled(self, letters: Int, table: SIMD[DType.uint8, TABLE_ENTRIES]) -> Self:
        """These gap costs with each pair's cost read from `table`, over an alphabet of `letters` codes."""
        var dearest = 0
        for cell in range(letters * letters):
            dearest = max(dearest, Int(table[cell]))
        var costs = self
        costs.mismatch = dearest
        costs.letters = letters
        costs.table = table
        return costs

    @staticmethod
    def of(costs: Costs, mode: Mode, free_ends: Bool = False) -> Optional[Self]:
        """The lanes' costs for `costs`, or None where they do not serve: a match's reward, or free ends
        unless `free_ends`."""
        if mode.is_scored() or (not free_ends and not mode.is_global()):
            return None
        return Self(
            costs.mismatch,
            costs.deletion_opening,
            costs.deletion_extension,
            costs.opening,
            costs.extension,
            costs.pieces(),
            costs.deletion_opening2,
            costs.deletion_extension2,
            costs.opening2,
            costs.extension2,
            0,
            SIMD[DType.uint8, TABLE_ENTRIES](0),
        )

    @staticmethod
    def of_penalties(penalties: Penalties) -> Self:
        """The lanes' costs for a wavefront's one-piece costs, in its units."""
        return Self.one_piece(
            penalties.mismatch, penalties.opening, penalties.extension, penalties.opening, penalties.extension
        )

    @always_inline
    def deleted(self, letters: Int) -> Int:
        """A deletion of `letters` reference letters at its cheaper piece, nothing for none."""
        if letters <= 0:
            return 0
        var cost = self.deletion_opening + letters * self.deletion_extension
        if self.pieces == 2:
            cost = min(cost, self.deletion_opening2 + letters * self.deletion_extension2)
        return cost

    @always_inline
    def inserted(self, letters: Int) -> Int:
        """An insertion of `letters` query letters at its cheaper piece, nothing for none."""
        if letters <= 0:
            return 0
        var cost = self.insertion_opening + letters * self.insertion_extension
        if self.pieces == 2:
            cost = min(cost, self.insertion_opening2 + letters * self.insertion_extension2)
        return cost

    @always_inline
    def gap_lanes[
        value: DType, width: Int
    ](self, letters: SIMD[DType.int16, width], deletion: Bool) -> SIMD[value, width]:
        """`deleted` or `inserted` of each lane's `letters` at once, as lanes of `value` hold them (see `held`)."""
        var count = letters.cast[DType.int32]()
        var opening = self.deletion_opening if deletion else self.insertion_opening
        var extension = self.deletion_extension if deletion else self.insertion_extension
        var cost = SIMD[DType.int32, width](Int32(opening)) + count * Int32(extension)
        if self.pieces == 2:
            var opening2 = self.deletion_opening2 if deletion else self.insertion_opening2
            var extension2 = self.deletion_extension2 if deletion else self.insertion_extension2
            cost = min(cost, SIMD[DType.int32, width](Int32(opening2)) + count * Int32(extension2))
        cost = count.gt(0).select(cost, SIMD[DType.int32, width](0))
        return min(cost, SIMD[DType.int32, width](Int32(far_of[value]()))).cast[value]()

    def dearest_step(self) -> Int:
        """The most any one step of the recurrence adds: a mismatch, or a gap's opening letter or a further one."""
        var dearest = max(self.mismatch, self.deletion_opening + self.deletion_extension)
        dearest = max(dearest, self.insertion_opening + self.insertion_extension)
        if self.pieces == 2:
            dearest = max(dearest, self.deletion_opening2 + self.deletion_extension2)
            dearest = max(dearest, self.insertion_opening2 + self.insertion_extension2)
        return dearest

    def fits_bytes(self) -> Bool:
        """Whether every step costs under a byte's 255, which a pair's lanes need to count anything."""
        return self.dearest_step() < 255

    def fits(self, rows: Int, columns: Int) -> Bool:
        """Whether a pair of `rows` reference letters and `columns` query letters stays inside 16 bits: a
        run of every row and every column at each piece, and a step more, under `HELD`; a layer starting
        from FAR grows no faster."""
        var dearest = self.deletion_opening + rows * self.deletion_extension
        dearest += self.insertion_opening + columns * self.insertion_extension
        if self.pieces == 2:
            dearest = max(
                dearest,
                self.deletion_opening2
                + rows * self.deletion_extension2
                + self.insertion_opening2
                + columns * self.insertion_extension2,
            )
        return dearest + self.dearest_step() < HELD

    def off_band(self, diagonal: Int, end: Int, ends: LaneEnds = LaneEnds(0, 0, 0, 0)) -> Int:
        """The least any path visiting `diagonal` costs, its end on diagonal `end` and its free letters
        `ends`: a gap out to the diagonal from the nearest start's side and one back to the nearest end's;
        nothing between the two."""
        var start_low = ends.start_low()
        var start_high = ends.start_high()
        var end_low = ends.end_low(end)
        var end_high = ends.end_high(end)
        if diagonal > max(start_high, end_high):
            return self.inserted(diagonal - start_high) + self.deleted(diagonal - end_high)
        if diagonal < min(start_low, end_low):
            return self.deleted(start_low - diagonal) + self.inserted(end_low - diagonal)
        return 0

    def gcd_scale(self) -> Int:
        """Largest common divisor of active non-negative cost fields, or 1 when tabled, non-positive, or unsafe."""
        if self.letters > 0:
            return 1
        if (
            self.mismatch < 0
            or self.deletion_opening < 0
            or self.deletion_extension < 0
            or self.insertion_opening < 0
            or self.insertion_extension < 0
        ):
            return 1
        var g = gcd(self.mismatch, self.deletion_opening)
        g = gcd(g, self.deletion_extension)
        g = gcd(g, self.insertion_opening)
        g = gcd(g, self.insertion_extension)
        if self.pieces == 2:
            if (
                self.deletion_opening2 < 0
                or self.deletion_extension2 < 0
                or self.insertion_opening2 < 0
                or self.insertion_extension2 < 0
            ):
                return 1
            g = gcd(g, self.deletion_opening2)
            g = gcd(g, self.deletion_extension2)
            g = gcd(g, self.insertion_opening2)
            g = gcd(g, self.insertion_extension2)
        if g <= 1 or g > Int.max // 32768:
            return 1
        return g

    def scaled(self, factor: Int) -> Self:
        """These costs with every active cost field divided by `factor`, preserving shape and table metadata."""
        if self.pieces == 2:
            return Self(
                self.mismatch // factor,
                self.deletion_opening // factor,
                self.deletion_extension // factor,
                self.insertion_opening // factor,
                self.insertion_extension // factor,
                self.pieces,
                self.deletion_opening2 // factor,
                self.deletion_extension2 // factor,
                self.insertion_opening2 // factor,
                self.insertion_extension2 // factor,
                self.letters,
                self.table,
            )
        return Self(
            self.mismatch // factor,
            self.deletion_opening // factor,
            self.deletion_extension // factor,
            self.insertion_opening // factor,
            self.insertion_extension // factor,
            self.pieces,
            self.deletion_opening2,
            self.deletion_extension2,
            self.insertion_opening2,
            self.insertion_extension2,
            self.letters,
            self.table,
        )


@always_inline
def _ksw2_ordered_costs(costs: LaneCosts) -> LaneCosts:
    """Returns `costs` with each direction's gap pieces ordered by cheaper first letter, matching `ksw_ties`."""
    var ordered = costs
    if ordered.pieces == 2:
        if (
            ordered.deletion_opening2 + ordered.deletion_extension2
            < ordered.deletion_opening + ordered.deletion_extension
        ):
            swap(ordered.deletion_opening, ordered.deletion_opening2)
            swap(ordered.deletion_extension, ordered.deletion_extension2)
        if (
            ordered.insertion_opening2 + ordered.insertion_extension2
            < ordered.insertion_opening + ordered.insertion_extension
        ):
            swap(ordered.insertion_opening, ordered.insertion_opening2)
            swap(ordered.insertion_extension, ordered.insertion_extension2)
    return ordered


@always_inline
def _ksw2_max_opening(costs: LaneCosts) -> Int:
    """Largest gap-open-only penalty across all active gap pieces (for KSW2 uint8 saturation guard)."""
    var max_open = max(costs.deletion_opening, costs.insertion_opening)
    if costs.pieces == 2:
        max_open = max(max_open, max(costs.deletion_opening2, costs.insertion_opening2))
    return max_open


@always_inline
def _scaled_max_cost(max_cost: Int, scale: Int) -> Int:
    """Scales `max_cost` into `scale`-divided cost units without wrapping sentinels or negative caps."""
    if max_cost == Int.max:
        return Int.max
    if max_cost < 0:
        return -1
    return max_cost // scale


def _snapshot_settled(pairs: Int, settled: ImmPointer[Bool, _]) -> List[Bool]:
    """Captures which pairs are already settled before a scaled lane call."""
    var snapshot = List[Bool](length=pairs, fill=False)
    for index in range(pairs):
        snapshot[index] = settled[unsafe_offset=index]
    return snapshot^


def _unscale_newly_settled(
    pairs: Int,
    scale: Int,
    before: List[Bool],
    costs_out: MutPointer[Optional[Int], _],
    settled: MutPointer[Bool, _],
):
    """Multiplies `costs_out` by `scale` only for pairs settled during this call with a value."""
    for index in range(pairs):
        if settled[unsafe_offset=index] and not before[index] and costs_out[unsafe_offset=index]:
            costs_out[unsafe_offset=index] = Optional(costs_out[unsafe_offset=index].value() * scale)


struct LaneSpace[value: DType](Movable):
    """A worker's memory for its groups, kept from group to group: the letters side by side, a row of
    each layer, the group's pairs, and the pairs its first bands did not prove."""

    var row_letters: List[UInt8]
    var column_letters: List[UInt8]
    var staging: List[UInt8]
    """Each lane's text whole, a lane after another, on its way to lying side by side."""
    var scores: List[SIMD[Self.value, lanes_of[Self.value]()]]
    var deletions: List[SIMD[Self.value, lanes_of[Self.value]()]]
    var deletions2: List[SIMD[Self.value, lanes_of[Self.value]()]]
    """The second gap piece's deletions, where the costs have one."""
    var flags: List[SIMD[DType.uint8, lanes_of[Self.value]()]]
    """For an alignment, each cell's flag on the band over a stretch of rows, a row after another (see
    `band_flags`)."""
    var saved: List[SIMD[Self.value, lanes_of[Self.value]()]]
    """Every layer's row on each multiple of `every` rows, for `band_flags` to sweep again from."""
    var every: Int
    var rows: Int
    """The group's most rows and columns, and each lane's own."""
    var columns: Int
    var row_ends: SIMD[DType.int16, lanes_of[Self.value]()]
    var column_ends: SIMD[DType.int16, lanes_of[Self.value]()]
    var stop: Int
    """The cost past which a lane is done with: once every lane's row has reached it, or its last row, the
    sweep stops (see `swept`); a byte's 255, or a cap's next cost."""
    var stopped: Bool
    """Whether the last sweep stopped early so."""
    var free: Bool
    """Whether any lane has free letters at an end, which its own allowances below give."""
    var last_columns: List[Int]
    """The lanes' last columns, each once, and the lanes ending on each, for `ends_reached`."""
    # Stored as uint8 (0/1) rather than bool: Mojo 1.3.0 miscompiles `List[SIMD[DType.bool, 64]]` indexing.
    var last_lanes: List[SIMD[DType.uint8, lanes_of[Self.value]()]]
    var start_rows: SIMD[DType.int16, lanes_of[Self.value]()]
    var end_rows: SIMD[DType.int16, lanes_of[Self.value]()]
    var start_columns: SIMD[DType.int16, lanes_of[Self.value]()]
    var end_columns: SIMD[DType.int16, lanes_of[Self.value]()]
    var found_diagonals: SIMD[DType.int16, lanes_of[Self.value]()]
    """With free ends, the diagonal of the cell each lane's least cost so far ends on (see `ends_reached`)."""
    var lowest_end: Bool
    """Of the cells a lane may end on at its least cost, whether `found_diagonals` keeps the one on the
    lowest diagonal, or the highest."""
    var group_has_sentinel: Bool
    """Whether any lane's real sequence bytes in the last `band_costs` group held `>= FIRST_SENTINEL`."""
    var members: List[Int]
    var retries: List[List[Int]]
    """The pairs its first bands did not prove, filed by the width of the band that will (see
    `proof`): a pair, its first cost, and that band's lowest and highest diagonal, four numbers a pair."""
    var cigar_buf: List[UInt8]
    """Reusable ASCII scratch buffer for fused in-worker CIGAR spelling."""
    var walk_moves: List[List[UInt8]]
    """Reusable per-slot move buffers for fused tracebacks (avoids per-pair heap allocation)."""

    def __init__(out self):
        self.row_letters = List[UInt8]()
        self.column_letters = List[UInt8]()
        self.staging = List[UInt8]()
        self.scores = List[SIMD[Self.value, lanes_of[Self.value]()]]()
        self.deletions = List[SIMD[Self.value, lanes_of[Self.value]()]]()
        self.deletions2 = List[SIMD[Self.value, lanes_of[Self.value]()]]()
        self.flags = List[SIMD[DType.uint8, lanes_of[Self.value]()]]()
        self.saved = List[SIMD[Self.value, lanes_of[Self.value]()]]()
        self.every = 0
        self.rows = 0
        self.columns = 0
        self.row_ends = SIMD[DType.int16, lanes_of[Self.value]()](-1)
        self.column_ends = SIMD[DType.int16, lanes_of[Self.value]()](0)
        self.stop = Int.max
        self.stopped = False
        self.free = False
        self.last_columns = List[Int]()
        self.last_lanes = List[SIMD[DType.uint8, lanes_of[Self.value]()]]()
        self.start_rows = SIMD[DType.int16, lanes_of[Self.value]()](0)
        self.end_rows = SIMD[DType.int16, lanes_of[Self.value]()](0)
        self.start_columns = SIMD[DType.int16, lanes_of[Self.value]()](0)
        self.end_columns = SIMD[DType.int16, lanes_of[Self.value]()](0)
        self.found_diagonals = SIMD[DType.int16, lanes_of[Self.value]()](0)
        self.lowest_end = True
        self.group_has_sentinel = False
        self.members = List[Int]()
        self.retries = List[List[Int]]()
        self.cigar_buf = List[UInt8]()
        self.walk_moves = List[List[UInt8]]()
        for _ in range(BUCKETS):
            self.retries.append(List[Int]())


comptime BLOCK = 8
"""Positions laid side by side at once: a lane's eight letters are one 64-bit load."""


def byte_order() -> Array[SIMDLength, 64]:
    """An 8 by 8 transpose of bytes inside 64: eight lanes' eight letters in, eight positions' out."""
    var mask = Array[SIMDLength, 64](fill=0)
    for position in range(BLOCK):
        for lane in range(8):
            mask[position * 8 + lane] = lane * BLOCK + position
    return mask^


def word_order[groups: Int]() -> Array[SIMDLength, groups * BLOCK]:
    """Words of `groups` groups of eight lanes, a group's eight positions in turn, to each position's
    words, a group's after another."""
    var mask = Array[SIMDLength, groups * BLOCK](fill=0)
    for position in range(BLOCK):
        for group in range(groups):
            mask[position * groups + group] = group * BLOCK + position
    return mask^


def holds_sentinel(bytes: ImmPointer[UInt8, _], count: Int) -> Bool:
    """Whether `bytes[0..count)` holds `FIRST_SENTINEL` (0xFE) or `SECOND_SENTINEL` (0xFF)."""
    comptime CHUNK = 32
    comptime HALF = CHUNK // 2
    if count >= CHUNK:
        var found = SIMD[DType.bool, CHUNK](fill=False)
        var index = 0
        while index + CHUNK <= count:
            found |= bytes.unsafe_offset(index).unsafe_load[width=CHUNK]().ge(FIRST_SENTINEL)
            index += CHUNK
        if index < count:
            found |= bytes.unsafe_offset(count - CHUNK).unsafe_load[width=CHUNK]().ge(FIRST_SENTINEL)
        return found.reduce_or()
    if count >= HALF:
        var found = bytes.unsafe_load[width=HALF]().ge(FIRST_SENTINEL)
        found |= bytes.unsafe_offset(count - HALF).unsafe_load[width=HALF]().ge(FIRST_SENTINEL)
        return found.reduce_or()
    for index in range(count):
        if bytes[unsafe_offset=index] >= FIRST_SENTINEL:
            return True
    return False


@always_inline
def pair_has_sentinel[R: Texts, Q: Texts](references: R, queries: Q, index: Int) -> Bool:
    """Whether pair `index`'s reference or query holds a sentinel byte (`>= FIRST_SENTINEL`)."""
    return holds_sentinel(references.letters(index), references.length(index)) or holds_sentinel(
        queries.letters(index), queries.length(index)
    )


@always_inline
def _side_by_side_direct[
    T: Texts, width: Int
](texts: T, members: List[Int], stride: Int, target: MutPointer[UInt8, _]) -> Tuple[Int, SIMD[DType.uint8, 64]]:
    """Transposes full forward blocks up to the shortest lane directly into `target`."""
    comptime groups = width // 8
    comptime bytes = byte_order()
    comptime words = word_order[groups]()
    var ptrs = Array[ImmPointer[UInt8, ImmUntrackedOrigin], width](fill=texts.letters(members[0]))
    var min_count = texts.length(members[0])
    comptime for lane in range(1, width):
        var index = members[lane]
        ptrs[lane] = texts.letters(index)
        min_count = min(min_count, texts.length(index))
    var direct_end = (min(min_count, stride) // BLOCK) * BLOCK
    var max_direct = SIMD[DType.uint8, 64](0)
    for start in range(0, direct_end, BLOCK):
        var turned = SIMD[DType.uint64, groups * BLOCK]()
        comptime for group in range(groups):
            var chunk = SIMD[DType.uint64, BLOCK]()
            comptime for lane in range(BLOCK):
                chunk[lane] = (
                    ptrs[group * BLOCK + lane].unsafe_offset(start).unsafe_bitcast[UInt64]().unsafe_load[alignment=1]()
                )
            var raw = bitcast[DType.uint8, 64](chunk)
            max_direct = max(max_direct, raw)
            var inner = bitcast[DType.uint64, BLOCK](raw.shuffle[bytes]())
            comptime for position in range(BLOCK):
                turned[group * BLOCK + position] = inner[position]
        target.unsafe_offset(start * width).unsafe_bitcast[UInt64]().unsafe_store(turned.shuffle[words]())
    return (direct_end, max_direct)


@always_inline
def _side_by_side_stage[
    T: Texts
](
    texts: T,
    members: List[Int],
    member_count: Int,
    direct_end: Int,
    tail_stride: Int,
    lanes: MutPointer[UInt8, _],
    reverse: Bool,
    pad: Int,
) -> Bool:
    """Copies each lane's tail (or full reversed/padded text) into `lanes`, returning whether any real byte
    is `>= FIRST_SENTINEL`."""
    comptime CHUNK = 16
    var max_tail = SIMD[DType.uint8, CHUNK](0)
    var tail_sentinel = False
    for lane in range(member_count):
        var index = members[lane]
        var count = texts.length(index)
        var destination = lanes.unsafe_offset(lane * tail_stride)
        if pad >= 0:
            # Sixteen at a time, then the rest: padding is never folded into `max_tail`.
            var fill = SIMD[DType.uint8, CHUNK](UInt8(pad))
            var position = count - direct_end
            while position + CHUNK <= tail_stride:
                destination.unsafe_offset(position).unsafe_store(fill)
                position += CHUNK
            while position < tail_stride:
                destination[unsafe_offset=position] = UInt8(pad)
                position += 1
        if reverse:
            var source = texts.letters(index)
            var position = 0
            while position + CHUNK <= count:
                var vec = source.unsafe_offset(count - position - CHUNK).unsafe_load[width=CHUNK]().reversed()
                max_tail = max(max_tail, vec)
                destination.unsafe_offset(position).unsafe_store(vec)
                position += CHUNK
            while position < count:
                var byte = source[unsafe_offset=count - 1 - position]
                if byte >= FIRST_SENTINEL:
                    tail_sentinel = True
                destination[unsafe_offset=position] = byte
                position += 1
        else:
            var source = texts.letters(index).unsafe_offset(direct_end)
            var tail_count = count - direct_end
            var position = 0
            while position + CHUNK <= tail_count:
                var vec = source.unsafe_offset(position).unsafe_load[width=CHUNK]()
                max_tail = max(max_tail, vec)
                destination.unsafe_offset(position).unsafe_store(vec)
                position += CHUNK
            while position < tail_count:
                var byte = source[unsafe_offset=position]
                if byte >= FIRST_SENTINEL:
                    tail_sentinel = True
                destination[unsafe_offset=position] = byte
                position += 1
    return tail_sentinel or max_tail.reduce_max() >= FIRST_SENTINEL


@always_inline
def _side_by_side_flush[
    width: Int
](lanes: ImmPointer[UInt8, _], direct_end: Int, tail_stride: Int, target: MutPointer[UInt8, _]):
    """Transposes staged bytes `[direct_end, direct_end + tail_stride)` into `target`."""
    comptime if width < 8:
        # Too few lanes for a block's 64-bit words, which 32-bit lanes on NEON's 128 bits leave: a byte at a
        # time.
        for start in range(tail_stride):
            comptime for lane in range(width):
                target[unsafe_offset=start * width + lane] = lanes[unsafe_offset=lane * tail_stride + start]
    else:
        comptime groups = width // 8
        comptime bytes = byte_order()
        comptime words = word_order[groups]()
        var block = Array[UInt8, width * BLOCK](fill=0)
        var block_ptr = block.unsafe_ptr()
        for offset in range(0, tail_stride, BLOCK):
            var start = direct_end + offset
            comptime for lane in range(width):
                block_ptr.unsafe_offset(lane * BLOCK).unsafe_bitcast[UInt64]().unsafe_store(
                    lanes.unsafe_offset(lane * tail_stride + offset).unsafe_bitcast[UInt64]().unsafe_load()
                )
            var turned = SIMD[DType.uint64, groups * BLOCK]()
            comptime for group in range(groups):
                var inner = bitcast[DType.uint64, BLOCK](
                    block_ptr.unsafe_offset(group * 64).unsafe_load[width=64]().shuffle[bytes]()
                )
                comptime for position in range(BLOCK):
                    turned[group * BLOCK + position] = inner[position]
            target.unsafe_offset(start * width).unsafe_bitcast[UInt64]().unsafe_store(turned.shuffle[words]())


@always_inline
def _side_by_side_broadcast[
    T: Texts, width: Int
](texts: T, member_count: Int, stride: Int, target: MutPointer[UInt8, _], reverse: Bool, pad: Int,) -> Bool:
    """Broadcasts a single shared sequence across `member_count` lanes with one sentinel scan and no staging."""
    var src = texts.letters(0)
    var count = texts.length(0)
    debug_assert(count <= stride, "broadcast text exceeds stride")
    var has_sentinel = holds_sentinel(src, count)
    if member_count == width:
        if reverse:
            for p in range(count):
                target.unsafe_offset(p * width).unsafe_store[alignment=1](
                    SIMD[DType.uint8, width](src[unsafe_offset=count - 1 - p])
                )
        else:
            for p in range(count):
                target.unsafe_offset(p * width).unsafe_store[alignment=1](
                    SIMD[DType.uint8, width](src[unsafe_offset=p])
                )
        if pad >= 0:
            var fill = SIMD[DType.uint8, width](UInt8(pad))
            for p in range(count, stride):
                target.unsafe_offset(p * width).unsafe_store[alignment=1](fill)
        return has_sentinel

    var lanes = SIMD[DType.uint8, width](0)
    comptime for i in range(width):
        lanes[i] = UInt8(i)
    var mask = lanes.lt(UInt8(member_count))
    if pad >= 0:
        var fill = SIMD[DType.uint8, width](UInt8(pad))
        if reverse:
            for p in range(count):
                var byte = SIMD[DType.uint8, width](src[unsafe_offset=count - 1 - p])
                target.unsafe_offset(p * width).unsafe_store[alignment=1](mask.select(byte, fill))
        else:
            for p in range(count):
                var byte = SIMD[DType.uint8, width](src[unsafe_offset=p])
                target.unsafe_offset(p * width).unsafe_store[alignment=1](mask.select(byte, fill))
        for p in range(count, stride):
            target.unsafe_offset(p * width).unsafe_store[alignment=1](fill)
    else:
        if reverse:
            for p in range(count):
                target.unsafe_offset(p * width).unsafe_store[alignment=1](
                    SIMD[DType.uint8, width](src[unsafe_offset=count - 1 - p])
                )
        else:
            for p in range(count):
                target.unsafe_offset(p * width).unsafe_store[alignment=1](
                    SIMD[DType.uint8, width](src[unsafe_offset=p])
                )
    return has_sentinel


def side_by_side[
    T: Texts, width: Int
](
    texts: T,
    members: List[Int],
    length: Int,
    mut staging: List[UInt8],
    target: MutPointer[UInt8, _],
    reverse: Bool = False,
    pad: Int = -1,
) -> Bool:
    """The members' texts, each back to front with `reverse`, position `p` of every lane at
    `target[p width:(p + 1) width]`, returning whether any lane's real bytes `[0..count)` hold
    `>= FIRST_SENTINEL` (padding bytes are never inspected).

    Broadcast texts (`T.is_broadcast()`, e.g. `SpanTexts`) splat the single shared sequence directly
    into `target` with one sentinel scan and no `staging` copy. For a full forward group (`width >= 8`),
    interior blocks up to every lane's shortest prefix transpose straight from the source texts into
    `target` with no `staging` copy, accumulating the maximum byte over the loaded vectors. Only
    unequal-length tails, partial groups, or reversed copies touch `staging`."""
    var member_count = len(members)
    if member_count == 0:
        return False
    var stride = ceildiv(max(length, 1), BLOCK) * BLOCK
    comptime if T.is_broadcast():
        return _side_by_side_broadcast[T, width](texts, member_count, stride, target, reverse, pad)
    var direct_end = 0
    var max_direct = SIMD[DType.uint8, 64](0)
    comptime if width >= 8:
        if not reverse and member_count == width:
            direct_end, max_direct = _side_by_side_direct[T, width](texts, members, stride, target)
            if direct_end == stride:
                return max_direct.reduce_max() >= FIRST_SENTINEL

    var tail_stride = stride - direct_end
    staging.resize(unsafe_uninit_length=width * tail_stride)
    var lanes = staging.unsafe_ptr()
    var tail_sent = _side_by_side_stage[T](texts, members, member_count, direct_end, tail_stride, lanes, reverse, pad)
    _side_by_side_flush[width](lanes, direct_end, tail_stride, target)
    return tail_sent or max_direct.reduce_max() >= FIRST_SENTINEL


comptime SECOND_PIECE_DELETION = gap_layer(1, True)
"""The layer of the second gap piece's deletions."""
comptime SECOND_PIECE_INSERTION = gap_layer(1, False)
"""The layer of the second gap piece's insertions."""
comptime SOURCE_MASK = ENTRY_MASK
"""A flag's low three bits: the source its alignment layer takes, as the wavefront's flags keep it."""


@always_inline
def extended_bit(layer: Int) -> UInt8:
    """A flag bit: gap layer `layer` extends, not opens, into the cell; the wavefront's same bit says the
    opposite (see `gap_affine.opened_bit`)."""
    return layer_bit(layer)


def band_costs[
    R: Texts, Q: Texts, value: DType, ksw2: Bool = False
](
    references: R,
    queries: Q,
    mut space: LaneSpace[value],
    low: Int,
    high: Int,
    costs: LaneCosts,
    reverse: Bool = False,
    every: Int = 0,
    mode: Mode = Mode.GLOBAL,
) -> SIMD[value, lanes_of[value]()]:
    """The least cost of each of `space.members`'s pairs over the paths on diagonals `low ..= high`, the
    letters `mode` leaves free at either end unaligned for nothing, `far_of[value]()` or more for a pair
    none of whose paths stays on them, or, in a byte, whose cost reaches 255; a lane past the members
    holds nothing. References run down the rows and queries across, both back to front with `reverse`.
    With `every` rows, the rows on a multiple of it are kept in `space.saved`, for `band_flags` to sweep
    a stretch again from."""
    var count = len(space.members)
    var rows = 0
    var columns = 0
    space.row_ends = SIMD[DType.int16, lanes_of[value]()](-1)
    space.column_ends = SIMD[DType.int16, lanes_of[value]()](0)
    space.free = False
    for lane in range(count):
        var index = space.members[lane]
        var reference = references.length(index)
        var query = queries.length(index)
        rows = max(rows, reference)
        columns = max(columns, query)
        space.row_ends[lane] = Int16(reference)
        space.column_ends[lane] = Int16(query)
        var ends = LaneEnds.of(mode, reference, query)
        space.start_rows[lane] = Int16(ends.start_rows)
        space.end_rows[lane] = Int16(ends.end_rows)
        space.start_columns[lane] = Int16(ends.start_columns)
        space.end_columns[lane] = Int16(ends.end_columns)
        space.free = space.free or ends.start_rows + ends.end_rows + ends.start_columns + ends.end_columns > 0
    if space.free:
        space.last_columns.clear()
        space.last_lanes.clear()
        for lane in range(count):
            var column = Int(space.column_ends[lane])
            if column not in space.last_columns:
                space.last_columns.append(column)
                space.last_lanes.append(space.column_ends.eq(Int16(column)).cast[DType.uint8]())
    space.rows = rows
    space.columns = columns
    space.every = every
    # Each position's letters side by side. Past a lane's own letters the rows and columns hold whatever
    # was there before: no cell past a pair's sequences feeds its corner.
    comptime WIDTH = lanes_of[value]()
    space.row_letters.resize(unsafe_uninit_length=ceildiv(max(rows, 1), BLOCK) * BLOCK * WIDTH)
    space.column_letters.resize(unsafe_uninit_length=ceildiv(max(columns, 1), BLOCK) * BLOCK * WIDTH)
    var row_sent = side_by_side[R, WIDTH](
        references, space.members, rows, space.staging, space.row_letters.unsafe_ptr(), reverse
    )
    var col_sent = side_by_side[Q, WIDTH](
        queries, space.members, columns, space.staging, space.column_letters.unsafe_ptr(), reverse
    )
    space.group_has_sentinel = row_sent or col_sent
    if costs.letters > 0:
        if costs.pieces == 2:
            return pieced_band_costs[value, 2, True, ksw2](space, low, high, costs, every)
        return pieced_band_costs[value, 1, True, ksw2](space, low, high, costs, every)
    if costs.pieces == 2:
        return pieced_band_costs[value, 2, False, ksw2](space, low, high, costs, every)
    return pieced_band_costs[value, 1, False, ksw2](space, low, high, costs, every)


def pieced_band_costs[
    value: DType, pieces: Int, tabled: Bool = False, ksw2: Bool = False
](mut space: LaneSpace[value], low: Int, high: Int, costs: LaneCosts, every: Int) -> SIMD[value, lanes_of[value]()]:
    """`band_costs` at `pieces` gap pieces, each pair's cost from `costs.table` with `tabled`, the letters
    already side by side."""
    comptime WIDTH = lanes_of[value]()
    comptime Lanes = SIMD[value, WIDTH]
    comptime FAR = far_of[value]()
    comptime if pieces == 1:
        if every <= 0 and costs.deletion_opening == 0 and costs.insertion_opening == 0:
            comptime if tabled:
                return _linear_band_costs[value, True, False](space, low, high, costs)
            if costs.mismatch == 1 and costs.deletion_extension == 1 and costs.insertion_extension == 1:
                return _linear_band_costs[value, False, True](space, low, high, costs)
            return _linear_band_costs[value, False, False](space, low, high, costs)
    var columns = space.columns
    space.stopped = False
    space.scores.resize(columns + 2, Lanes(FAR))
    space.deletions.resize(columns + 2, Lanes(FAR))
    comptime if pieces == 2:
        space.deletions2.resize(columns + 2, Lanes(FAR))
    first_row[value, pieces](space, low, high, costs)
    var found = Lanes(FAR)
    if space.free:
        space.found_diagonals = SIMD[DType.int16, lanes_of[value]()](0)
        var diagonals = space.found_diagonals
        ends_reached[value](space, low, high, 0, found, diagonals)
        space.found_diagonals = diagonals
        swept[value, pieces, False, True, tabled, ksw2](space, low, high, costs, 0, space.rows, found)
        return found
    for lane in range(len(space.members)):
        var column = Int(space.column_ends[lane])
        if space.row_ends[lane] == 0 and column >= low and column <= high:
            found[lane] = space.scores[column][lane]
    if every <= 0:
        swept[value, pieces, False, False, tabled, ksw2](space, low, high, costs, 0, space.rows, found)
        return found
    space.saved.clear()
    saved_row[value, pieces](space, low, high, 0)
    var row = 0
    while row < space.rows:
        var next = min(row + every, space.rows)
        swept[value, pieces, False, False, tabled, ksw2](space, low, high, costs, row, next, found)
        if space.stopped:
            # Every lane done: its walk, if any, stays in the rows kept so far.
            break
        if next % every == 0 and next < space.rows:
            saved_row[value, pieces](space, low, high, next)
        row = next
    return found


@always_inline
def held[value: DType](cost: Int) -> Scalar[value]:
    """A cost as a lane holds it, 255 or more a byte's 255."""
    return Scalar[value](min(cost, far_of[value]()))


def first_row[value: DType, pieces: Int](mut space: LaneSpace[value], low: Int, high: Int, costs: LaneCosts):
    """Every layer's row as row zero leaves it inside the band, an insertion of every column before, and
    reached by nothing elsewhere."""
    comptime Lanes = SIMD[value, lanes_of[value]()]
    comptime FAR = far_of[value]()
    var scores = space.scores.unsafe_ptr()
    var deletions = space.deletions.unsafe_ptr()
    var deletions2 = space.deletions2.unsafe_ptr()
    for column in range(space.columns + 2):
        scores[unsafe_offset=column] = Lanes(FAR)
        deletions[unsafe_offset=column] = Lanes(FAR)
        comptime if pieces == 2:
            deletions2[unsafe_offset=column] = Lanes(FAR)
    if space.free:
        # Each lane's free query letters cost nothing; past them, a gap from the last.
        for column in range(max(low, 0), min(high, space.columns) + 1):
            scores[unsafe_offset=column] = costs.gap_lanes[value](Int16(column) - space.start_columns, False)
        return
    for column in range(max(low, 0), min(high, space.columns) + 1):
        scores[unsafe_offset=column] = Lanes(held[value](costs.inserted(column)))


@always_inline
def saved_span(row: Int, low: Int, high: Int, columns: Int) -> Tuple[Int, Int]:
    """The columns of row `row` a sweep from it reads again: its band and the column before."""
    return (max(max(row + low, 0) - 1, 0), min(row + high, columns))


def saved_row[value: DType, pieces: Int](mut space: LaneSpace[value], low: Int, high: Int, row: Int):
    """Keeps row `row` of every layer in `space.saved`, as a sweep from it reads it, `high - low + 2`
    entries a layer."""
    comptime Lanes = SIMD[value, lanes_of[value]()]
    var stride = high - low + 2
    var bounds = saved_span(row, low, high, space.columns)
    var start = len(space.saved)
    space.saved.resize(start + (1 + pieces) * stride, Lanes(0))
    var target = space.saved.unsafe_ptr().unsafe_offset(start)
    for column in range(bounds[0], bounds[1] + 1):
        target[unsafe_offset=column - bounds[0]] = space.scores[column]
        target[unsafe_offset=stride + column - bounds[0]] = space.deletions[column]
        comptime if pieces == 2:
            target[unsafe_offset=2 * stride + column - bounds[0]] = space.deletions2[column]


def restored_row[
    value: DType, pieces: Int
](mut space: LaneSpace[value], low: Int, high: Int, row: Int, slot: Int, rows: Int):
    """Every layer's row as the sweep left it after row `row`, from `space.saved`'s slot `slot`: what a
    sweep of the next `rows` rows from it reads, the band and the column before, and the columns past the
    band they reach, one a row, reached by nothing, as no later row had written there yet."""
    comptime Lanes = SIMD[value, lanes_of[value]()]
    comptime FAR = far_of[value]()
    var stride = high - low + 2
    var bounds = saved_span(row, low, high, space.columns)
    var source = space.saved.unsafe_ptr().unsafe_offset(slot * (1 + pieces) * stride)
    for column in range(bounds[0], bounds[1] + 1):
        space.scores[column] = source[unsafe_offset=column - bounds[0]]
        space.deletions[column] = source[unsafe_offset=stride + column - bounds[0]]
        comptime if pieces == 2:
            space.deletions2[column] = source[unsafe_offset=2 * stride + column - bounds[0]]
    for column in range(bounds[1] + 1, min(bounds[1] + rows + 1, space.columns + 2)):
        space.scores[column] = Lanes(FAR)
        space.deletions[column] = Lanes(FAR)
        comptime if pieces == 2:
            space.deletions2[column] = Lanes(FAR)


def band_flags[
    value: DType, ksw2: Bool = False
](mut space: LaneSpace[value], low: Int, high: Int, costs: LaneCosts, start: Int, end: Int):
    """Sweeps rows `start + 1 ..= end` again, from the row `band_costs` kept at `start`, keeping each cell's
    flag in `space.flags`, a row after another from `start + 1` (see `swept`)."""
    var found = SIMD[value, lanes_of[value]()](0)
    if costs.pieces == 2:
        if start == 0:
            first_row[value, 2](space, low, high, costs)
        else:
            restored_row[value, 2](space, low, high, start, start // space.every, end - start)
        if costs.letters > 0:
            swept[value, 2, True, False, True, ksw2](space, low, high, costs, start, end, found)
        else:
            swept[value, 2, True, False, False, ksw2](space, low, high, costs, start, end, found)
    else:
        if start == 0:
            first_row[value, 1](space, low, high, costs)
        else:
            restored_row[value, 1](space, low, high, start, start // space.every, end - start)
        if costs.letters > 0:
            swept[value, 1, True, False, True, ksw2](space, low, high, costs, start, end, found)
        else:
            swept[value, 1, True, False, False, ksw2](space, low, high, costs, start, end, found)


def ends_reached[
    value: DType
](
    space: LaneSpace[value],
    low: Int,
    high: Int,
    row: Int,
    mut found: SIMD[value, lanes_of[value]()],
    mut found_diagonals: SIMD[DType.int16, lanes_of[value]()],
):
    """Lowers each lane's `found` to its cells on row `row` an alignment may end on: its last column, on
    a row its free reference letters reach, and on its last row, every column its free query letters do;
    inside the band. The last columns a column at a time, every lane ending on it at once. Each lane's
    `found_diagonals` (`space.found_diagonals`, passed apart so the caller's pointers into `space` stay
    valid) follows the cell, of those at its least cost the one on the lowest diagonal, or with
    `space.lowest_end` off the highest."""
    comptime WIDTH = lanes_of[value]()
    comptime Lanes = SIMD[value, WIDTH]
    comptime Diagonals = SIMD[DType.int16, WIDTH]
    var last_rows = space.row_ends
    var reached = (last_rows - space.end_rows).le(Int16(row)) & last_rows.ge(Int16(row))
    if not reached.reduce_or():
        return
    var first = max(row + low, 0)
    var last = min(row + high, space.columns)
    var lowest = space.lowest_end
    for slot in range(len(space.last_columns)):
        var column = space.last_columns[slot]
        if column >= first and column <= last:
            var cell = space.scores[column]
            var diagonal = Diagonals(Int16(column - row))
            var nearer = diagonal.lt(found_diagonals) if lowest else diagonal.gt(found_diagonals)
            var taken = space.last_lanes[slot].ne(0) & reached & (cell.lt(found) | (cell.eq(found) & nearer))
            found = taken.select(cell, found)
            found_diagonals = taken.select(diagonal, found_diagonals)
    # A lane's free query letters on its last row, once.
    var finishing = last_rows.eq(Int16(row)) & space.end_columns.gt(0)
    if finishing.reduce_or():
        for lane in range(len(space.members)):
            if finishing[lane]:
                var column = Int(space.column_ends[lane])
                var best = found[lane]
                var best_diagonal = Int(found_diagonals[lane])
                for end in range(max(column - Int(space.end_columns[lane]), first), min(column, last) + 1):
                    var cell = space.scores[end][lane]
                    var diagonal = end - row
                    var nearer = diagonal < best_diagonal if lowest else diagonal > best_diagonal
                    if cell < best or (cell == best and nearer):
                        best = cell
                        best_diagonal = diagonal
                found[lane] = best
                found_diagonals[lane] = Int16(best_diagonal)


@fieldwise_init
struct _SweptCosts[value: DType](TrivialRegisterPassable):
    """Pre-splatted SIMD penalty vectors for `swept`."""

    var mismatch: SIMD[Self.value, lanes_of[Self.value]()]
    var delete_open: SIMD[Self.value, lanes_of[Self.value]()]
    var delete_extend: SIMD[Self.value, lanes_of[Self.value]()]
    var insert_open: SIMD[Self.value, lanes_of[Self.value]()]
    var insert_extend: SIMD[Self.value, lanes_of[Self.value]()]
    var delete_open2: SIMD[Self.value, lanes_of[Self.value]()]
    var delete_extend2: SIMD[Self.value, lanes_of[Self.value]()]
    var insert_open2: SIMD[Self.value, lanes_of[Self.value]()]
    var insert_extend2: SIMD[Self.value, lanes_of[Self.value]()]
    var delete_open_only: SIMD[Self.value, lanes_of[Self.value]()]
    var insert_open_only: SIMD[Self.value, lanes_of[Self.value]()]
    var delete_open_only2: SIMD[Self.value, lanes_of[Self.value]()]
    var insert_open_only2: SIMD[Self.value, lanes_of[Self.value]()]

    @staticmethod
    @always_inline
    def of(costs: LaneCosts) -> Self:
        comptime Lanes = SIMD[Self.value, lanes_of[Self.value]()]
        return Self(
            Lanes(held[Self.value](costs.mismatch)),
            Lanes(held[Self.value](costs.deletion_opening + costs.deletion_extension)),
            Lanes(held[Self.value](costs.deletion_extension)),
            Lanes(held[Self.value](costs.insertion_opening + costs.insertion_extension)),
            Lanes(held[Self.value](costs.insertion_extension)),
            Lanes(held[Self.value](costs.deletion_opening2 + costs.deletion_extension2)),
            Lanes(held[Self.value](costs.deletion_extension2)),
            Lanes(held[Self.value](costs.insertion_opening2 + costs.insertion_extension2)),
            Lanes(held[Self.value](costs.insertion_extension2)),
            Lanes(held[Self.value](costs.deletion_opening)),
            Lanes(held[Self.value](costs.insertion_opening)),
            Lanes(held[Self.value](costs.deletion_opening2)),
            Lanes(held[Self.value](costs.insertion_opening2)),
        )


@always_inline
def _swept_init_left[
    value: DType, pieces: Int, free: Bool
](
    start_rows: SIMD[DType.int16, lanes_of[value]()],
    costs: LaneCosts,
    row: Int,
    first: Int,
    scores: MutPointer[SIMD[value, lanes_of[value]()], _],
    deletions: MutPointer[SIMD[value, lanes_of[value]()], _],
    deletions2: MutPointer[SIMD[value, lanes_of[value]()], _],
) -> Tuple[Int, SIMD[value, lanes_of[value]()], SIMD[value, lanes_of[value]()]]:
    """Initializes the left edge or clears the column left of the band, returning `(first, left, diagonal)`."""
    comptime Lanes = SIMD[value, lanes_of[value]()]
    comptime FAR = far_of[value]()
    if first == 0:
        # The left edge: a deletion of every row so far, past the lane's free reference letters.
        var diagonal = scores[unsafe_offset=0]
        var left: Lanes
        comptime if free:
            left = costs.gap_lanes[value](Int16(row) - start_rows, True)
        else:
            left = Lanes(held[value](costs.deleted(row)))
        scores[unsafe_offset=0] = left
        return (1, left, diagonal)
    # The column before the band's first: the last row's value there, which this row's band has left, so it
    # reads as reached by nothing from here on.
    var diagonal = scores[unsafe_offset=first - 1]
    scores[unsafe_offset=first - 1] = Lanes(FAR)
    deletions[unsafe_offset=first - 1] = Lanes(FAR)
    comptime if pieces == 2:
        deletions2[unsafe_offset=first - 1] = Lanes(FAR)
    return (first, Lanes(FAR), diagonal)


@always_inline
def _record_cell_flag[
    value: DType, pieces: Int, ksw2: Bool = False
](
    score: SIMD[value, lanes_of[value]()],
    equal: SIMD[DType.bool, lanes_of[value]()],
    substituted: SIMD[value, lanes_of[value]()],
    deletion: SIMD[value, lanes_of[value]()],
    opened_deletion: SIMD[value, lanes_of[value]()],
    extended_deletion: SIMD[value, lanes_of[value]()],
    insertion: SIMD[value, lanes_of[value]()],
    opened_insertion: SIMD[value, lanes_of[value]()],
    extended_insertion: SIMD[value, lanes_of[value]()],
    deletion2: SIMD[value, lanes_of[value]()],
    opened_deletion2: SIMD[value, lanes_of[value]()],
    extended_deletion2: SIMD[value, lanes_of[value]()],
    insertion2: SIMD[value, lanes_of[value]()],
    opened_insertion2: SIMD[value, lanes_of[value]()],
    extended_insertion2: SIMD[value, lanes_of[value]()],
    swept_costs: _SweptCosts[value],
) -> SIMD[DType.uint8, lanes_of[value]()]:
    """Encodes a cell's winning backtrace source and gap-extension bits in tie priority order."""
    comptime Flags = SIMD[DType.uint8, lanes_of[value]()]
    comptime if ksw2:
        # KSW2 priority: ALIGNED (0) > D1 (1) > I1 (2) > D2 (3) > I2 (4).
        var flag = Flags(UInt8(ALIGNED))
        comptime if pieces == 2:
            flag = insertion2.eq(score).select(Flags(UInt8(SECOND_PIECE_INSERTION)), flag)
            flag = deletion2.eq(score).select(Flags(UInt8(SECOND_PIECE_DELETION)), flag)
        flag = insertion.eq(score).select(Flags(UInt8(SECOND_GAP)), flag)
        flag = deletion.eq(score).select(Flags(UInt8(FIRST_GAP)), flag)
        flag = substituted.eq(score).select(Flags(UInt8(ALIGNED)), flag)
        flag |= deletion.lt(added(score, swept_costs.delete_open_only)).select(Flags(extended_bit(FIRST_GAP)), Flags(0))
        flag |= insertion.lt(added(score, swept_costs.insert_open_only)).select(
            Flags(extended_bit(SECOND_GAP)), Flags(0)
        )
        comptime if pieces == 2:
            flag |= deletion2.lt(added(score, swept_costs.delete_open_only2)).select(
                Flags(extended_bit(SECOND_PIECE_DELETION)), Flags(0)
            )
            flag |= insertion2.lt(added(score, swept_costs.insert_open_only2)).select(
                Flags(extended_bit(SECOND_PIECE_INSERTION)), Flags(0)
            )
        return flag
    # The lowest priority first, each source as cheap as the cell taking over from the last.
    var flag = insertion.eq(score).select(Flags(UInt8(SECOND_GAP)), Flags(UInt8(ALIGNED)))
    comptime if pieces == 2:
        flag = insertion2.eq(score).select(Flags(UInt8(SECOND_PIECE_INSERTION)), flag)
    flag = deletion.eq(score).select(Flags(UInt8(FIRST_GAP)), flag)
    comptime if pieces == 2:
        flag = deletion2.eq(score).select(Flags(UInt8(SECOND_PIECE_DELETION)), flag)
    flag = (~equal & substituted.eq(score)).select(Flags(UInt8(ALIGNED)), flag)
    flag |= extended_deletion.le(opened_deletion).select(Flags(extended_bit(FIRST_GAP)), Flags(0))
    flag |= extended_insertion.le(opened_insertion).select(Flags(extended_bit(SECOND_GAP)), Flags(0))
    comptime if pieces == 2:
        flag |= extended_deletion2.le(opened_deletion2).select(Flags(extended_bit(SECOND_PIECE_DELETION)), Flags(0))
        flag |= extended_insertion2.le(opened_insertion2).select(Flags(extended_bit(SECOND_PIECE_INSERTION)), Flags(0))
    return flag


@always_inline
def _record_row_ends[
    value: DType, record: Bool, free: Bool
](
    space: LaneSpace[value],
    low: Int,
    high: Int,
    row: Int,
    last: Int,
    mut found: SIMD[value, lanes_of[value]()],
    mut found_diagonals: SIMD[DType.int16, lanes_of[value]()],
):
    """Records each lane whose reference ends on `row`, either its corner or every free end cell."""
    comptime if free:
        ends_reached[value](space, low, high, row, found, found_diagonals)
    elif not record:
        if space.row_ends.eq(Int16(row)).reduce_or():
            for lane in range(len(space.members)):
                if Int(space.row_ends[lane]) == row:
                    var column = Int(space.column_ends[lane])
                    if column >= max(row + low, 0) and column <= last:
                        found[lane] = space.scores[column][lane]


@always_inline
def _swept_columns[
    value: DType, pieces: Int, record: Bool, tabled: Bool, ksw2: Bool = False
](
    first: Int,
    last: Int,
    letter: SIMD[DType.uint8, lanes_of[value]()],
    row_entries: SIMD[DType.uint8, lanes_of[value]()],
    table: SIMD[DType.uint8, TABLE_ENTRIES],
    swept_costs: _SweptCosts[value],
    column_source: ImmPointer[UInt8, _],
    scores: MutPointer[SIMD[value, lanes_of[value]()], _],
    deletions: MutPointer[SIMD[value, lanes_of[value]()], _],
    deletions2: MutPointer[SIMD[value, lanes_of[value]()], _],
    row_flags: MutPointer[SIMD[DType.uint8, lanes_of[value]()], _],
    var left: SIMD[value, lanes_of[value]()],
    var diagonal: SIMD[value, lanes_of[value]()],
) -> SIMD[value, lanes_of[value]()]:
    """Sweeps columns `first ..= last` of one row, returning the row's lane-wise minimum cost."""
    comptime WIDTH = lanes_of[value]()
    comptime Lanes = SIMD[value, WIDTH]
    comptime FAR = far_of[value]()
    var insertion = Lanes(FAR)
    var insertion2 = Lanes(FAR)
    var least = left
    for column in range(first, last + 1):
        var other = column_source.unsafe_offset((column - 1) * WIDTH).unsafe_load[width=WIDTH]()
        var above = scores[unsafe_offset=column]
        var equal = letter.eq(other)
        var substituted: Lanes
        comptime if tabled:
            substituted = added(diagonal, looked_up[value, WIDTH, False](table, row_entries + other))
        else:
            substituted = added(diagonal, equal.select(Lanes(0), swept_costs.mismatch))
        var opened_deletion = added(above, swept_costs.delete_open)
        var extended_deletion = added(deletions[unsafe_offset=column], swept_costs.delete_extend)
        var deletion = min(opened_deletion, extended_deletion)
        var opened_insertion = added(left, swept_costs.insert_open)
        var extended_insertion = added(insertion, swept_costs.insert_extend)
        insertion = min(opened_insertion, extended_insertion)
        var score = min(min(substituted, deletion), insertion)
        var deletion2 = Lanes(FAR)
        var opened_deletion2 = Lanes(FAR)
        var extended_deletion2 = Lanes(FAR)
        var opened_insertion2 = Lanes(FAR)
        var extended_insertion2 = Lanes(FAR)
        comptime if pieces == 2:
            opened_deletion2 = added(above, swept_costs.delete_open2)
            extended_deletion2 = added(deletions2[unsafe_offset=column], swept_costs.delete_extend2)
            deletion2 = min(opened_deletion2, extended_deletion2)
            opened_insertion2 = added(left, swept_costs.insert_open2)
            extended_insertion2 = added(insertion2, swept_costs.insert_extend2)
            insertion2 = min(opened_insertion2, extended_insertion2)
            score = min(score, min(deletion2, insertion2))
            deletions2[unsafe_offset=column] = deletion2
        comptime if record:
            row_flags[unsafe_offset=column] = _record_cell_flag[value, pieces, ksw2](
                score,
                equal,
                substituted,
                deletion,
                opened_deletion,
                extended_deletion,
                insertion,
                opened_insertion,
                extended_insertion,
                deletion2,
                opened_deletion2,
                extended_deletion2,
                insertion2,
                opened_insertion2,
                extended_insertion2,
                swept_costs,
            )
        deletions[unsafe_offset=column] = deletion
        scores[unsafe_offset=column] = score
        comptime if not record:
            least = min(least, score)
        diagonal = above
        left = score
    return least


def swept[
    value: DType, pieces: Int, record: Bool, free: Bool = False, tabled: Bool = False, ksw2: Bool = False
](
    mut space: LaneSpace[value],
    low: Int,
    high: Int,
    costs: LaneCosts,
    start: Int,
    end: Int,
    mut found: SIMD[value, lanes_of[value]()],
):
    """Gotoh's recurrence over rows `start + 1 ..= end` of the band, every lane at once, from the rows
    `space` holds for row `start`; a lane whose reference ends on one of them reads its corner into
    `found`, or with `free`, every cell it may end on (see `ends_reached`).

    With `record`, each cell keeps a flag in `space.flags`, for `traced`: the source its alignment layer
    takes, `ALIGNED` for the diagonal, and a bit a gap layer, `extended_bit`, where the layer extends. The
    source is the one the wavefront's backtrace takes (see `Ties`): of the moves into the cell as cheap as
    it, a substitution, then a letter of the reference alone, then one of the query, the second gap piece
    before the first, and only then a match; a gap layer's extension before its opening."""
    comptime WIDTH = lanes_of[value]()
    comptime Lanes = SIMD[value, WIDTH]
    comptime FAR = far_of[value]()
    var columns = space.columns
    var span = high - low + 1
    comptime if record:
        space.flags.resize(unsafe_uninit_length=(end - start) * span)
    var flags = space.flags.unsafe_ptr()
    var scores = space.scores.unsafe_ptr()
    var deletions = space.deletions.unsafe_ptr()
    var deletions2 = space.deletions2.unsafe_ptr()
    var row_ends = space.row_ends
    var swept_costs = _SweptCosts[value].of(costs)
    var row_source = space.row_letters.unsafe_ptr()
    var column_source = space.column_letters.unsafe_ptr()
    var stopping = space.stop <= FAR
    var stop = Lanes(Scalar[value](min(space.stop, FAR)))
    for row in range(start + 1, end + 1):
        var first = max(row + low, 0)
        var last = min(row + high, columns)
        if first > last:
            continue
        var letter = row_source.unsafe_offset((row - 1) * WIDTH).unsafe_load[width=WIDTH]()
        # With a table, the row's letters as the first half of each pair's entry.
        var row_entries = letter * UInt8(costs.letters)
        var left: Lanes
        var diagonal: Lanes
        first, left, diagonal = _swept_init_left[value, pieces, free](
            space.start_rows, costs, row, first, scores, deletions, deletions2
        )
        var row_flags = flags.unsafe_offset((row - start - 1) * span - row - low)
        var least = _swept_columns[value, pieces, record, tabled, ksw2](
            first,
            last,
            letter,
            row_entries,
            costs.table,
            swept_costs,
            column_source,
            scores,
            deletions,
            deletions2,
            row_flags,
            left,
            diagonal,
        )
        comptime if free or not record:
            var diagonals = space.found_diagonals
            _record_row_ends[value, record, free](space, low, high, row, last, found, diagonals)
            comptime if free:
                space.found_diagonals = diagonals
        # No row costs less than the one before, every cell coming from it or from its left at no saving:
        # once every lane's row has reached `stop`, or the lane has passed its last row, no lane can end
        # under it, and the sweep has nothing left to find.
        comptime if not record:
            if stopping and (least.ge(stop) | row_ends.le(Int16(row))).reduce_and():
                space.stopped = True
                return


def _first_row_linear[value: DType](mut space: LaneSpace[value], low: Int, high: Int, costs: LaneCosts):
    """Row zero of the single-layer linear DP inside the band, without touching `space.deletions`."""
    comptime Lanes = SIMD[value, lanes_of[value]()]
    comptime FAR = far_of[value]()
    var scores = space.scores.unsafe_ptr()
    for column in range(space.columns + 2):
        scores[unsafe_offset=column] = Lanes(FAR)
    if space.free:
        for column in range(max(low, 0), min(high, space.columns) + 1):
            scores[unsafe_offset=column] = costs.gap_lanes[value](Int16(column) - space.start_columns, False)
        return
    for column in range(max(low, 0), min(high, space.columns) + 1):
        scores[unsafe_offset=column] = Lanes(held[value](costs.inserted(column)))


@always_inline
def _swept_init_left_linear[
    value: DType, free: Bool
](
    start_rows: SIMD[DType.int16, lanes_of[value]()],
    costs: LaneCosts,
    row: Int,
    first: Int,
    scores: MutPointer[SIMD[value, lanes_of[value]()], _],
) -> Tuple[Int, SIMD[value, lanes_of[value]()], SIMD[value, lanes_of[value]()]]:
    """Initializes the left edge or clears the column left of the band for linear DP."""
    comptime Lanes = SIMD[value, lanes_of[value]()]
    comptime FAR = far_of[value]()
    if first == 0:
        var diagonal = scores[unsafe_offset=0]
        var left: Lanes
        comptime if free:
            left = costs.gap_lanes[value](Int16(row) - start_rows, True)
        else:
            left = Lanes(held[value](costs.deleted(row)))
        scores[unsafe_offset=0] = left
        return (1, left, diagonal)
    var diagonal = scores[unsafe_offset=first - 1]
    scores[unsafe_offset=first - 1] = Lanes(FAR)
    return (first, Lanes(FAR), diagonal)


@always_inline
def _swept_columns_linear[
    value: DType, tabled: Bool, unit: Bool
](
    first: Int,
    last: Int,
    letter: SIMD[DType.uint8, lanes_of[value]()],
    row_entries: SIMD[DType.uint8, lanes_of[value]()],
    table: SIMD[DType.uint8, TABLE_ENTRIES],
    mismatch: SIMD[value, lanes_of[value]()],
    delete_extend: SIMD[value, lanes_of[value]()],
    insert_extend: SIMD[value, lanes_of[value]()],
    column_source: ImmPointer[UInt8, _],
    scores: MutPointer[SIMD[value, lanes_of[value]()], _],
    var left: SIMD[value, lanes_of[value]()],
    var diagonal: SIMD[value, lanes_of[value]()],
) -> SIMD[value, lanes_of[value]()]:
    """Sweeps columns `first ..= last` of one row for single-layer linear or unit-cost DP."""
    comptime WIDTH = lanes_of[value]()
    comptime Lanes = SIMD[value, WIDTH]
    var least = left
    for column in range(first, last + 1):
        var other = column_source.unsafe_offset((column - 1) * WIDTH).unsafe_load[width=WIDTH]()
        var above = scores[unsafe_offset=column]
        var substituted: Lanes
        comptime if tabled:
            substituted = added(diagonal, looked_up[value, WIDTH, False](table, row_entries + other))
        elif unit:
            var equal = letter.eq(other)
            substituted = added(diagonal, equal.select(Lanes(0), Lanes(1)))
        else:
            var equal = letter.eq(other)
            substituted = added(diagonal, equal.select(Lanes(0), mismatch))
        var score: Lanes
        comptime if unit:
            score = min(substituted, added(min(above, left), Lanes(1)))
        else:
            score = min(substituted, min(added(above, delete_extend), added(left, insert_extend)))
        scores[unsafe_offset=column] = score
        least = min(least, score)
        diagonal = above
        left = score
    return least


def _swept_linear[
    value: DType, free: Bool = False, tabled: Bool = False, unit: Bool = False
](
    mut space: LaneSpace[value],
    low: Int,
    high: Int,
    costs: LaneCosts,
    start: Int,
    end: Int,
    mut found: SIMD[value, lanes_of[value]()],
):
    """Single-layer linear/unit-cost distance sweep over rows `start + 1 ..= end` of the band."""
    comptime WIDTH = lanes_of[value]()
    comptime Lanes = SIMD[value, WIDTH]
    comptime FAR = far_of[value]()
    var columns = space.columns
    var scores = space.scores.unsafe_ptr()
    var row_ends = space.row_ends
    var mismatch = Lanes(held[value](costs.mismatch))
    var delete_extend = Lanes(held[value](costs.deletion_extension))
    var insert_extend = Lanes(held[value](costs.insertion_extension))
    var row_source = space.row_letters.unsafe_ptr()
    var column_source = space.column_letters.unsafe_ptr()
    var stopping = space.stop <= FAR
    var stop = Lanes(Scalar[value](min(space.stop, FAR)))
    for row in range(start + 1, end + 1):
        var first = max(row + low, 0)
        var last = min(row + high, columns)
        if first > last:
            continue
        var letter = row_source.unsafe_offset((row - 1) * WIDTH).unsafe_load[width=WIDTH]()
        var row_entries = letter * UInt8(costs.letters)
        var left: Lanes
        var diagonal: Lanes
        first, left, diagonal = _swept_init_left_linear[value, free](space.start_rows, costs, row, first, scores)
        var least = _swept_columns_linear[value, tabled, unit](
            first,
            last,
            letter,
            row_entries,
            costs.table,
            mismatch,
            delete_extend,
            insert_extend,
            column_source,
            scores,
            left,
            diagonal,
        )
        var diagonals = space.found_diagonals
        _record_row_ends[value, False, free](space, low, high, row, last, found, diagonals)
        comptime if free:
            space.found_diagonals = diagonals
        if stopping and (least.ge(stop) | row_ends.le(Int16(row))).reduce_and():
            space.stopped = True
            return


def _linear_band_costs[
    value: DType, tabled: Bool, unit: Bool
](mut space: LaneSpace[value], low: Int, high: Int, costs: LaneCosts) -> SIMD[value, lanes_of[value]()]:
    """Single-layer distance path for one-piece zero-opening linear costs with `every <= 0`."""
    comptime Lanes = SIMD[value, lanes_of[value]()]
    comptime FAR = far_of[value]()
    space.stopped = False
    space.scores.resize(space.columns + 2, Lanes(FAR))
    _first_row_linear[value](space, low, high, costs)
    var found = Lanes(FAR)
    if space.free:
        space.found_diagonals = SIMD[DType.int16, lanes_of[value]()](0)
        var diagonals = space.found_diagonals
        ends_reached[value](space, low, high, 0, found, diagonals)
        space.found_diagonals = diagonals
        _swept_linear[value, True, tabled, unit](space, low, high, costs, 0, space.rows, found)
        return found
    for lane in range(len(space.members)):
        var column = Int(space.column_ends[lane])
        if space.row_ends[lane] == 0 and column >= low and column <= high:
            found[lane] = space.scores[column][lane]
    _swept_linear[value, False, tabled, unit](space, low, high, costs, 0, space.rows, found)
    return found


def lane_distances[
    R: Texts, Q: Texts
](
    pairs: Int,
    references: R,
    queries: Q,
    costs: LaneCosts,
    reference_band: Band,
    max_cost: Int,
    workers: Int,
    costs_out: MutPointer[Optional[Int], _],
    settled: MutPointer[Bool, _],
    mode: Mode = Mode.GLOBAL,
    max_length: Int = MAX_DISTANCE_LANE_LENGTH,
) -> Int:
    """Every pair `settled` does not already mark that the lanes hold, its distance within `reference_band`
    with the letters `mode` leaves free at either end into `costs_out`, None past `max_cost` or with no
    path inside the band, and `settled` set; the others left for the caller, a pair with an empty side
    among them when an end is free. The pairs settled here: first in bytes, where every step's cost fits
    one, then in 16 bits."""
    var g = costs.gcd_scale()
    var run_costs = costs.scaled(g) if g > 1 else costs
    var run_max = _scaled_max_cost(max_cost, g) if g > 1 else max_cost
    var snap = _snapshot_settled(pairs, settled.as_imm()) if g > 1 else List[Bool]()
    var before = 0
    for index in range(pairs):
        before += Int(settled[unsafe_offset=index])
    var unlocated = List[Int](length=1, fill=0)
    if run_costs.fits_bytes():
        lane_stage[R, Q, DType.uint8](
            pairs,
            references,
            queries,
            run_costs,
            reference_band,
            run_max,
            workers,
            costs_out,
            settled,
            mode,
            unlocated.unsafe_ptr(),
            max_length=max_length,
        )
        # Skip the 16-bit pass (and its thread barriers) when 8-bit lanes settled every pair.
        var after8 = 0
        for index in range(pairs):
            after8 += Int(settled[unsafe_offset=index])
        if after8 == pairs:
            if g > 1:
                _unscale_newly_settled(pairs, g, snap, costs_out, settled)
            return after8 - before
    lane_stage[R, Q, DType.int16](
        pairs,
        references,
        queries,
        run_costs,
        reference_band,
        run_max,
        workers,
        costs_out,
        settled,
        mode,
        unlocated.unsafe_ptr(),
        max_length=max_length,
    )
    if g > 1:
        _unscale_newly_settled(pairs, g, snap, costs_out, settled)
    # A stage leaves what its lanes cannot hold, so the pairs settled are counted, not assumed.
    var after = 0
    for index in range(pairs):
        after += Int(settled[unsafe_offset=index])
    return after - before


comptime DEAL_PAIRS_PER_WORKER = 32_768
"""Minimum pairs per worker in `dealt` before spawning threads."""
comptime REVERSAL_PAIRS_PER_WORKER = 2_048
"""Minimum pairs per worker for parallel sequence/prefix reversal passes."""
comptime FIRST_DIST_U8_GROUPS_PER_WORKER = 64
"""Minimum groups per worker for narrow 8-bit distance passes in `lane_stage`."""
comptime FIRST_DIST_I16_GROUPS_PER_WORKER = 24
"""Minimum groups per worker for 16-bit distance passes in `lane_stage`."""
comptime FIRST_END_GROUPS_PER_WORKER = 8
"""Minimum groups per worker for free-end located passes in `lane_stage`."""
comptime RETRY_DIST_U8_GROUPS_PER_WORKER = 32
"""Minimum retry groups per worker for 8-bit distance retries in `lane_stage`."""
comptime RETRY_OTHER_GROUPS_PER_WORKER = 8
"""Minimum retry groups per worker for 16-bit or free-end retries in `lane_stage`."""
comptime FIRST_ALN_GROUPS_PER_WORKER = 16
"""Minimum groups per worker in `lane_alignment_stage`."""
comptime RETRY_ALN_GROUPS_PER_WORKER = 16
"""Minimum retry groups per worker in `lane_alignment_stage`."""


def _dealt_measure[
    R: Texts, Q: Texts, value: DType
](
    pairs: Int,
    stretches: Int,
    references: R,
    queries: Q,
    costs: LaneCosts,
    settled: MutPointer[Bool, _],
    covering: Band,
    whole: Bool,
    cap: Int,
    end_ptr: MutPointer[Int, _],
) -> Tuple[Int, Int, Int]:
    """Computes each held pair's end diagonal into `end_ptr`, returning `(lowest, highest, total_held)`."""
    var extremes = List[Int](length=3 * stretches, fill=0)
    var extreme_ptr = extremes.unsafe_ptr()

    def measure(
        stretch: Int,
    ) {
        imm references,
        imm queries,
        imm costs,
        imm pairs,
        imm stretches,
        imm end_ptr,
        imm extreme_ptr,
        imm settled,
        imm covering,
        imm whole,
        imm cap,
    }:
        """Stretch `stretch`'s end diagonals, and its lowest and highest."""
        var lowest = 0
        var highest = 0
        var held_count = 0
        for index in range(pairs * stretch // stretches, pairs * (stretch + 1) // stretches):
            var rows = references.length(index)
            var columns = queries.length(index)
            # Cap length where sparse wavefronts beat row-by-row SIMD DP; 16-bit lanes also require worst-case
            # costs to stay below `HELD`.
            var held = max(rows, columns) <= cap and (value == DType.uint8 or costs.fits(rows, columns))
            if whole:
                held = held and rows > 0 and columns > 0 and covering.covers(columns, rows)
            if not settled[unsafe_offset=index] and held:
                var end = columns - rows
                end_ptr[unsafe_offset=index] = end
                lowest = min(lowest, end)
                highest = max(highest, end)
                held_count += 1
            else:
                end_ptr[unsafe_offset=index] = UNHELD_END
        extreme_ptr[unsafe_offset=3 * stretch] = lowest
        extreme_ptr[unsafe_offset=3 * stretch + 1] = highest
        extreme_ptr[unsafe_offset=3 * stretch + 2] = held_count

    if stretches == 1:
        measure(0)
    else:
        spread(measure, stretches, stretches)
    var lowest = 0
    var highest = 0
    var total_held = 0
    for stretch in range(stretches):
        lowest = min(lowest, extremes[3 * stretch])
        highest = max(highest, extremes[3 * stretch + 1])
        total_held += extremes[3 * stretch + 2]
    return (lowest, highest, total_held)


def _dealt_scatter(pairs: Int, stretches: Int, end_ptr: ImmPointer[Int, _], lowest: Int, highest: Int) -> List[Int]:
    """Stable counting sort of held pairs by end diagonal in `[lowest, highest]`."""
    var span = highest - lowest + 1
    var starts = List[Int](length=stretches * span, fill=0)
    var start_ptr = starts.unsafe_ptr()

    def count(stretch: Int) {imm pairs, imm stretches, imm end_ptr, imm start_ptr, imm span, imm lowest}:
        """Stretch `stretch`'s count of each end diagonal."""
        var counts = start_ptr.unsafe_offset(stretch * span)
        for index in range(pairs * stretch // stretches, pairs * (stretch + 1) // stretches):
            var end = end_ptr[unsafe_offset=index]
            if end != UNHELD_END:
                counts[unsafe_offset=end - lowest] += 1

    if stretches == 1:
        count(0)
    else:
        spread(count, stretches, stretches)
    var placed = 0
    for diagonal in range(span):
        for stretch in range(stretches):
            var counted = starts[stretch * span + diagonal]
            starts[stretch * span + diagonal] = placed
            placed += counted
    var order = List[Int](capacity=max(placed, 1))
    order.resize(unsafe_uninit_length=placed)
    var order_ptr = order.unsafe_ptr()

    def place(stretch: Int) {imm pairs, imm stretches, imm end_ptr, imm start_ptr, imm span, imm lowest, imm order_ptr}:
        """Stretch `stretch`'s pairs at their places."""
        var next = start_ptr.unsafe_offset(stretch * span)
        for index in range(pairs * stretch // stretches, pairs * (stretch + 1) // stretches):
            var end = end_ptr[unsafe_offset=index]
            if end != UNHELD_END:
                var diagonal = end - lowest
                order_ptr[unsafe_offset=next[unsafe_offset=diagonal]] = index
                next[unsafe_offset=diagonal] += 1

    if stretches == 1:
        place(0)
    else:
        spread(place, stretches, stretches)
    return order^


def dealt[
    R: Texts, Q: Texts, value: DType
](
    pairs: Int,
    references: R,
    queries: Q,
    costs: LaneCosts,
    workers: Int,
    settled: MutPointer[Bool, _],
    covering: Band,
    whole: Bool,
    max_length: Int = MAX_DISTANCE_LANE_LENGTH,
) -> List[Int]:
    """The pairs `settled` does not mark that lanes of `value` hold, dealt by their end diagonal, columns
    less rows, the batch's order within one; with `whole`, only those both of whose sequences hold a
    letter and whose every diagonal `covering` holds."""
    var stretches = max(min(short_workers(workers), pairs // DEAL_PAIRS_PER_WORKER), 1)
    # Each pair's end diagonal, or `UNHELD_END` for a pair the lanes do not take.
    var ends = List[Int](capacity=pairs)
    ends.resize(unsafe_uninit_length=pairs)
    var cap = min(max_length, Int(Int16.max))
    var lowest, highest, total_held = _dealt_measure[R, Q, value](
        pairs, stretches, references, queries, costs, settled, covering, whole, cap, ends.unsafe_ptr()
    )
    if total_held == 0:
        return List[Int]()
    return _dealt_scatter(pairs, stretches, ends.unsafe_ptr().as_imm(), lowest, highest)


@always_inline
def _initial_stop[value: DType](max_cost: Int) -> Int:
    """The cost at which a lane stops: a byte's 255, or 16 bits' `max_cost + 1` when `max_cost` fits."""
    return far_of[value]() if value == DType.uint8 or max_cost >= far_of[value]() - 1 else max_cost + 1


@always_inline
def _lane_share(mut taken: Atomic[Int64], groups: Int, workers: Int) -> Tuple[Int, Int]:
    """Bounded balanced chunk for uniform lane sweeps: avoids large guided tail chunks stalling on
    slower cores while keeping atomic contention low."""
    if workers <= 1:
        var start = Int(taken.fetch_add(Int64(groups)))
        return (start, min(start + groups, groups))
    var chunk = min(max(groups // (workers * 8), 1), 16)
    var start = Int(taken.fetch_add(Int64(chunk)))
    return (start, min(start + chunk, groups))


@always_inline
def _clamp_band(low: Int, high: Int, band: Band) -> Tuple[Int, Int]:
    """Clamps diagonal bounds `low ..= high` to `band`."""
    return (max(low, band.low), min(high, band.high))


def _retry_buckets(workers: Int) -> List[List[List[Int]]]:
    """Allocates one empty retry-bucket table per worker for the first pass."""
    var all_retries = List[List[List[Int]]](capacity=workers)
    for _ in range(workers):
        all_retries.append(List[List[Int]]())
    return all_retries^


@always_inline
def _fill_retry_group[
    value: DType
](mut members: List[Int], retry_ptr: ImmPointer[Int, _], group: Int, unproven: Int) -> Tuple[Int, Int]:
    """Loads retry group `group`'s pair indices into `members` and returns the union diagonal span."""
    comptime WIDTH = lanes_of[value]()
    members.clear()
    var low = 0
    var high = 0
    for slot in range(group * WIDTH, min(unproven, (group + 1) * WIDTH)):
        members.append(retry_ptr[unsafe_offset=4 * slot])
        low = min(low, retry_ptr[unsafe_offset=4 * slot + 2])
        high = max(high, retry_ptr[unsafe_offset=4 * slot + 3])
    return (low, high)


def widest_first(all_retries: List[List[List[Int]]], workers: Int) -> List[Int]:
    """Every worker's unproven pairs, four numbers a pair (see `proof`), gathered widest band bucket first:
    `proof` already files each retry by the bit-length of its band width, so descending bucket order keeps
    similar widths together and launches the heaviest groups first in O(n) without sorting."""
    var total = 0
    for worker in range(workers):
        var max_b = min(len(all_retries[worker]), BUCKETS)
        for bucket in range(max_b):
            total += len(all_retries[worker][bucket])
    if total == 0:
        return List[Int]()
    var retries = List[Int](capacity=total)
    for bucket in range(BUCKETS - 1, -1, -1):
        for worker in range(workers):
            if len(all_retries[worker]) > bucket:
                retries.extend(Span(all_retries[worker][bucket]))
    return retries^


@always_inline
def _distance_first_group[
    R: Texts, Q: Texts, value: DType, located: Bool
](
    mut space: LaneSpace[value],
    references: R,
    queries: Q,
    costs: LaneCosts,
    band: Band,
    max_cost: Int,
    mode: Mode,
    group: Int,
    placed: Int,
    order_ptr: ImmPointer[Int, _],
    costs_out: MutPointer[Optional[Int], _],
    settled: MutPointer[Bool, _],
    ends_out: MutPointer[Int, _],
):
    """Sweeps one first-pass distance group and settles every pair its narrow band proves."""
    comptime WIDTH = lanes_of[value]()
    space.members.clear()
    var low = 0
    var high = 0
    for slot in range(group * WIDTH, min(placed, (group + 1) * WIDTH)):
        var index = order_ptr[unsafe_offset=slot]
        space.members.append(index)
        var rows = references.length(index)
        var columns = queries.length(index)
        var end = columns - rows
        var ends = LaneEnds.of(mode, rows, columns)
        low = min(low, min(ends.start_low(), ends.end_low(end)) - 1)
        high = max(high, max(ends.start_high(), ends.end_high(end)) + 1)
    comptime if ABLATE_CERTIFIED:
        # The ablation: every lane's whole matrix, which proves itself.
        for lane in range(len(space.members)):
            low = min(low, -references.length(space.members[lane]))
            high = max(high, queries.length(space.members[lane]))
    low, high = _clamp_band(low, high, band)
    # A band holding none of the group's diagonals leaves its pairs to their own searches.
    if low > high:
        return
    var found = band_costs(references, queries, space, low, high, costs, False, 0, mode)
    var check_sentinels = space.group_has_sentinel
    for lane in range(len(space.members)):
        var index = space.members[lane]
        if check_sentinels and pair_has_sentinel(references, queries, index):
            continue
        var cost = Int(found[lane])
        var rows = references.length(index)
        var columns = queries.length(index)
        var verdict = proof[value, located](
            index,
            cost,
            rows,
            columns,
            low,
            high,
            band,
            costs,
            max_cost,
            space.retries,
            LaneEnds.of(mode, rows, columns),
        )
        if verdict == PROVEN or verdict == REFUSED:
            var kept = verdict == PROVEN and cost <= max_cost
            costs_out[unsafe_offset=index] = Optional[Int](cost) if kept else None
            settled[unsafe_offset=index] = True
            comptime if located:
                ends_out[unsafe_offset=index] = Int(space.found_diagonals[lane])


@always_inline
def _distance_retry_group[
    R: Texts, Q: Texts, value: DType, located: Bool
](
    mut space: LaneSpace[value],
    references: R,
    queries: Q,
    costs: LaneCosts,
    band: Band,
    max_cost: Int,
    mode: Mode,
    group: Int,
    unproven: Int,
    retry_ptr: ImmPointer[Int, _],
    costs_out: MutPointer[Optional[Int], _],
    settled: MutPointer[Bool, _],
    ends_out: MutPointer[Int, _],
):
    """Sweeps one retry distance group over its proven wider band and settles every pair in it."""
    comptime WIDTH = lanes_of[value]()
    var low, high = _fill_retry_group[value](space.members, retry_ptr, group, unproven)
    # Within the band as the first pass is: the diagonal the group started from may lie outside it.
    low, high = _clamp_band(low, high, band)
    var found = band_costs(references, queries, space, low, high, costs, False, 0, mode)
    var check_sentinels = space.group_has_sentinel
    for lane in range(len(space.members)):
        var index = space.members[lane]
        if check_sentinels and pair_has_sentinel(references, queries, index):
            continue
        var slot = group * WIDTH + lane
        # A path as cheap as the first band's cost the first band found already; one cheaper is under 255,
        # so no byte saturates on it. Located, the band holds the first one, every optimal path with it.
        var cost = min(Int(found[lane]), retry_ptr[unsafe_offset=4 * slot + 1])
        costs_out[unsafe_offset=index] = Optional[Int](cost) if cost <= max_cost else None
        settled[unsafe_offset=index] = True
        comptime if located:
            ends_out[unsafe_offset=index] = Int(space.found_diagonals[lane])


def _run_distance_first_pass[
    R: Texts, Q: Texts, value: DType, located: Bool
](
    references: R,
    queries: Q,
    costs: LaneCosts,
    band: Band,
    max_cost: Int,
    mode: Mode,
    placed: Int,
    order_ptr: ImmPointer[Int, _],
    workers: Int,
    costs_out: MutPointer[Optional[Int], _],
    settled: MutPointer[Bool, _],
    ends_out: MutPointer[Int, _],
    lowest_end: Bool,
) -> List[Int]:
    """Runs the first narrow-band distance pass across workers and returns gathered retry tuples."""
    comptime WIDTH = lanes_of[value]()
    var groups = ceildiv(placed, WIDTH)
    var taken = Atomic[Int64](0)
    comptime FIRST_GROUPS_PER_WORKER = FIRST_END_GROUPS_PER_WORKER if located else (
        FIRST_DIST_U8_GROUPS_PER_WORKER if value == DType.uint8 else FIRST_DIST_I16_GROUPS_PER_WORKER
    )
    var first_workers = max(min(short_workers(workers), groups // FIRST_GROUPS_PER_WORKER), 1)
    var all_retries = _retry_buckets(first_workers)
    var retry_slots = all_retries.unsafe_ptr()

    def first_pass(
        worker: Int,
    ) {
        mut taken,
        imm references,
        imm queries,
        imm costs,
        imm band,
        imm max_cost,
        imm mode,
        imm groups,
        imm first_workers,
        imm placed,
        imm order_ptr,
        imm costs_out,
        imm settled,
        imm retry_slots,
        imm ends_out,
        imm lowest_end,
    }:
        """Takes groups until none is left, settling every pair its band proves."""
        var space = LaneSpace[value]()
        space.lowest_end = lowest_end
        space.stop = _initial_stop[value](max_cost)
        while True:
            var share = _lane_share(taken, groups, first_workers)
            if share[0] >= groups:
                swap(retry_slots[unsafe_offset=worker], space.retries)
                return
            for group in range(share[0], share[1]):
                _distance_first_group[R, Q, value, located](
                    space,
                    references,
                    queries,
                    costs,
                    band,
                    max_cost,
                    mode,
                    group,
                    placed,
                    order_ptr,
                    costs_out,
                    settled,
                    ends_out,
                )

    if first_workers == 1:
        first_pass(0)
    else:
        spread(first_pass, first_workers, first_workers)
    return widest_first(all_retries, first_workers)


def _run_distance_second_pass[
    R: Texts, Q: Texts, value: DType, located: Bool
](
    references: R,
    queries: Q,
    costs: LaneCosts,
    band: Band,
    max_cost: Int,
    mode: Mode,
    retries: List[Int],
    workers: Int,
    costs_out: MutPointer[Optional[Int], _],
    settled: MutPointer[Bool, _],
    ends_out: MutPointer[Int, _],
    lowest_end: Bool,
):
    """Runs the wide-band retry distance pass across workers."""
    comptime WIDTH = lanes_of[value]()
    var unproven = len(retries) // 4
    var retry_ptr = retries.unsafe_ptr().as_imm()
    var retry_groups = ceildiv(unproven, WIDTH)
    var retaken = Atomic[Int64](0)
    comptime RETRY_GROUPS_PER_WORKER = RETRY_DIST_U8_GROUPS_PER_WORKER if (
        value == DType.uint8 and not located
    ) else RETRY_OTHER_GROUPS_PER_WORKER
    var second_workers = max(min(short_workers(workers), retry_groups // RETRY_GROUPS_PER_WORKER), 1)

    def second_pass(
        worker: Int,
    ) {
        mut retaken,
        imm band,
        imm references,
        imm queries,
        imm costs,
        imm max_cost,
        imm mode,
        imm retry_groups,
        imm second_workers,
        imm unproven,
        imm retry_ptr,
        imm costs_out,
        imm settled,
        imm ends_out,
        imm lowest_end,
    }:
        """Takes groups of unproven pairs until none is left, settling each."""
        var space = LaneSpace[value]()
        space.lowest_end = lowest_end
        space.stop = _initial_stop[value](max_cost)
        while True:
            var share = _lane_share(retaken, retry_groups, second_workers)
            if share[0] >= retry_groups:
                return
            for group in range(share[0], share[1]):
                _distance_retry_group[R, Q, value, located](
                    space,
                    references,
                    queries,
                    costs,
                    band,
                    max_cost,
                    mode,
                    group,
                    unproven,
                    retry_ptr,
                    costs_out,
                    settled,
                    ends_out,
                )

    if second_workers == 1:
        second_pass(0)
    else:
        spread(second_pass, second_workers, second_workers)


def lane_stage[
    R: Texts, Q: Texts, value: DType, located: Bool = False
](
    pairs: Int,
    references: R,
    queries: Q,
    costs: LaneCosts,
    reference_band: Band,
    max_cost: Int,
    workers: Int,
    costs_out: MutPointer[Optional[Int], _],
    settled: MutPointer[Bool, _],
    mode: Mode,
    ends_out: MutPointer[Int, _],
    lowest_end: Bool = True,
    max_length: Int = MAX_DISTANCE_LANE_LENGTH,
):
    """`lane_distances` in lanes of `value`: every pair `settled` does not mark and the lanes hold settled,
    a pair whose byte saturates left. With `located`, as `lane_ends` needs, each pair's band proves its
    cost only when no path off it costs as little, so every optimal path lies inside, and the diagonal of
    the cell its alignment ends on goes to `ends_out`: of those at its least cost, the lowest, or with
    `lowest_end` off the highest.

    The band is the library's, its diagonals the reference's position less the query's; the lanes run
    the reference down the rows, their diagonals the query's position less the reference's, so they
    take it mirrored."""
    if pairs == 0:
        return
    var band = Band(-reference_band.high, -reference_band.low)
    var free = not mode.is_global()
    var order = dealt[R, Q, value](pairs, references, queries, costs, workers, settled, Band(), free, max_length)
    var placed = len(order)
    if placed == 0:
        return
    var retries = _run_distance_first_pass[R, Q, value, located](
        references,
        queries,
        costs,
        band,
        max_cost,
        mode,
        placed,
        order.unsafe_ptr().as_imm(),
        workers,
        costs_out,
        settled,
        ends_out,
        lowest_end,
    )
    if len(retries) < 4:
        return
    _run_distance_second_pass[R, Q, value, located](
        references, queries, costs, band, max_cost, mode, retries, workers, costs_out, settled, ends_out, lowest_end
    )


comptime BUCKETS = 24
"""The widths of second-pass bands a worker files apart, by their bit length: up to 2^23 diagonals."""


comptime PROVEN = 0
"""`proof`'s verdict: the cost found is the pair's, or, past the cap, shows the pair past it."""
comptime REFUSED = 1
"""`proof`'s verdict: no alignment of the pair lies inside the band."""
comptime UNHELD = 2
"""`proof`'s verdict: a byte saturated, the pair left for 16 bits."""
comptime FILED = 3
"""`proof`'s verdict: filed for a wider band."""


@always_inline
def proof[
    value: DType, strict: Bool
](
    index: Int,
    found: Int,
    rows: Int,
    columns: Int,
    low: Int,
    high: Int,
    band: Band,
    costs: LaneCosts,
    max_cost: Int,
    mut retries: List[List[Int]],
    ends: LaneEnds = LaneEnds(0, 0, 0, 0),
) -> Int:
    """Whether the cost `found` on diagonals `low ..= high` settles pair `index`, of `rows` reference letters
    and `columns` query letters and the free letters `ends`: proven when no path off them could beat it,
    or one past the cap could not come under it; else the pair is filed, its cost and the band a cheaper
    path needs, by that band's width. With `strict`, as an alignment needs, no path off them may even
    match it: the tie rule's path, an optimal one, then lies inside. A path cannot leave the matrix, nor
    the band. A cost at FAR may be any from there up, or none inside the band: such a pair is left, by a
    byte's lanes for 16 bits, by 16 bits' for the pair's own search. 16 bits reach FAR only where a band
    rules out the path `LaneCosts.fits` bounds a pair's cost by."""
    if found >= far_of[value]():
        return UNHELD
    var end = columns - rows
    if max(ends.start_low(), band.low) > min(ends.start_high(), band.high) or max(ends.end_low(end), band.low) > min(
        ends.end_high(end), band.high
    ):
        # Every start or every end lies outside the band: no alignment inside it.
        return REFUSED
    var top = min(band.high, columns)
    var bottom = max(band.low, -rows)
    var beyond_high = costs.off_band(high + 1, end, ends) if high < top else Int.max
    var beyond_low = costs.off_band(low - 1, end, ends) if low > bottom else Int.max
    var off = min(beyond_high, beyond_low)
    var beaten = found < off if strict else found <= off
    if beaten or off > max_cost:
        # The least cost, or, its band's past the cap as is every path off it, past the cap.
        return PROVEN
    # Every diagonal a path cheaper than the target could visit, within the band and the matrix: a path
    # dearer than the cap need not be found, only shown past it.
    var target = min(found, max_cost) + 1 if strict else (found if found <= max_cost else max_cost + 1)
    var wide_high = high
    while wide_high < top and costs.off_band(wide_high + 1, end, ends) < target:
        wide_high += 1
    var wide_low = low
    while wide_low > bottom and costs.off_band(wide_low - 1, end, ends) < target:
        wide_low -= 1
    var width_bits = 64 - Int(count_leading_zeros(UInt64(wide_high - wide_low)))
    ref bucket = retries[min(width_bits, BUCKETS - 1)]
    bucket.append(index)
    bucket.append(found)
    bucket.append(wide_low)
    bucket.append(wide_high)
    return FILED


@fieldwise_init
struct Walk(Movable):
    """One lane's traceback as it goes up the band a stretch of rows at a time (see `walked`): the cell it
    stands at, the layer it is in, and the moves so far, right to left from its corner."""

    var lane: Int
    var index: Int
    """The pair's place in the batch."""
    var cost: Int
    var row: Int
    var column: Int
    var layer: Int
    var moves: List[UInt8]


def walked[value: DType](space: LaneSpace[value], mut walk: Walk, start: Int, low: Int, high: Int):
    """Takes `walk` up through the flags `band_flags` kept over rows `start + 1` on, until it stands on row
    `start`, or ends on the first row or column: at each cell the source its flag names, a gap layer's run
    until it opens. A path on the first row or column has one way left, a gap along it."""
    comptime WIDTH = lanes_of[value]()
    var span = high - low + 1
    var flags = space.flags.unsafe_ptr().unsafe_bitcast[UInt8]().unsafe_offset(walk.lane)
    var row = walk.row
    var column = walk.column
    var layer = walk.layer
    var out = walk.moves.unsafe_ptr()
    var written = len(walk.moves)
    # The cell's flag, `WIDTH` bytes apart: a row up is a span less a diagonal, a column left a diagonal.
    var cell = ((row - start - 1) * span + column - row - low) * WIDTH
    while row > start and column > 0:
        var flag = flags[unsafe_offset=cell]
        if layer == ALIGNED:
            layer = Int(flag & SOURCE_MASK)
            if layer == ALIGNED:
                out[unsafe_offset=written] = UInt8(ALIGNED)
                written += 1
                row -= 1
                column -= 1
                cell -= span * WIDTH
            continue
        var extended = flag & extended_bit(layer) != 0
        if layer % 2 == 1:
            # A deletion: a reference letter alone, down a row.
            out[unsafe_offset=written] = UInt8(FIRST_GAP)
            row -= 1
            cell -= (span - 1) * WIDTH
        else:
            out[unsafe_offset=written] = UInt8(SECOND_GAP)
            column -= 1
            cell -= WIDTH
        written += 1
        if not extended:
            layer = ALIGNED
    if row == 0 or column == 0:
        for _ in range(row):
            out[unsafe_offset=written] = UInt8(FIRST_GAP)
            written += 1
        for _ in range(column):
            out[unsafe_offset=written] = UInt8(SECOND_GAP)
            written += 1
        row = 0
        column = 0
    walk.moves.resize(unsafe_uninit_length=written)
    walk.row = row
    walk.column = column
    walk.layer = layer


def _walk_ksw2[value: DType](space: LaneSpace[value], mut walk: Walk, start: Int, low: Int, high: Int):
    """Takes `walk` up through KSW2 flags `band_flags[value, True]` kept over rows `start + 1` on, following
    `ksw_ties._step_back`'s exact state machine."""
    comptime WIDTH = lanes_of[value]()
    var span = high - low + 1
    var flags = space.flags.unsafe_ptr().unsafe_bitcast[UInt8]().unsafe_offset(walk.lane)
    var row = walk.row
    var column = walk.column
    var layer = walk.layer
    var out = walk.moves.unsafe_ptr()
    var written = len(walk.moves)
    var cell = ((row - start - 1) * span + column - row - low) * WIDTH
    while row > start and column > 0:
        var flag = flags[unsafe_offset=cell]
        if layer == ALIGNED:
            layer = Int(flag & SOURCE_MASK)
        elif (flag & extended_bit(layer)) == 0:
            layer = ALIGNED
        if layer == ALIGNED:
            layer = Int(flag & SOURCE_MASK)
        if layer == ALIGNED:
            out[unsafe_offset=written] = UInt8(ALIGNED)
            row -= 1
            column -= 1
            cell -= span * WIDTH
        elif layer == FIRST_GAP or layer == SECOND_PIECE_DELETION:
            out[unsafe_offset=written] = UInt8(FIRST_GAP)
            row -= 1
            cell -= (span - 1) * WIDTH
        else:
            out[unsafe_offset=written] = UInt8(SECOND_GAP)
            column -= 1
            cell -= WIDTH
        written += 1
    if row == 0 or column == 0:
        for _ in range(row):
            out[unsafe_offset=written] = UInt8(FIRST_GAP)
            written += 1
        for _ in range(column):
            out[unsafe_offset=written] = UInt8(SECOND_GAP)
            written += 1
        row = 0
        column = 0
    walk.moves.resize(unsafe_uninit_length=written)
    walk.row = row
    walk.column = column
    walk.layer = layer


@always_inline
def stretch_rows[value: DType](rows: Int, pieces: Int) -> Int:
    """The rows between the ones a traceback keeps (see `band_costs`' `every`): the square root of a kept
    row's bytes a cell over its flag's, which keeps the least memory, the kept rows and one stretch's
    flags weighing the same."""
    var kept = (1 + pieces) * size_of[value]()
    var every = 1
    while every * every < kept * rows:
        every += 1
    return every


def walk_of[T: Texts](lane: Int, index: Int, cost: Int, references: T, queries: T) -> Walk:
    """A walk for pair `index` in lane `lane`, at its corner, with room for its moves."""
    var rows = references.length(index)
    var columns = queries.length(index)
    return Walk(lane, index, cost, rows, columns, ALIGNED, List[UInt8](capacity=rows + columns))


def traced_bytes[value: DType](rows: Int, span: Int, every: Int, pieces: Int) -> Int:
    """The memory a group's traceback takes over `rows` rows of a band `span` diagonals wide, a row kept
    every `every`: those rows of every layer, and one stretch's flags."""
    comptime WIDTH = lanes_of[value]()
    var kept = (rows // every + 1) * (span + 1) * (1 + pieces) * size_of[value]() * WIDTH
    return kept + every * span * WIDTH


def _trace_walks[
    value: DType, ksw2: Bool = False
](mut space: LaneSpace[value], mut walks: List[Walk], low: Int, high: Int, costs: LaneCosts):
    """Walks each active lane up through stretch-by-stretch recomputed band flags."""
    var every = space.every
    var start = ((space.rows - 1) // every) * every
    while start >= 0:
        var needed = False
        for slot in range(len(walks)):
            needed = needed or walks[slot].row > start
        if needed:
            band_flags[value, ksw2](space, low, high, costs, start, min(start + every, space.rows))
            for slot in range(len(walks)):
                if walks[slot].row > start:
                    comptime if ksw2:
                        _walk_ksw2[value](space, walks[slot], start, low, high)
                    else:
                        walked[value](space, walks[slot], start, low, high)
        start -= every


def traced_group[
    T: Texts, value: DType, ksw2: Bool = False
](
    mut space: LaneSpace[value],
    mut walks: List[Walk],
    low: Int,
    high: Int,
    costs: LaneCosts,
    references: T,
    queries: T,
    left: Bool,
    costs_out: MutPointer[Optional[Int], _],
    moves_out: MutPointer[List[UInt8], _],
    settled: MutPointer[Bool, _],
):
    """Traces each of `walks`, the lanes of the group `band_costs` just swept with its kept rows, a stretch
    of rows at a time from the last: each stretch's flags swept again from the row kept above it, and
    every walk standing in it taken up through it. Each pair is then settled with its cost and its path's
    moves, right to left; with `left`, traced over both sequences reversed, turned around."""
    _trace_walks[value, ksw2](space, walks, low, high, costs)
    for slot in range(len(walks)):
        ref walk = walks[slot]
        if left:
            # Traced over both sequences reversed, from the origin on: turned right to left.
            reverse_bytes(walk.moves.unsafe_ptr(), len(walk.moves))
        var moves = List[UInt8]()
        swap(moves, walk.moves)
        moves_out[unsafe_offset=walk.index] = moves^
        costs_out[unsafe_offset=walk.index] = Optional[Int](walk.cost)
        settled[unsafe_offset=walk.index] = True


def lane_alignments[
    T: Texts
](
    pairs: Int,
    references: T,
    queries: T,
    costs: LaneCosts,
    reference_band: Band,
    max_cost: Int,
    left: Bool,
    workers: Int,
    budget: Int,
    costs_out: MutPointer[Optional[Int], _],
    moves_out: MutPointer[List[UInt8], _],
    settled: MutPointer[Bool, _],
    ksw2: Bool = False,
) -> Int:
    """`lane_distances` for alignments: every pair `settled` does not mark that a byte's lanes hold, its
    global cost within `reference_band` into `costs_out` and its path's moves, right to left as
    `gap_affine.solve` appends them, into `moves_out`, None past `max_cost` or with no path inside the
    band, and `settled` set. The path is the one `Ties` picks, `Ties.LEFT` with `left`: the rule run over
    both sequences reversed, which takes only pairs the band leaves whole. A group whose traceback would
    pass `budget` bytes is left to the caller, as is a pair with an empty side.

    Bytes alone, 64 pairs a register under AVX-512: a pair whose cost a byte cannot hold is left too. In
    16 bits, half as many lanes sweep the wide band such a pair's proof needs, which on the Skylake-X
    took as long as the searches on 1 kbp reads at 10%, and twice as long on NEON's eight lanes."""
    var g = costs.gcd_scale()
    var run_costs = costs.scaled(g) if g > 1 else costs
    var run_max = _scaled_max_cost(max_cost, g) if g > 1 else max_cost
    var snap = _snapshot_settled(pairs, settled.as_imm()) if g > 1 else List[Bool]()
    var before = 0
    for index in range(pairs):
        before += Int(settled[unsafe_offset=index])
    var lane_costs = _ksw2_ordered_costs(run_costs) if ksw2 else run_costs
    var sweep_left = False if ksw2 else left
    if lane_costs.fits_bytes() and (not ksw2 or _ksw2_max_opening(lane_costs) < far_of[DType.uint8]()):
        lane_alignment_stage[T, DType.uint8](
            pairs,
            references,
            queries,
            lane_costs,
            reference_band,
            run_max,
            sweep_left,
            workers,
            budget,
            costs_out,
            moves_out,
            settled,
            ksw2,
        )
    if g > 1:
        _unscale_newly_settled(pairs, g, snap, costs_out, settled)
    var after = 0
    for index in range(pairs):
        after += Int(settled[unsafe_offset=index])
    return after - before


@always_inline
def _align_first_group[
    T: Texts, value: DType
](
    mut space: LaneSpace[value],
    mut walks: List[Walk],
    references: T,
    queries: T,
    costs: LaneCosts,
    band: Band,
    max_cost: Int,
    left: Bool,
    budget: Int,
    group: Int,
    placed: Int,
    order_ptr: ImmPointer[Int, _],
    costs_out: MutPointer[Optional[Int], _],
    moves_out: MutPointer[List[UInt8], _],
    settled: MutPointer[Bool, _],
    ksw2: Bool = False,
):
    """Sweeps and traces one first-pass alignment group."""
    comptime WIDTH = lanes_of[value]()
    space.members.clear()
    var low = 0
    var high = 0
    var rows = 0
    for slot in range(group * WIDTH, min(placed, (group + 1) * WIDTH)):
        var index = order_ptr[unsafe_offset=slot]
        space.members.append(index)
        var end = queries.length(index) - references.length(index)
        low = min(low, min(0, end) - 1)
        high = max(high, max(0, end) + 1)
        rows = max(rows, references.length(index))
    low, high = _clamp_band(low, high, band)
    # A band holding none of the group's diagonals leaves its pairs to their own searches, which find no
    # alignment inside it.
    if low > high:
        return
    var every = stretch_rows[value](rows, costs.pieces)
    if traced_bytes[value](rows, high - low + 1, every, costs.pieces) > budget:
        return
    var found = band_costs[T, T, value](references, queries, space, low, high, costs, left, every)
    var check_sentinels = space.group_has_sentinel
    var ksw2_limit = far_of[value]() - _ksw2_max_opening(costs)
    walks.clear()
    for lane in range(len(space.members)):
        var index = space.members[lane]
        if check_sentinels and pair_has_sentinel(references, queries, index):
            continue
        var cost = Int(found[lane])
        var verdict = proof[value, True](
            index,
            cost,
            references.length(index),
            queries.length(index),
            low,
            high,
            band,
            costs,
            max_cost,
            space.retries,
        )
        if verdict == PROVEN and cost <= max_cost:
            if not ksw2 or cost < ksw2_limit:
                walks.append(walk_of(lane, index, cost, references, queries))
        elif verdict == PROVEN or verdict == REFUSED:
            costs_out[unsafe_offset=index] = None
            settled[unsafe_offset=index] = True
    if len(walks) > 0:
        if ksw2:
            traced_group[T, value, True](
                space, walks, low, high, costs, references, queries, left, costs_out, moves_out, settled
            )
        else:
            traced_group[T, value, False](
                space, walks, low, high, costs, references, queries, left, costs_out, moves_out, settled
            )


@always_inline
def _align_retry_group[
    T: Texts, value: DType
](
    mut space: LaneSpace[value],
    mut walks: List[Walk],
    references: T,
    queries: T,
    costs: LaneCosts,
    max_cost: Int,
    left: Bool,
    budget: Int,
    group: Int,
    unproven: Int,
    retry_ptr: ImmPointer[Int, _],
    costs_out: MutPointer[Optional[Int], _],
    moves_out: MutPointer[List[UInt8], _],
    settled: MutPointer[Bool, _],
    ksw2: Bool = False,
):
    """Sweeps and traces one retry alignment group over its proven wider band."""
    var low, high = _fill_retry_group[value](space.members, retry_ptr, group, unproven)
    var rows = 0
    for index in space.members:
        rows = max(rows, references.length(index))
    var every = stretch_rows[value](rows, costs.pieces)
    if traced_bytes[value](rows, high - low + 1, every, costs.pieces) > budget:
        return
    var found = band_costs[T, T, value](references, queries, space, low, high, costs, left, every)
    var check_sentinels = space.group_has_sentinel
    var ksw2_limit = far_of[value]() - _ksw2_max_opening(costs)
    walks.clear()
    for lane in range(len(space.members)):
        # The band holds the first one, so its cost is no dearer, and under a byte's 255.
        var index = space.members[lane]
        if check_sentinels and pair_has_sentinel(references, queries, index):
            continue
        var cost = Int(found[lane])
        if cost <= max_cost:
            if not ksw2 or cost < ksw2_limit:
                walks.append(walk_of(lane, index, cost, references, queries))
        else:
            costs_out[unsafe_offset=index] = None
            settled[unsafe_offset=index] = True
    if len(walks) > 0:
        if ksw2:
            traced_group[T, value, True](
                space, walks, low, high, costs, references, queries, left, costs_out, moves_out, settled
            )
        else:
            traced_group[T, value, False](
                space, walks, low, high, costs, references, queries, left, costs_out, moves_out, settled
            )


def _run_align_first_pass[
    T: Texts, value: DType
](
    references: T,
    queries: T,
    costs: LaneCosts,
    band: Band,
    max_cost: Int,
    left: Bool,
    budget: Int,
    placed: Int,
    order_ptr: ImmPointer[Int, _],
    workers: Int,
    costs_out: MutPointer[Optional[Int], _],
    moves_out: MutPointer[List[UInt8], _],
    settled: MutPointer[Bool, _],
    ksw2: Bool = False,
) -> List[Int]:
    """Runs the first narrow-band alignment pass across workers and returns gathered retry tuples."""
    comptime WIDTH = lanes_of[value]()
    var groups = ceildiv(placed, WIDTH)
    var taken = Atomic[Int64](0)
    var first_workers = max(min(short_workers(workers), groups // FIRST_ALN_GROUPS_PER_WORKER), 1)
    var all_retries = _retry_buckets(first_workers)
    var retry_slots = all_retries.unsafe_ptr()

    def first_pass(
        worker: Int,
    ) {
        mut taken,
        imm references,
        imm queries,
        imm costs,
        imm band,
        imm max_cost,
        imm left,
        imm budget,
        imm groups,
        imm first_workers,
        imm placed,
        imm order_ptr,
        imm costs_out,
        imm settled,
        imm retry_slots,
        imm moves_out,
        imm ksw2,
    }:
        """Takes groups until none is left, settling and tracing every pair its band proves."""
        var space = LaneSpace[value]()
        space.stop = _initial_stop[value](max_cost)
        var walks = List[Walk]()
        while True:
            var share = _lane_share(taken, groups, first_workers)
            if share[0] >= groups:
                swap(retry_slots[unsafe_offset=worker], space.retries)
                return
            for group in range(share[0], share[1]):
                _align_first_group[T, value](
                    space,
                    walks,
                    references,
                    queries,
                    costs,
                    band,
                    max_cost,
                    left,
                    budget,
                    group,
                    placed,
                    order_ptr,
                    costs_out,
                    moves_out,
                    settled,
                    ksw2,
                )

    if first_workers == 1:
        first_pass(0)
    else:
        spread(first_pass, first_workers, first_workers)
    return widest_first(all_retries, first_workers)


def _run_align_second_pass[
    T: Texts, value: DType
](
    references: T,
    queries: T,
    costs: LaneCosts,
    max_cost: Int,
    left: Bool,
    budget: Int,
    retries: List[Int],
    workers: Int,
    costs_out: MutPointer[Optional[Int], _],
    moves_out: MutPointer[List[UInt8], _],
    settled: MutPointer[Bool, _],
    ksw2: Bool = False,
):
    """Runs the wide-band retry alignment pass across workers."""
    comptime WIDTH = lanes_of[value]()
    var unproven = len(retries) // 4
    var retry_ptr = retries.unsafe_ptr().as_imm()
    var retry_groups = ceildiv(unproven, WIDTH)
    var retaken = Atomic[Int64](0)
    var second_workers = max(min(short_workers(workers), retry_groups // RETRY_ALN_GROUPS_PER_WORKER), 1)

    def second_pass(
        worker: Int,
    ) {
        mut retaken,
        imm references,
        imm queries,
        imm costs,
        imm max_cost,
        imm left,
        imm budget,
        imm costs_out,
        imm settled,
        imm retry_groups,
        imm second_workers,
        imm unproven,
        imm retry_ptr,
        imm moves_out,
        imm ksw2,
    }:
        """Takes groups of unproven pairs until none is left, settling and tracing each."""
        var space = LaneSpace[value]()
        space.stop = _initial_stop[value](max_cost)
        var walks = List[Walk]()
        while True:
            var share = _lane_share(retaken, retry_groups, second_workers)
            if share[0] >= retry_groups:
                return
            for group in range(share[0], share[1]):
                _align_retry_group[T, value](
                    space,
                    walks,
                    references,
                    queries,
                    costs,
                    max_cost,
                    left,
                    budget,
                    group,
                    unproven,
                    retry_ptr,
                    costs_out,
                    moves_out,
                    settled,
                    ksw2,
                )

    if second_workers == 1:
        second_pass(0)
    else:
        spread(second_pass, second_workers, second_workers)


def lane_alignment_stage[
    T: Texts, value: DType
](
    pairs: Int,
    references: T,
    queries: T,
    costs: LaneCosts,
    reference_band: Band,
    max_cost: Int,
    left: Bool,
    workers: Int,
    budget: Int,
    costs_out: MutPointer[Optional[Int], _],
    moves_out: MutPointer[List[UInt8], _],
    settled: MutPointer[Bool, _],
    ksw2: Bool = False,
):
    """`lane_alignments` in lanes of `value`, as `lane_stage` runs `lane_distances`'s, each band's flags
    kept and every pair it proves traced before the next group takes them; a band proves a pair only when
    no path off it costs as little (see `proof`)."""
    if pairs == 0:
        return
    # The lanes' diagonals are the query's position less the reference's; reversed, a band leaving the
    # pair whole leaves it whole again.
    var sweep_left = False if ksw2 else left
    var lane_band = Band(-reference_band.high, -reference_band.low)
    var band = Band() if sweep_left else lane_band
    var order = dealt[T, T, value](
        pairs,
        references,
        queries,
        costs,
        workers,
        settled,
        lane_band if sweep_left else Band(),
        True,
        MAX_ALIGNMENT_LANE_LENGTH,
    )
    var placed = len(order)
    if placed == 0:
        return
    var lane_costs = _ksw2_ordered_costs(costs) if ksw2 else costs
    if ksw2 and _ksw2_max_opening(lane_costs) >= far_of[value]():
        return
    var retries = _run_align_first_pass[T, value](
        references,
        queries,
        lane_costs,
        band,
        max_cost,
        sweep_left,
        budget,
        placed,
        order.unsafe_ptr().as_imm(),
        workers,
        costs_out,
        moves_out,
        settled,
        ksw2,
    )
    if len(retries) < 4:
        return
    _run_align_second_pass[T, value](
        references,
        queries,
        lane_costs,
        max_cost,
        sweep_left,
        budget,
        retries,
        workers,
        costs_out,
        moves_out,
        settled,
        ksw2,
    )


def lane_ends[
    T: Texts
](
    pairs: Int,
    references: T,
    queries: T,
    costs: LaneCosts,
    max_cost: Int,
    workers: Int,
    costs_out: MutPointer[Optional[Int], _],
    ends_out: MutPointer[Int, _],
    settled: MutPointer[Bool, _],
    mode: Mode,
    lowest_end: Bool,
):
    """`lane_distances` with `mode`'s free ends and no band, each pair's cost proven only where every optimal
    path lies in its band, and the diagonal of the cell its alignment ends on into `ends_out`: of those at
    its least cost, the lowest, or with `lowest_end` off the highest. A pair with an empty side is left."""
    if costs.fits_bytes():
        lane_stage[T, T, DType.uint8, True](
            pairs,
            references,
            queries,
            costs,
            Band(),
            max_cost,
            workers,
            costs_out,
            settled,
            mode,
            ends_out,
            lowest_end,
            MAX_ALIGNMENT_LANE_LENGTH,
        )
        var any_unsettled = False
        for index in range(pairs):
            if not settled[unsafe_offset=index]:
                any_unsettled = True
                break
        if not any_unsettled:
            return
    lane_stage[T, T, DType.int16, True](
        pairs,
        references,
        queries,
        costs,
        Band(),
        max_cost,
        workers,
        costs_out,
        settled,
        mode,
        ends_out,
        lowest_end,
        MAX_ALIGNMENT_LANE_LENGTH,
    )


@fieldwise_init
struct FramedSpans(Movable):
    """What `framed_spans` finds in the rule's frame: each pair's cost, its span, rows then columns, and
    whether the lanes found the span whole."""

    var found: List[Optional[Int]]
    var spans: List[Int]
    var spanning: List[Bool]


def _record_frame_ends[
    F: Texts
](
    pairs: Int,
    firsts: F,
    seconds: F,
    reached: List[Bool],
    found: List[Optional[Int]],
    ends: List[Int],
    starts_free: Bool,
    mut spans: List[Int],
    mut spanning: List[Bool],
    mut backed: List[Bool],
    mut first_starts: List[Int],
    mut second_starts: List[Int],
    costs_out: MutPointer[Optional[Int], _],
    settled: MutPointer[Bool, _],
) -> Bool:
    """Records frame endpoints and settles pairs past `max_cost`, building prefix sums for reversed back
    prefixes when `starts_free`. Returns whether any pair needs the back pass."""
    var any_unbacked = False
    var first_total = 0
    var second_total = 0
    for index in range(pairs):
        if starts_free:
            first_starts[index] = first_total
            second_starts[index] = second_total
        if not reached[index]:
            continue
        if not found[index]:
            costs_out[unsafe_offset=index] = None
            settled[unsafe_offset=index] = True
            continue
        var rows = firsts.length(index)
        var columns = seconds.length(index)
        var diagonal = ends[index]
        var end_row = rows if diagonal <= columns - rows else columns - diagonal
        var end_column = rows + diagonal if diagonal <= columns - rows else columns
        if end_row == 0 or end_column == 0:
            continue
        spanning[index] = True
        spans[4 * index + 1] = end_row
        spans[4 * index + 3] = end_column
        if starts_free:
            backed[index] = False
            first_total += end_row
            second_total += end_column
            any_unbacked = True
    if starts_free:
        first_starts[pairs] = first_total
        second_starts[pairs] = second_total
    return any_unbacked


def _apply_back_ends(
    pairs: Int,
    found: List[Optional[Int]],
    back_found: List[Optional[Int]],
    back_ends: List[Int],
    backed: List[Bool],
    mut spans: List[Int],
    mut spanning: List[Bool],
):
    """Converts back-pass diagonals into start indices for pairs whose back cost matched the forward cost."""
    for index in range(pairs):
        if not spanning[index]:
            continue
        spanning[index] = False
        if not backed[index] or not back_found[index] or back_found[index].value() != found[index].value():
            continue
        var rows = spans[4 * index + 1]
        var columns = spans[4 * index + 3]
        var diagonal = back_ends[index]
        var back_row = rows if diagonal <= columns - rows else columns - diagonal
        var back_column = rows + diagonal if diagonal <= columns - rows else columns
        spans[4 * index] = rows - back_row
        spans[4 * index + 2] = columns - back_column
        spanning[index] = True


def framed_spans[
    F: Texts
](
    pairs: Int,
    firsts: F,
    seconds: F,
    costs: LaneCosts,
    frame_mode: Mode,
    max_cost: Int,
    workers: Int,
    costs_out: MutPointer[Optional[Int], _],
    settled: MutPointer[Bool, _],
) -> FramedSpans:
    """Each pair's span by the rule in its frame, `firsts` and `seconds` as the frame reads them (see
    `lane_free_alignments`): the end by `lane_ends` from the starts, then the start back from it. A pair
    past `max_cost` is settled here, None."""
    # The end: its cost and its diagonal, the lowest at that cost.
    var found = List[Optional[Int]](length=pairs, fill=None)
    var ends = List[Int](length=pairs, fill=0)
    var reached = List[Bool](length=pairs, fill=False)
    lane_ends(
        pairs,
        firsts,
        seconds,
        costs,
        max_cost,
        workers,
        found.unsafe_ptr(),
        ends.unsafe_ptr(),
        reached.unsafe_ptr(),
        frame_mode,
        True,
    )
    # Each pair's span in the frame: rows `0`, then `1`, columns `2` and `3`.
    var spans = List[Int](length=4 * pairs, fill=0)
    var spanning = List[Bool](length=pairs, fill=False)
    var starts_free = frame_mode.reference_start > 0 or frame_mode.query_start > 0
    var backed = List[Bool](length=pairs if starts_free else 0, fill=True)
    var first_starts = List[Int](length=pairs + 1 if starts_free else 0, fill=0)
    var second_starts = List[Int](length=pairs + 1 if starts_free else 0, fill=0)
    var any_unbacked = _record_frame_ends(
        pairs,
        firsts,
        seconds,
        reached,
        found,
        ends,
        starts_free,
        spans,
        spanning,
        backed,
        first_starts,
        second_starts,
        costs_out,
        settled,
    )
    # The start, back from the end over its reversed prefixes, the frame's free starts their free ends: of
    # the cells an optimal alignment leaves from, the one on the lowest diagonal in the frame, the highest
    # here.
    if any_unbacked:
        var back_mode = Mode(
            Mode.ENDS, 0, frame_mode.reference_start, 0, frame_mode.query_start, 0, frame_mode.anchor, -1, -1
        )
        var back_found = List[Optional[Int]](length=pairs, fill=None)
        var back_ends = List[Int](length=pairs, fill=0)
        var packed = _pack_reversed_pair(pairs, firsts, seconds, first_starts^, second_starts^, workers)
        lane_ends(
            pairs,
            packed.firsts.texts(),
            packed.seconds.texts(),
            costs,
            max_cost,
            workers,
            back_found.unsafe_ptr(),
            back_ends.unsafe_ptr(),
            backed.unsafe_ptr(),
            back_mode,
            False,
        )
        _ = packed^
        _apply_back_ends(pairs, found, back_found, back_ends, backed, spans, spanning)
    return FramedSpans(found^, spans^, spanning^)


def _prepare_frame_spans[
    T: Texts
](pairs: Int, references: T, queries: T, right: Bool, mut framed: FramedSpans, mut span_settled: List[Bool],):
    """Maps framed spans back to unreversed batch coordinates and clears `span_settled` for them."""
    ref spans = framed.spans
    for index in range(pairs):
        if not framed.spanning[index]:
            continue
        var rows = references.length(index)
        var columns = queries.length(index)
        var row_start = rows - spans[4 * index + 1] if right else spans[4 * index]
        var row_end = rows - spans[4 * index] if right else spans[4 * index + 1]
        var column_start = columns - spans[4 * index + 3] if right else spans[4 * index + 2]
        var column_end = columns - spans[4 * index + 2] if right else spans[4 * index + 3]
        spans[4 * index] = row_start
        spans[4 * index + 1] = row_end
        spans[4 * index + 2] = column_start
        spans[4 * index + 3] = column_end
        span_settled[index] = False


def _commit_free_alignments(
    pairs: Int,
    framed: FramedSpans,
    span_settled: List[Bool],
    span_costs: List[Optional[Int]],
    costs_out: MutPointer[Optional[Int], _],
    spans_out: MutPointer[Int, _],
    settled: MutPointer[Bool, _],
):
    """Commits global span alignments whose costs match the framed costs."""
    for index in range(pairs):
        if not framed.spanning[index] or not span_settled[index] or not span_costs[index]:
            continue
        if span_costs[index].value() != framed.found[index].value():
            continue
        costs_out[unsafe_offset=index] = span_costs[index]
        comptime for field in range(4):
            spans_out[unsafe_offset=4 * index + field] = framed.spans[4 * index + field]
        settled[unsafe_offset=index] = True


def _framed_free_spans[
    T: Texts
](
    pairs: Int,
    references: T,
    queries: T,
    costs: LaneCosts,
    mode: Mode,
    max_cost: Int,
    find_right: Bool,
    workers: Int,
    costs_out: MutPointer[Optional[Int], _],
    settled: MutPointer[Bool, _],
) -> FramedSpans:
    """Runs `framed_spans` directly or over reversed packed sequences when `find_right` is True."""
    if not find_right:
        return framed_spans(pairs, references, queries, costs, mode, max_cost, workers, costs_out, settled)
    # The rule's frame: both sequences reversed, the free letters swapped end for end.
    var frame_mode = Mode(
        Mode.ENDS,
        mode.reference_end,
        mode.reference_start,
        mode.query_end,
        mode.query_start,
        0,
        mode.anchor,
        -1,
        -1,
    )
    var ref_starts = List[Int](length=pairs + 1, fill=0)
    var query_starts = List[Int](length=pairs + 1, fill=0)
    var ref_total = 0
    var query_total = 0
    for index in range(pairs):
        ref_starts[index] = ref_total
        query_starts[index] = query_total
        ref_total += references.length(index)
        query_total += queries.length(index)
    ref_starts[pairs] = ref_total
    query_starts[pairs] = query_total
    var packed = _pack_reversed_pair(pairs, references, queries, ref_starts^, query_starts^, workers)
    var framed = framed_spans(
        pairs,
        packed.firsts.texts(),
        packed.seconds.texts(),
        costs,
        frame_mode,
        max_cost,
        workers,
        costs_out,
        settled,
    )
    _ = packed^
    return framed^


def lane_free_alignments[
    T: Texts
](
    pairs: Int,
    references: T,
    queries: T,
    costs: LaneCosts,
    mode: Mode,
    max_cost: Int,
    right: Bool,
    workers: Int,
    budget: Int,
    costs_out: MutPointer[Optional[Int], _],
    moves_out: MutPointer[List[UInt8], _],
    spans_out: MutPointer[Int, _],
    settled: MutPointer[Bool, _],
    ksw2: Bool = False,
):
    """Every pair's alignment with `mode`'s free ends, no band, in lanes, as `gap_affine.free_ends_alignment`
    finds it one pair at a time: its cost into `costs_out`, None past `max_cost`; the span it aligns into
    `spans_out`, four numbers a pair, the reference's first letter and the one past its last, then the
    query's; and the moves of the global alignment of that span, right to left, into `moves_out`; and
    `settled` set. A pair the lanes do not settle at every step is left to the caller.

    The span is the rule's (see `Ties`), run over both sequences reversed with `right`: the end on the
    lowest of the lanes' diagonals, query less reference, an optimal alignment reaches, found by `lane_ends`
    from the starts; then the start on the lowest such diagonal too, of those an optimal alignment ending
    there leaves, by `lane_ends` again, back from that end over its reversed prefixes; then the span's own
    global alignment by `lane_alignments`, the tie rule the other way round with `right`, at the same
    cost. A pair whose end lies on the first row or column, a path running along it, is left."""
    if pairs == 0:
        return
    var g = costs.gcd_scale()
    var run_costs = costs.scaled(g) if g > 1 else costs
    var run_max = _scaled_max_cost(max_cost, g) if g > 1 else max_cost
    var snap = _snapshot_settled(pairs, settled.as_imm())
    var frame_settled = snap.copy()
    var frame_costs = List[Optional[Int]](length=pairs, fill=None)
    var find_right = right and not ksw2
    var framed = _framed_free_spans(
        pairs,
        references,
        queries,
        run_costs,
        mode,
        run_max,
        find_right,
        workers,
        frame_costs.unsafe_ptr(),
        frame_settled.unsafe_ptr(),
    )
    for index in range(pairs):
        if snap[index]:
            framed.spanning[index] = False
        elif frame_settled[index] and not frame_costs[index]:
            costs_out[unsafe_offset=index] = None
            settled[unsafe_offset=index] = True

    # The span's global alignment, at the same cost, the tie rule its own way, sliced in place without copying.
    var span_settled = List[Bool](length=pairs, fill=True)
    _prepare_frame_spans(pairs, references, queries, find_right, framed, span_settled)
    var span_costs = List[Optional[Int]](length=pairs, fill=None)
    var span_view = framed.spans.unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin]()
    _ = lane_alignments(
        pairs,
        SlicedTexts[T](references, span_view, 0),
        SlicedTexts[T](queries, span_view, 2),
        run_costs,
        Band(),
        run_max,
        not find_right,
        workers,
        budget,
        span_costs.unsafe_ptr(),
        moves_out,
        span_settled.unsafe_ptr(),
        ksw2,
    )
    _commit_free_alignments(pairs, framed, span_settled, span_costs, costs_out, spans_out, settled)
    if g > 1:
        _unscale_newly_settled(pairs, g, snap, costs_out, settled)


def _reuse_walk[
    T: Texts
](mut pool: List[List[UInt8]], slot: Int, lane: Int, index: Int, cost: Int, references: T, queries: T) -> Walk:
    """Reuses `pool[slot]` as a `Walk`'s move buffer, growing the pool or buffer only when needed."""
    while len(pool) <= slot:
        pool.append(List[UInt8]())
    var rows = references.length(index)
    var columns = queries.length(index)
    var needed = rows + columns
    var moves = List[UInt8]()
    swap(moves, pool[slot])
    moves.clear()
    if moves.capacity() < needed:
        moves.reserve(needed)
    return Walk(lane, index, cost, rows, columns, ALIGNED, moves^)


@always_inline
def _fits_unsplit_budget(
    cost: Int, first_len: Int, second_len: Int, scale: Int, limit: Int, out_scale: Int = 1
) -> Bool:
    """True when the wavefront search would not split this pair under `limit`."""
    var units = (cost * out_scale) // scale
    return 2 * (units + 1) * (first_len + second_len + 1) <= limit


def _traced_spelled_group[
    T: Texts, value: DType, ksw2: Bool = False
](
    mut space: LaneSpace[value],
    mut walks: List[Walk],
    low: Int,
    high: Int,
    costs: LaneCosts,
    references: T,
    queries: T,
    left: Bool,
    scale: Int,
    limit: Int,
    eqx: Bool,
    alignments_out: MutPointer[Optional[Alignment], _],
    settled: MutPointer[Bool, _],
    spans: Optional[ImmPointer[Int, ImmUntrackedOrigin]] = None,
    out_scale: Int = 1,
):
    """Traces `walks` and spells each CIGAR directly into `alignments_out` using `space.cigar_buf`,
    returning every move buffer to `space.walk_moves` with zero per-pair heap move-list allocation."""
    _trace_walks[value, ksw2](space, walks, low, high, costs)
    for slot in range(len(walks)):
        ref walk = walks[slot]
        var first_len = references.length(walk.index)
        var second_len = queries.length(walk.index)
        if _fits_unsplit_budget(walk.cost, first_len, second_len, scale, limit, out_scale):
            if not left:
                # Swept forward (right-to-left traceback): reverse once to left-to-right.
                reverse_bytes(walk.moves.unsafe_ptr(), len(walk.moves))
            var first_span = Span(unsafe_ptr=references.letters(walk.index), length=first_len) if eqx else ImmSpan[
                UInt8, ImmUntrackedOrigin
            ](unsafe_ptr=references.letters(walk.index), length=0)
            var second_span = Span(unsafe_ptr=queries.letters(walk.index), length=second_len) if eqx else ImmSpan[
                UInt8, ImmUntrackedOrigin
            ](unsafe_ptr=queries.letters(walk.index), length=0)
            var cigar = ordered_moves_into_buf(
                first_span, second_span, walk.moves.unsafe_ptr(), len(walk.moves), eqx, space.cigar_buf
            )
            var first_start = 0
            var first_end = first_len
            var second_start = 0
            var second_end = second_len
            if spans:
                var sp = spans.value().unsafe_offset(4 * walk.index)
                first_start = sp[unsafe_offset=0]
                first_end = sp[unsafe_offset=1]
                second_start = sp[unsafe_offset=2]
                second_end = sp[unsafe_offset=3]
            var out_cost = walk.cost * out_scale
            alignments_out[unsafe_offset=walk.index] = Optional(
                Alignment(out_cost, -out_cost, cigar^, first_start, first_end, second_start, second_end)
            )
            settled[unsafe_offset=walk.index] = True
        var recycled = List[UInt8]()
        swap(recycled, walk.moves)
        swap(recycled, space.walk_moves[slot])


@always_inline
def _dispatch_traced_spelled[
    T: Texts, value: DType
](
    mut space: LaneSpace[value],
    mut walks: List[Walk],
    low: Int,
    high: Int,
    costs: LaneCosts,
    references: T,
    queries: T,
    left: Bool,
    scale: Int,
    limit: Int,
    eqx: Bool,
    alignments_out: MutPointer[Optional[Alignment], _],
    settled: MutPointer[Bool, _],
    ksw2: Bool,
    spans: Optional[ImmPointer[Int, ImmUntrackedOrigin]],
    out_scale: Int,
):
    """Dispatches `_traced_spelled_group` specialized on `ksw2`."""
    if ksw2:
        _traced_spelled_group[T, value, True](
            space,
            walks,
            low,
            high,
            costs,
            references,
            queries,
            left,
            scale,
            limit,
            eqx,
            alignments_out,
            settled,
            spans,
            out_scale,
        )
    else:
        _traced_spelled_group[T, value, False](
            space,
            walks,
            low,
            high,
            costs,
            references,
            queries,
            left,
            scale,
            limit,
            eqx,
            alignments_out,
            settled,
            spans,
            out_scale,
        )


@always_inline
def _queue_spelled_walk[
    T: Texts, value: DType
](
    mut space: LaneSpace[value],
    mut walks: List[Walk],
    lane: Int,
    index: Int,
    cost: Int,
    references: T,
    queries: T,
    scale: Int,
    limit: Int,
    ksw2: Bool,
    ksw2_limit: Int,
    expected_costs: Optional[ImmPointer[Optional[Int], ImmUntrackedOrigin]],
    out_scale: Int,
):
    """Appends a reusable walk for `index` if it passes KSW2, free-end cost, and split-budget guards."""
    if ksw2 and cost >= ksw2_limit:
        return
    if expected_costs:
        var expected = expected_costs.value()[unsafe_offset=index]
        if not expected or expected.value() != cost:
            return
    var first_len = references.length(index)
    var second_len = queries.length(index)
    if not _fits_unsplit_budget(cost, first_len, second_len, scale, limit, out_scale):
        return
    var slot = len(walks)
    walks.append(_reuse_walk(space.walk_moves, slot, lane, index, cost, references, queries))


@always_inline
def _spelled_first_group[
    T: Texts, value: DType
](
    mut space: LaneSpace[value],
    mut walks: List[Walk],
    references: T,
    queries: T,
    costs: LaneCosts,
    band: Band,
    max_cost: Int,
    left: Bool,
    budget: Int,
    scale: Int,
    limit: Int,
    eqx: Bool,
    group: Int,
    placed: Int,
    order_ptr: ImmPointer[Int, _],
    alignments_out: MutPointer[Optional[Alignment], _],
    settled: MutPointer[Bool, _],
    ksw2: Bool,
    spans: Optional[ImmPointer[Int, ImmUntrackedOrigin]],
    expected_costs: Optional[ImmPointer[Optional[Int], ImmUntrackedOrigin]],
    out_scale: Int,
):
    """Sweeps, traces, and spells one first-pass fused alignment group."""
    comptime WIDTH = lanes_of[value]()
    space.members.clear()
    var low = 0
    var high = 0
    var rows = 0
    for slot in range(group * WIDTH, min(placed, (group + 1) * WIDTH)):
        var index = order_ptr[unsafe_offset=slot]
        space.members.append(index)
        var end = queries.length(index) - references.length(index)
        low = min(low, min(0, end) - 1)
        high = max(high, max(0, end) + 1)
        rows = max(rows, references.length(index))
    low, high = _clamp_band(low, high, band)
    if low > high:
        return
    var every = stretch_rows[value](rows, costs.pieces)
    if traced_bytes[value](rows, high - low + 1, every, costs.pieces) > budget:
        return
    var found = band_costs[T, T, value](references, queries, space, low, high, costs, left, every)
    var check_sentinels = space.group_has_sentinel
    var ksw2_limit = far_of[value]() - _ksw2_max_opening(costs)
    walks.clear()
    for lane in range(len(space.members)):
        var index = space.members[lane]
        if check_sentinels and pair_has_sentinel(references, queries, index):
            continue
        var cost = Int(found[lane])
        var verdict = proof[value, True](
            index,
            cost,
            references.length(index),
            queries.length(index),
            low,
            high,
            band,
            costs,
            max_cost,
            space.retries,
        )
        if verdict == PROVEN and cost <= max_cost:
            _queue_spelled_walk(
                space,
                walks,
                lane,
                index,
                cost,
                references,
                queries,
                scale,
                limit,
                ksw2,
                ksw2_limit,
                expected_costs,
                out_scale,
            )
        elif not expected_costs and (verdict == PROVEN or verdict == REFUSED):
            alignments_out[unsafe_offset=index] = None
            settled[unsafe_offset=index] = True
    if len(walks) > 0:
        _dispatch_traced_spelled[T, value](
            space,
            walks,
            low,
            high,
            costs,
            references,
            queries,
            left,
            scale,
            limit,
            eqx,
            alignments_out,
            settled,
            ksw2,
            spans,
            out_scale,
        )


@always_inline
def _spelled_retry_group[
    T: Texts, value: DType
](
    mut space: LaneSpace[value],
    mut walks: List[Walk],
    references: T,
    queries: T,
    costs: LaneCosts,
    max_cost: Int,
    left: Bool,
    budget: Int,
    scale: Int,
    limit: Int,
    eqx: Bool,
    group: Int,
    unproven: Int,
    retry_ptr: ImmPointer[Int, _],
    alignments_out: MutPointer[Optional[Alignment], _],
    settled: MutPointer[Bool, _],
    ksw2: Bool,
    spans: Optional[ImmPointer[Int, ImmUntrackedOrigin]],
    expected_costs: Optional[ImmPointer[Optional[Int], ImmUntrackedOrigin]],
    out_scale: Int,
):
    """Sweeps, traces, and spells one wide-band retry fused alignment group."""
    var low, high = _fill_retry_group[value](space.members, retry_ptr, group, unproven)
    var rows = 0
    for index in space.members:
        rows = max(rows, references.length(index))
    var every = stretch_rows[value](rows, costs.pieces)
    if traced_bytes[value](rows, high - low + 1, every, costs.pieces) > budget:
        return
    var found = band_costs[T, T, value](references, queries, space, low, high, costs, left, every)
    var check_sentinels = space.group_has_sentinel
    var ksw2_limit = far_of[value]() - _ksw2_max_opening(costs)
    walks.clear()
    for lane in range(len(space.members)):
        var index = space.members[lane]
        if check_sentinels and pair_has_sentinel(references, queries, index):
            continue
        var cost = Int(found[lane])
        if cost <= max_cost:
            _queue_spelled_walk(
                space,
                walks,
                lane,
                index,
                cost,
                references,
                queries,
                scale,
                limit,
                ksw2,
                ksw2_limit,
                expected_costs,
                out_scale,
            )
        elif not expected_costs:
            alignments_out[unsafe_offset=index] = None
            settled[unsafe_offset=index] = True
    if len(walks) > 0:
        _dispatch_traced_spelled[T, value](
            space,
            walks,
            low,
            high,
            costs,
            references,
            queries,
            left,
            scale,
            limit,
            eqx,
            alignments_out,
            settled,
            ksw2,
            spans,
            out_scale,
        )


def _run_spelled_first_pass[
    T: Texts, value: DType
](
    references: T,
    queries: T,
    costs: LaneCosts,
    band: Band,
    max_cost: Int,
    left: Bool,
    budget: Int,
    scale: Int,
    limit: Int,
    eqx: Bool,
    placed: Int,
    order_ptr: ImmPointer[Int, _],
    workers: Int,
    alignments_out: MutPointer[Optional[Alignment], _],
    settled: MutPointer[Bool, _],
    ksw2: Bool,
    spans: Optional[ImmPointer[Int, ImmUntrackedOrigin]],
    expected_costs: Optional[ImmPointer[Optional[Int], ImmUntrackedOrigin]],
    out_scale: Int,
) -> List[Int]:
    """Runs the first narrow-band fused alignment pass across workers and returns gathered retry tuples."""
    comptime WIDTH = lanes_of[value]()
    var groups = ceildiv(placed, WIDTH)
    var taken = Atomic[Int64](0)
    var first_workers = max(min(short_workers(workers), groups // FIRST_ALN_GROUPS_PER_WORKER), 1)
    var all_retries = _retry_buckets(first_workers)
    var retry_slots = all_retries.unsafe_ptr()

    def first_pass(
        worker: Int,
    ) {
        mut taken,
        imm references,
        imm queries,
        imm costs,
        imm band,
        imm max_cost,
        imm left,
        imm budget,
        imm scale,
        imm limit,
        imm eqx,
        imm groups,
        imm first_workers,
        imm placed,
        imm order_ptr,
        imm alignments_out,
        imm settled,
        imm retry_slots,
        imm ksw2,
        imm spans,
        imm expected_costs,
        imm out_scale,
    }:
        var space = LaneSpace[value]()
        space.stop = _initial_stop[value](max_cost)
        var walks = List[Walk]()
        while True:
            var share = _lane_share(taken, groups, first_workers)
            if share[0] >= groups:
                swap(retry_slots[unsafe_offset=worker], space.retries)
                return
            for group in range(share[0], share[1]):
                _spelled_first_group[T, value](
                    space,
                    walks,
                    references,
                    queries,
                    costs,
                    band,
                    max_cost,
                    left,
                    budget,
                    scale,
                    limit,
                    eqx,
                    group,
                    placed,
                    order_ptr,
                    alignments_out,
                    settled,
                    ksw2,
                    spans,
                    expected_costs,
                    out_scale,
                )

    if first_workers == 1:
        first_pass(0)
    else:
        spread(first_pass, first_workers, first_workers)
    return widest_first(all_retries, first_workers)


def _run_spelled_second_pass[
    T: Texts, value: DType
](
    references: T,
    queries: T,
    costs: LaneCosts,
    max_cost: Int,
    left: Bool,
    budget: Int,
    scale: Int,
    limit: Int,
    eqx: Bool,
    retries: List[Int],
    workers: Int,
    alignments_out: MutPointer[Optional[Alignment], _],
    settled: MutPointer[Bool, _],
    ksw2: Bool,
    spans: Optional[ImmPointer[Int, ImmUntrackedOrigin]],
    expected_costs: Optional[ImmPointer[Optional[Int], ImmUntrackedOrigin]],
    out_scale: Int,
):
    """Runs the wide-band retry fused alignment pass across workers."""
    comptime WIDTH = lanes_of[value]()
    var unproven = len(retries) // 4
    var retry_ptr = retries.unsafe_ptr().as_imm()
    var retry_groups = ceildiv(unproven, WIDTH)
    var retaken = Atomic[Int64](0)
    var second_workers = max(min(short_workers(workers), retry_groups // RETRY_ALN_GROUPS_PER_WORKER), 1)

    def second_pass(
        worker: Int,
    ) {
        mut retaken,
        imm references,
        imm queries,
        imm costs,
        imm max_cost,
        imm left,
        imm budget,
        imm scale,
        imm limit,
        imm eqx,
        imm retry_groups,
        imm second_workers,
        imm unproven,
        imm retry_ptr,
        imm alignments_out,
        imm settled,
        imm ksw2,
        imm spans,
        imm expected_costs,
        imm out_scale,
    }:
        var space = LaneSpace[value]()
        space.stop = _initial_stop[value](max_cost)
        var walks = List[Walk]()
        while True:
            var share = _lane_share(retaken, retry_groups, second_workers)
            if share[0] >= retry_groups:
                return
            for group in range(share[0], share[1]):
                _spelled_retry_group[T, value](
                    space,
                    walks,
                    references,
                    queries,
                    costs,
                    max_cost,
                    left,
                    budget,
                    scale,
                    limit,
                    eqx,
                    group,
                    unproven,
                    retry_ptr,
                    alignments_out,
                    settled,
                    ksw2,
                    spans,
                    expected_costs,
                    out_scale,
                )

    if second_workers == 1:
        second_pass(0)
    else:
        spread(second_pass, second_workers, second_workers)


def _lane_spelled_alignment_stage[
    T: Texts, value: DType
](
    pairs: Int,
    references: T,
    queries: T,
    costs: LaneCosts,
    reference_band: Band,
    max_cost: Int,
    left: Bool,
    workers: Int,
    budget: Int,
    scale: Int,
    limit: Int,
    eqx: Bool,
    alignments_out: MutPointer[Optional[Alignment], _],
    settled: MutPointer[Bool, _],
    ksw2: Bool,
    spans: Optional[ImmPointer[Int, ImmUntrackedOrigin]],
    expected_costs: Optional[ImmPointer[Optional[Int], ImmUntrackedOrigin]],
    out_scale: Int = 1,
):
    """Fused `lane_alignment_stage` spelling CIGARs directly into `alignments_out` inside workers."""
    if pairs == 0:
        return
    var sweep_left = False if ksw2 else left
    var lane_band = Band(-reference_band.high, -reference_band.low)
    var band = Band() if sweep_left else lane_band
    var order = dealt[T, T, value](
        pairs,
        references,
        queries,
        costs,
        workers,
        settled,
        lane_band if sweep_left else Band(),
        True,
        MAX_ALIGNMENT_LANE_LENGTH,
    )
    var placed = len(order)
    if placed == 0:
        return
    var lane_costs = _ksw2_ordered_costs(costs) if ksw2 else costs
    if ksw2 and _ksw2_max_opening(lane_costs) >= far_of[value]():
        return
    var retries = _run_spelled_first_pass[T, value](
        references,
        queries,
        lane_costs,
        band,
        max_cost,
        sweep_left,
        budget,
        scale,
        limit,
        eqx,
        placed,
        order.unsafe_ptr().as_imm(),
        workers,
        alignments_out,
        settled,
        ksw2,
        spans,
        expected_costs,
        out_scale,
    )
    if len(retries) < 4:
        return
    _run_spelled_second_pass[T, value](
        references,
        queries,
        lane_costs,
        max_cost,
        sweep_left,
        budget,
        scale,
        limit,
        eqx,
        retries,
        workers,
        alignments_out,
        settled,
        ksw2,
        spans,
        expected_costs,
        out_scale,
    )


def lane_spelled_alignments[
    T: Texts
](
    pairs: Int,
    references: T,
    queries: T,
    costs: LaneCosts,
    reference_band: Band,
    max_cost: Int,
    left: Bool,
    workers: Int,
    budget: Int,
    scale: Int,
    limit: Int,
    eqx: Bool,
    alignments_out: MutPointer[Optional[Alignment], _],
    settled: MutPointer[Bool, _],
    ksw2: Bool = False,
    spans: Optional[ImmPointer[Int, ImmUntrackedOrigin]] = None,
) -> Int:
    """Global lane alignments with fused zero-alloc in-worker CIGAR spelling directly into `alignments_out`.
    Returns the number of pairs newly settled."""
    var before = 0
    for index in range(pairs):
        before += Int(settled[unsafe_offset=index])
    var g = costs.gcd_scale()
    var run_costs = costs.scaled(g) if g > 1 else costs
    var run_max = _scaled_max_cost(max_cost, g) if g > 1 else max_cost
    var lane_costs = _ksw2_ordered_costs(run_costs) if ksw2 else run_costs
    var sweep_left = False if ksw2 else left
    if lane_costs.fits_bytes() and (not ksw2 or _ksw2_max_opening(lane_costs) < far_of[DType.uint8]()):
        _lane_spelled_alignment_stage[T, DType.uint8](
            pairs,
            references,
            queries,
            lane_costs,
            reference_band,
            run_max,
            sweep_left,
            workers,
            budget,
            scale,
            limit,
            eqx,
            alignments_out,
            settled,
            ksw2,
            spans,
            None,
            g,
        )
    var after = 0
    for index in range(pairs):
        after += Int(settled[unsafe_offset=index])
    return after - before


def lane_spelled_free_alignments[
    T: Texts
](
    pairs: Int,
    references: T,
    queries: T,
    costs: LaneCosts,
    mode: Mode,
    max_cost: Int,
    right: Bool,
    workers: Int,
    budget: Int,
    scale: Int,
    limit: Int,
    eqx: Bool,
    alignments_out: MutPointer[Optional[Alignment], _],
    settled: MutPointer[Bool, _],
    ksw2: Bool = False,
) -> Int:
    """Free-ends lane alignments with fused zero-alloc in-worker CIGAR spelling directly into `alignments_out`.
    Returns the number of pairs newly settled."""
    if pairs == 0:
        return 0
    var before = 0
    var frame_settled = List[Bool](length=pairs, fill=False)
    for index in range(pairs):
        var done = settled[unsafe_offset=index]
        frame_settled[index] = done
        before += Int(done)
    var frame_costs = List[Optional[Int]](length=pairs, fill=None)
    var g = costs.gcd_scale()
    var run_costs = costs.scaled(g) if g > 1 else costs
    var run_max = _scaled_max_cost(max_cost, g) if g > 1 else max_cost
    var find_right = right and not ksw2
    var framed = _framed_free_spans(
        pairs,
        references,
        queries,
        run_costs,
        mode,
        run_max,
        find_right,
        workers,
        frame_costs.unsafe_ptr(),
        frame_settled.unsafe_ptr(),
    )
    for index in range(pairs):
        if settled[unsafe_offset=index]:
            framed.spanning[index] = False
        elif frame_settled[index] and not frame_costs[index]:
            alignments_out[unsafe_offset=index] = None
            settled[unsafe_offset=index] = True
    var span_settled = List[Bool](length=pairs, fill=True)
    _prepare_frame_spans(pairs, references, queries, find_right, framed, span_settled)
    var span_view = framed.spans.unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin]()
    var expected_view = framed.found.unsafe_ptr().unsafe_mut_cast[False]().unsafe_origin_cast[ImmUntrackedOrigin]()
    var lane_costs = _ksw2_ordered_costs(run_costs) if ksw2 else run_costs
    var sweep_left = False if ksw2 else not find_right
    if lane_costs.fits_bytes() and (not ksw2 or _ksw2_max_opening(lane_costs) < far_of[DType.uint8]()):
        _lane_spelled_alignment_stage[SlicedTexts[T], DType.uint8](
            pairs,
            SlicedTexts[T](references, span_view, 0),
            SlicedTexts[T](queries, span_view, 2),
            lane_costs,
            Band(),
            run_max,
            sweep_left,
            workers,
            budget,
            scale,
            limit,
            eqx,
            alignments_out,
            span_settled.unsafe_ptr(),
            ksw2,
            Optional(span_view),
            Optional(expected_view),
            g,
        )
    for index in range(pairs):
        if framed.spanning[index] and span_settled[index]:
            settled[unsafe_offset=index] = True
    _ = framed^
    var after = 0
    for index in range(pairs):
        after += Int(settled[unsafe_offset=index])
    return after - before
