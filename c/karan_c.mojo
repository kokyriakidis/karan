"""
The C API of karan: the least cost of aligning a query to a reference, and an optimal alignment
as a CIGAR, under any `Costs` and `Mode`, for C, C++ and any language with a C foreign-function
interface. `karan.h` declares these, with a C++ wrapper.

    pixi run build-c [target-cpu]   # build/c: libkaran, its runtime libraries and the header

Each function takes the two sequences as bytes and lengths, and the costs, the mode and the options as
structs of 64-bit integers, any of them null for its default. It holds nothing between calls, so may
be called from many threads at once, and reports failure as a negative result (`KARAN_*` in the
header).
"""

from std.atomic import Atomic
from std.ffi import c_int, c_size_t, external_call
from std.sys import align_of, size_of


from karan import (
    DEFAULT_MAX_MEMORY,
    Alignment,
    AlignmentError,
    Anchor,
    Band,
    Costs,
    ErrorKind,
    Hit,
    LocalScores,
    Mode,
    Placement,
    Scoring,
    Ties,
    align,
    alignments,
    distance,
    local_scores,
    score,
    scores,
    search,
)
from karan.batches import alignments_in_lanes, capped_distances_texts, distances_in_lanes, longest_first
from karan.engines import aligned, aligned_within, cost_within, holds_sentinel, spelled_from_lanes
from karan.cigar import text_of
from karan.common import FIRST_SENTINEL, IeeeFloats, Raw, SECOND_SENTINEL, short_workers, spread, start_threads
from karan.lane_local import LocalCosts, lane_local_scores
from karan.gap_affine import KEPT_BYTES
from karan.search_space import SearchSpace
from karan.lanes import SpanTexts, Texts
from karan.penalties import Penalties, penalties_of

comptime UNSUPPORTED_SYMBOLS = -1
"""A 0xFE or 0xFF byte, which the wavefront's sentinels are and UTF-8 never holds."""
comptime OUT_OF_MEMORY = -2
"""The CIGAR's memory could not be allocated, or costs this dear would keep more fronts than the memory
allowed."""
comptime INVALID_COSTS = -3
"""Costs no alignment can be searched by: a free mismatch or extension, or a negative cost."""
comptime ABOVE_MAX = -4
"""Every alignment costs more than the `max_cost` asked for."""
comptime OUTSIDE_BAND = -5
"""No alignment stays inside the band asked for."""
comptime INVALID_MODE = -6
"""A mode that cannot serve what was asked: the least cost of an extension, a local alignment or an
overlap, which maximize a score, a cap on any of them, or a band on the last two."""
comptime INVALID_LENGTH = -7
"""A sequence of fewer than no letters."""

comptime C_ENDS_FREE = 0
"""`KARAN_ENDS_FREE`: a `karan_mode`'s kind for free ends, global among them."""
comptime C_EXTENSION = 1
"""`KARAN_EXTENSION`: a `karan_mode`'s kind for an extension from one end."""
comptime C_LOCAL = 2
"""`KARAN_LOCAL`: a `karan_mode`'s kind for a local alignment."""

comptime CInts = ImmPointer[Int, MutAnyOrigin]
"""A C struct of `int64_t` fields, read by index; null for the default."""
comptime OptCInts = Optional[ImmPointer[Int, MutAnyOrigin]]
"""An optional C struct of `int64_t` fields, read by index; null for the default."""
comptime OptCSpace = Optional[MutPointer[SearchSpace, MutAnyOrigin]]
"""An optional `SearchSpace` pointer owned by C; null when unallocated or absent."""
comptime OptCBytes = Optional[MutPointer[UInt8, MutAnyOrigin]]
"""An optional NUL-terminated byte buffer from C's `malloc`; null when unallocated."""


@always_inline
def _byte_span(bytes: ImmPointer[UInt8, MutAnyOrigin], length: Int) -> ImmSpan[UInt8, MutAnyOrigin]:
    """A zero-copy byte span over C bytes; an empty span when `length <= 0`, never reading `bytes`."""
    if length <= 0:
        return ImmSpan[UInt8, MutAnyOrigin]()
    return Span(unsafe_ptr=bytes, length=length)


def sequence(bytes: ImmPointer[UInt8, MutAnyOrigin], length: Int) -> String:
    """A sequence from C bytes; an empty one may come as a null pointer, never read."""
    if length <= 0:
        return String()
    return text_of(_byte_span(bytes, length))


def plain_bytes(bytes: ImmPointer[UInt8, MutAnyOrigin], length: Int) -> Bool:
    """Whether no byte is one of the two UTF-8 never holds, which the wavefront's sentinels are."""
    if length <= 0:
        return True
    return not holds_sentinel(_byte_span(bytes, length))


def pair_code(
    reference: ImmPointer[UInt8, MutAnyOrigin],
    reference_length: Int,
    query: ImmPointer[UInt8, MutAnyOrigin],
    query_length: Int,
) -> Int:
    """Zero for a pair the library takes, else why not: a negative length, or a byte it refuses (see
    `plain_bytes`)."""
    if reference_length < 0 or query_length < 0:
        return INVALID_LENGTH
    if not plain_bytes(reference, reference_length) or not plain_bytes(query, query_length):
        return UNSUPPORTED_SYMBOLS
    return 0


def costs_of(fields: OptCInts) raises AlignmentError -> Costs:
    """`karan_costs`: mismatch, opening, extension, opening2, extension2, a negative opening2 for one
    piece, then a deletion's four, none with its extension zero. Null is unit costs."""
    if not fields:
        return Costs.edit()
    var at = fields.value()
    var costs: Costs
    if at[unsafe_offset=3] < 0:
        costs = Costs.affine(at[unsafe_offset=0], at[unsafe_offset=1], at[unsafe_offset=2])
    else:
        costs = Costs.two_piece(
            at[unsafe_offset=0], at[unsafe_offset=1], at[unsafe_offset=2], at[unsafe_offset=3], at[unsafe_offset=4]
        )
    # Zero is none; a negative extension the library refuses rather than this dropping it without a word.
    if at[unsafe_offset=6] != 0:
        costs = costs.with_deletions(at[unsafe_offset=5], at[unsafe_offset=6], at[unsafe_offset=7], at[unsafe_offset=8])
    return costs


def mode_of(fields: OptCInts) raises AlignmentError -> Mode:
    """`karan_mode`: kind, the four free letter counts, the match score, the anchor, and the Z-drop and
    the end bonus, each none unless above zero. Null is global.
    Free ends with a match score of zero minimize the costs; above zero they maximize the score."""
    if not fields:
        return Mode.GLOBAL
    var at = fields.value()
    if at[unsafe_offset=0] == C_EXTENSION:
        var anchor = Anchor.END if at[unsafe_offset=6] != 0 else Anchor.START
        var zdrop = Optional[Int](at[unsafe_offset=7]) if at[unsafe_offset=7] > 0 else None
        var bonus = Optional[Int](at[unsafe_offset=8]) if at[unsafe_offset=8] > 0 else None
        return Mode.extension(at[unsafe_offset=5], anchor, zdrop=zdrop, end_bonus=bonus)
    if at[unsafe_offset=0] == C_LOCAL:
        return Mode.local(at[unsafe_offset=5])
    if at[unsafe_offset=0] != C_ENDS_FREE:
        raise AlignmentError(ErrorKind.INVALID_ARGUMENT, "an unknown mode")
    return Mode.ends_free(
        reference_start=at[unsafe_offset=1],
        reference_end=at[unsafe_offset=2],
        query_start=at[unsafe_offset=3],
        query_end=at[unsafe_offset=4],
    ).with_match_score(at[unsafe_offset=5])


@fieldwise_init
struct Options(ImplicitlyCopyable):
    """`karan_options`: the band's two edges, the cost cap, `eqx`, `ties` and the memory for kept fronts.
    Null is no band, no cap, `=` and `X`, KSW2's ties, and the default memory."""

    var band: Band
    var max_cost: Int
    var eqx: Bool
    var ties: Ties
    var max_memory: Int


def options_of(fields: OptCInts) -> Options:
    """The `Options` a `karan_options` asks for: a negative cap for none, and the default memory for zero or
    less."""
    if not fields:
        return Options(Band(), -1, True, Ties.KSW2, DEFAULT_MAX_MEMORY)
    var at = fields.value()
    # The C integer limits stand for no band.
    var band = Band(at[unsafe_offset=0], at[unsafe_offset=1])
    var code = at[unsafe_offset=4]
    var ties = Ties.RIGHT if code == 1 else (Ties.LEFT if code == 2 else Ties.KSW2)
    var memory = at[unsafe_offset=5] if at[unsafe_offset=5] > 0 else DEFAULT_MAX_MEMORY
    return Options(band, at[unsafe_offset=2], at[unsafe_offset=3] != 0, ties, memory)


def failure(error: AlignmentError) -> Int:
    """The code for what the library raised."""
    if error.kind == ErrorKind.OUTSIDE_BAND:
        return OUTSIDE_BAND
    if error.kind == ErrorKind.INVALID_SCORING:
        return INVALID_COSTS
    if error.kind == ErrorKind.INVALID_ARGUMENT:
        return INVALID_MODE
    if error.kind == ErrorKind.SEQUENCE_TOO_LONG:
        return OUT_OF_MEMORY
    return UNSUPPORTED_SYMBOLS


def distance_code(
    reference: ImmPointer[UInt8, MutAnyOrigin],
    reference_length: Int,
    query: ImmPointer[UInt8, MutAnyOrigin],
    query_length: Int,
    costs: Costs,
    mode: Mode,
    asked: Options,
    mut space: SearchSpace,
) -> Int:
    """One pair's least cost, or its code (see `karan_distance`), through `space`'s searches."""
    var refused = pair_code(reference, reference_length, query, query_length)
    if refused != 0:
        return refused
    try:
        var cap = asked.max_cost if asked.max_cost >= 0 else Int.max
        var found = cost_within(
            _byte_span(reference, reference_length),
            _byte_span(query, query_length),
            costs,
            mode,
            asked.band,
            cap,
            space,
        )
        if not found:
            # Under a cap, even `INT64_MAX`, a band no alignment fits also leaves nothing within it.
            return ABOVE_MAX if asked.max_cost >= 0 else OUTSIDE_BAND
        return found.value()
    except error:
        return failure(error)


def align_into(
    reference: ImmPointer[UInt8, MutAnyOrigin],
    reference_length: Int,
    query: ImmPointer[UInt8, MutAnyOrigin],
    query_length: Int,
    costs: Costs,
    mode: Mode,
    asked: Options,
    alignment: MutPointer[Int, MutAnyOrigin],
    mut space: SearchSpace,
) -> Int:
    """One pair's optimal alignment into `alignment`, zero, or its code (see `karan_align`), through
    `space`'s searches, which a batch's worker keeps from pair to pair."""
    var refused = pair_code(reference, reference_length, query, query_length)
    if refused != 0:
        return refused
    var capped = asked.max_cost >= 0
    # A cap on a mode that scores, even `INT64_MAX`, which the library would read as none.
    if capped and mode.is_scored():
        return INVALID_MODE
    try:
        # As `align` finds it, with or without the cap.
        var found = aligned_within(
            _byte_span(reference, reference_length),
            _byte_span(query, query_length),
            costs,
            mode,
            asked.band,
            asked.max_cost if capped else Int.max,
            asked.ties,
            asked.eqx,
            asked.max_memory // KEPT_BYTES,
            space,
        )
        if not aligned(found):
            return ABOVE_MAX if capped else OUTSIDE_BAND
        return written(found, alignment)
    except error:
        return failure(error)


def written(result: Alignment, alignment: MutPointer[Int, MutAnyOrigin]) -> Int:
    """`result` into `alignment`, a `karan_alignment`, its CIGAR copied for C; zero, or `OUT_OF_MEMORY`."""
    var text = copied(result.cigar)
    if not text:
        return OUT_OF_MEMORY
    alignment[unsafe_offset=0] = result.cost
    alignment[unsafe_offset=1] = result.score
    alignment[unsafe_offset=2] = result.reference_start
    alignment[unsafe_offset=3] = result.reference_end
    alignment[unsafe_offset=4] = result.query_start
    alignment[unsafe_offset=5] = result.query_end
    alignment.unsafe_offset(6).unsafe_bitcast[MutPointer[UInt8, MutAnyOrigin]]()[] = text.value()
    alignment[unsafe_offset=7] = result.cigar.byte_length()
    return 0


comptime ALIGNMENT_FIELDS = 8
"""`int64_t`s a `karan_alignment` spans, its CIGAR's pointer one of them."""


@export("karan_distance")
def karan_distance(
    reference: ImmPointer[UInt8, MutAnyOrigin],
    reference_length: Int,
    query: ImmPointer[UInt8, MutAnyOrigin],
    query_length: Int,
    costs: OptCInts,
    mode: OptCInts,
    options: OptCInts,
) abi("C") -> Int:
    """The least cost of aligning the query to the reference (see `distance`), or a negative code:
    `ABOVE_MAX` when it passes a `max_cost` of zero or more, `OUTSIDE_BAND` when no alignment fits the
    band, or under a cap `ABOVE_MAX` again. The options' `eqx` and `ties` change nothing."""
    try:
        var space = SearchSpace()
        return distance_code(
            reference,
            reference_length,
            query,
            query_length,
            costs_of(costs),
            mode_of(mode),
            options_of(options),
            space,
        )
    except error:
        return failure(error)


@export("karan_align")
def karan_align(
    reference: ImmPointer[UInt8, MutAnyOrigin],
    reference_length: Int,
    query: ImmPointer[UInt8, MutAnyOrigin],
    query_length: Int,
    costs: OptCInts,
    mode: OptCInts,
    options: OptCInts,
    alignment: MutPointer[Int, MutAnyOrigin],
) abi("C") -> Int:
    """An optimal alignment of the query to the reference (see `align`) into `alignment`, a
    `karan_alignment`: its cost, score, the reference's and the query's aligned spans, and the CIGAR,
    NUL-terminated, in memory from C's `malloc` as its length is known only once the alignment is, which
    the caller frees with `karan_free`. Returns zero, or a negative code, and then no CIGAR."""
    try:
        var space = SearchSpace()
        return align_into(
            reference,
            reference_length,
            query,
            query_length,
            costs_of(costs),
            mode_of(mode),
            options_of(options),
            alignment,
            space,
        )
    except error:
        return failure(error)


@export("karan_aligner_new")
def karan_aligner_new() abi("C") -> OptCSpace:
    """One thread's aligner, its searches' memory kept from call to call, in memory from C's `posix_memalign`,
    for `karan_aligner_free`; null when there is none to be had. It keeps nothing a call depends on, so it
    gives the same answers as the functions without one, and it is never shared between threads."""
    # Aligned as the type asks, 32 bytes for its SIMD fields, where `malloc` promises 16.
    var place = OptCSpace(None)
    var alignment = max(align_of[SearchSpace](), 8)
    if external_call["posix_memalign", Int32](Pointer(to=place), alignment, size_of[SearchSpace]()) != 0:
        return None
    if place:
        place.value().unsafe_write(SearchSpace())
    return place


@export("karan_aligner_free")
def karan_aligner_free(aligner: OptCSpace) abi("C"):
    """Frees an aligner `karan_aligner_new` made, and the memory it kept; null is nothing to free."""
    if aligner:
        _ = aligner.value().unsafe_take_pointee()
        external_call["free", NoneType](aligner.value())


@export("karan_aligner_distance")
def karan_aligner_distance(
    aligner: MutPointer[SearchSpace, MutAnyOrigin],
    reference: ImmPointer[UInt8, MutAnyOrigin],
    reference_length: Int,
    query: ImmPointer[UInt8, MutAnyOrigin],
    query_length: Int,
    costs: OptCInts,
    mode: OptCInts,
    options: OptCInts,
) abi("C") -> Int:
    """`karan_distance` through `aligner`'s memory."""
    try:
        return distance_code(
            reference,
            reference_length,
            query,
            query_length,
            costs_of(costs),
            mode_of(mode),
            options_of(options),
            aligner[],
        )
    except error:
        return failure(error)


@export("karan_aligner_align")
def karan_aligner_align(
    aligner: MutPointer[SearchSpace, MutAnyOrigin],
    reference: ImmPointer[UInt8, MutAnyOrigin],
    reference_length: Int,
    query: ImmPointer[UInt8, MutAnyOrigin],
    query_length: Int,
    costs: OptCInts,
    mode: OptCInts,
    options: OptCInts,
    alignment: MutPointer[Int, MutAnyOrigin],
) abi("C") -> Int:
    """`karan_align` through `aligner`'s memory."""
    try:
        return align_into(
            reference,
            reference_length,
            query,
            query_length,
            costs_of(costs),
            mode_of(mode),
            options_of(options),
            alignment,
            aligner[],
        )
    except error:
        return failure(error)


@export("karan_score")
def karan_score(
    reference: ImmPointer[UInt8, MutAnyOrigin],
    reference_length: Int,
    query: ImmPointer[UInt8, MutAnyOrigin],
    query_length: Int,
    costs: OptCInts,
    mode: OptCInts,
    options: OptCInts,
    found: MutPointer[Int, MutAnyOrigin],
) abi("C") -> Int:
    """The best score `karan_align` would return, with no alignment traced (see `score`), into
    `found`: zero, or a negative code."""
    var refused = pair_code(reference, reference_length, query, query_length)
    if refused != 0:
        return refused
    try:
        var asked = options_of(options)
        found[] = score(
            _byte_span(reference, reference_length),
            _byte_span(query, query_length),
            costs_of(costs),
            mode_of(mode),
            band=asked.band,
        )
        return 0
    except error:
        return failure(error)


@export("karan_local_scores")
def karan_local_scores(
    reference: ImmPointer[UInt8, MutAnyOrigin],
    reference_length: Int,
    query: ImmPointer[UInt8, MutAnyOrigin],
    query_length: Int,
    costs: OptCInts,
    mode: OptCInts,
    window: Int,
    found: MutPointer[Int, MutAnyOrigin],
) abi("C") -> Int:
    """A local alignment's best score, its end and SSW's second best (see `local_scores`) into
    `found`, a `karan_local_scores_result`: zero, or a negative code."""
    var refused = pair_code(reference, reference_length, query, query_length)
    if refused != 0:
        return refused
    try:
        var scores: LocalScores
        var ref_span = _byte_span(reference, reference_length)
        var q_span = _byte_span(query, query_length)
        if window >= 0:
            scores = local_scores(ref_span, q_span, costs_of(costs), mode_of(mode), window=window)
        else:
            scores = local_scores(ref_span, q_span, costs_of(costs), mode_of(mode))
        found[unsafe_offset=0] = scores.score
        found[unsafe_offset=1] = scores.reference_end
        found[unsafe_offset=2] = scores.query_end
        found[unsafe_offset=3] = scores.second_score
        found[unsafe_offset=4] = scores.second_reference_end
        return 0
    except error:
        return failure(error)


comptime CSequences = ImmPointer[ImmPointer[UInt8, MutAnyOrigin], MutAnyOrigin]
"""A C array of sequences' first bytes."""


@fieldwise_init
struct ByteTexts(Texts, TrivialRegisterPassable):
    """A C caller's sequences for the lanes (see `lanes.Texts`): its arrays of first bytes, held as
    addresses, and of lengths."""

    var starts: ImmPointer[Int, ImmUntrackedOrigin]
    var lengths: ImmPointer[Int, ImmUntrackedOrigin]

    @staticmethod
    def of(sequences: CSequences, lengths: CInts) -> Self:
        return Self(
            sequences.unsafe_bitcast[Int]().unsafe_origin_cast[ImmUntrackedOrigin](),
            lengths.unsafe_origin_cast[ImmUntrackedOrigin](),
        )

    @always_inline
    def length(self, index: Int) -> Int:
        """Pair `index`'s length, none for a negative one, which `refused_pairs` keeps from the lanes."""
        return max(self.lengths[unsafe_offset=index], 0)

    @always_inline
    def letters(self, index: Int) -> ImmPointer[UInt8, ImmUntrackedOrigin]:
        var addr = self.starts[unsafe_offset=index]
        if addr == 0:
            return ImmPointer[UInt8, ImmUntrackedOrigin].unsafe_dangling()
        return ImmPointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=addr)


def workers_for(pairs: Int, threads: Int) -> Int:
    """Threads for a batch of `pairs`: `threads`, or the caller's own alone for zero or fewer, and no more
    than there are pairs. The caller spreads its own calls over its threads; the library starts more only
    when asked."""
    return max(min(threads, pairs), 1)


def refused_pairs(
    pairs: Int,
    references: CSequences,
    reference_lengths: CInts,
    queries: CSequences,
    query_lengths: CInts,
    threads: Int,
) -> List[Bool]:
    """Which pairs the library refuses (see `pair_code`), on `threads` threads (see `short_workers`): the lanes
    leave them, and each is answered with its own code."""
    var workers = short_workers(threads)
    var refused = List[Bool](length=max(pairs, 1), fill=False)
    var refused_ptr = refused.unsafe_ptr()
    var ref_starts = references.unsafe_bitcast[Int]().unsafe_origin_cast[ImmUntrackedOrigin]()
    var ref_lens = reference_lengths.unsafe_origin_cast[ImmUntrackedOrigin]()
    var q_starts = queries.unsafe_bitcast[Int]().unsafe_origin_cast[ImmUntrackedOrigin]()
    var q_lens = query_lengths.unsafe_origin_cast[ImmUntrackedOrigin]()

    def refuse(stretch: Int) {imm}:
        """Marks stretch `stretch`'s pairs holding such a byte."""
        for index in range(pairs * stretch // workers, pairs * (stretch + 1) // workers):
            var rlen = ref_lens[unsafe_offset=index]
            var qlen = q_lens[unsafe_offset=index]
            if rlen < 0 or qlen < 0:
                refused_ptr[unsafe_offset=index] = True
            elif (
                rlen > 0
                and not plain_bytes(
                    ImmPointer[UInt8, MutAnyOrigin](unsafe_from_address=ref_starts[unsafe_offset=index]), rlen
                )
            ) or (
                qlen > 0
                and not plain_bytes(
                    ImmPointer[UInt8, MutAnyOrigin](unsafe_from_address=q_starts[unsafe_offset=index]), qlen
                )
            ):
                refused_ptr[unsafe_offset=index] = True

    spread(refuse, workers, workers)
    return refused^


@export("karan_distances")
def karan_distances(
    pairs: Int,
    references: CSequences,
    reference_lengths: CInts,
    queries: CSequences,
    query_lengths: CInts,
    costs: OptCInts,
    mode: OptCInts,
    options: OptCInts,
    threads: Int,
    results: MutPointer[Int, MutAnyOrigin],
) abi("C") -> Int:
    """Every pair's `karan_distance` into `results`, each its least cost or its own code, the pairs
    spread over `threads` threads; zero, or a code that fails them all, and then no result written."""
    var wanted_costs: Costs
    var wanted_mode: Mode
    try:
        wanted_costs = costs_of(costs)
        wanted_mode = mode_of(mode)
    except error:
        return failure(error)
    var asked = options_of(options)

    if pairs <= 0:
        return 0
    var workers = workers_for(pairs, threads)
    if workers == 1:
        var space = SearchSpace()
        distances_part(
            pairs,
            references,
            reference_lengths,
            queries,
            query_lengths,
            wanted_costs,
            wanted_mode,
            asked,
            results,
            space,
        )
        return 0
    var job = SharedBatch(
        DISTANCES,
        dealt_chunks(pair_weights(pairs, reference_lengths, query_lengths), workers),
        references,
        reference_lengths,
        queries,
        query_lengths,
        wanted_costs,
        wanted_mode,
        asked,
        results,
        results,
    )
    shared_out(job, workers)
    return 0


def distances_part(
    pairs: Int,
    references: CSequences,
    reference_lengths: CInts,
    queries: CSequences,
    query_lengths: CInts,
    wanted_costs: Costs,
    wanted_mode: Mode,
    asked: Options,
    results: MutPointer[Int, MutAnyOrigin],
    mut space: SearchSpace,
):
    """`karan_distances` of `pairs` pairs on the caller's thread alone."""
    var workers = 1
    # As `distances` sends them (see `api.distances_in_lanes`): the lanes first, every pair whose bytes the library
    # takes; a pair it refuses, and every pair of costs it refuses, one at a time for its own code, the longest
    # first.
    var cap = asked.max_cost if asked.max_cost >= 0 else Int.max
    var settled = refused_pairs(pairs, references, reference_lengths, queries, query_lengths, workers)
    var before = settled.copy()
    var found = List[Optional[Int]](length=pairs, fill=None)
    var found_ptr = found.unsafe_ptr()
    var reference_texts = ByteTexts.of(references, reference_lengths)
    var query_texts = ByteTexts.of(queries, query_lengths)
    _ = distances_in_lanes(
        pairs,
        reference_texts,
        query_texts,
        wanted_costs,
        wanted_mode,
        asked.band,
        cap,
        workers,
        found_ptr,
        settled.unsafe_ptr(),
    )
    var laned = List[Bool](length=pairs, fill=False)
    for index in range(pairs):
        laned[index] = settled[index] and not before[index]
    var laned_ptr = laned.unsafe_ptr()

    var order = longest_first(pairs, reference_texts, query_texts, workers)
    for index in order:
        if laned_ptr[unsafe_offset=index]:
            var cost = found_ptr[unsafe_offset=index]
            # Under a cap, a band no alignment fits also leaves nothing within it.
            results[unsafe_offset=index] = cost.value() if cost else (
                ABOVE_MAX if asked.max_cost >= 0 else OUTSIDE_BAND
            )
            continue
        results[unsafe_offset=index] = distance_code(
            references[unsafe_offset=index],
            reference_lengths[unsafe_offset=index],
            queries[unsafe_offset=index],
            query_lengths[unsafe_offset=index],
            wanted_costs,
            wanted_mode,
            asked,
            space,
        )


@export("karan_alignments")
def karan_alignments(
    pairs: Int,
    references: CSequences,
    reference_lengths: CInts,
    queries: CSequences,
    query_lengths: CInts,
    costs: OptCInts,
    mode: OptCInts,
    options: OptCInts,
    threads: Int,
    alignments: MutPointer[Int, MutAnyOrigin],
    statuses: MutPointer[Int, MutAnyOrigin],
) abi("C") -> Int:
    """Every pair's `karan_align` into `alignments`, an array of `karan_alignment`, and its result
    into `statuses`: zero and a CIGAR to free, or the pair's code and none. The pairs spread over
    `threads` threads; returns zero, or a code that fails them all, and then nothing written."""
    var wanted_costs: Costs
    var wanted_mode: Mode
    try:
        wanted_costs = costs_of(costs)
        wanted_mode = mode_of(mode)
    except error:
        return failure(error)
    var asked = options_of(options)

    if pairs <= 0:
        return 0
    var workers = workers_for(pairs, threads)
    if workers == 1:
        var space = SearchSpace()
        alignments_part(
            pairs,
            references,
            reference_lengths,
            queries,
            query_lengths,
            wanted_costs,
            wanted_mode,
            asked,
            alignments,
            statuses,
            space,
        )
        return 0
    var job = SharedBatch(
        ALIGNMENTS,
        dealt_chunks(pair_weights(pairs, reference_lengths, query_lengths), workers),
        references,
        reference_lengths,
        queries,
        query_lengths,
        wanted_costs,
        wanted_mode,
        asked,
        alignments,
        statuses,
    )
    shared_out(job, workers)
    return 0


def alignments_part(
    pairs: Int,
    references: CSequences,
    reference_lengths: CInts,
    queries: CSequences,
    query_lengths: CInts,
    wanted_costs: Costs,
    wanted_mode: Mode,
    asked: Options,
    alignments: MutPointer[Int, MutAnyOrigin],
    statuses: MutPointer[Int, MutAnyOrigin],
    mut space: SearchSpace,
):
    """`karan_alignments` of `pairs` pairs on the caller's thread alone."""
    var workers = 1
    # As `alignments` sends them (see `api.alignments_in_lanes`): the lanes first, every pair whose bytes the
    # library takes, each one's CIGAR spelled from their path; a pair the library refuses, every pair of costs it
    # refuses or of a mode that scores, and a pair the searches might split, one at a time for its own code, the
    # longest first.
    var capped = asked.max_cost >= 0
    var settled = refused_pairs(pairs, references, reference_lengths, queries, query_lengths, workers)
    var before = settled.copy()
    var found = List[Optional[Int]](length=pairs, fill=None)
    var paths = List[List[UInt8]](capacity=pairs)
    for _ in range(pairs):
        paths.append(List[UInt8]())
    var spans = List[Int](length=4 * pairs, fill=0)
    var found_ptr = found.unsafe_ptr()
    var path_ptr = paths.unsafe_ptr()
    var span_ptr = spans.unsafe_ptr()
    var limit = asked.max_memory // KEPT_BYTES
    var reference_texts = ByteTexts.of(references, reference_lengths)
    var query_texts = ByteTexts.of(queries, query_lengths)
    # The lanes trace `KSW2`'s ties directly for both global and free-end modes.
    var penalties = alignments_in_lanes(
        pairs,
        reference_texts,
        query_texts,
        wanted_costs,
        wanted_mode,
        asked.band,
        asked.max_cost if capped else Int.max,
        asked.ties,
        workers,
        limit,
        found_ptr,
        path_ptr,
        span_ptr,
        settled.unsafe_ptr(),
    )
    var laned = List[Bool](length=pairs, fill=False)
    var all_laned = True
    for index in range(pairs):
        var taken = settled[index] and not before[index]
        laned[index] = taken
        if not taken:
            all_laned = False
    var laned_ptr = laned.unsafe_ptr()

    var order = List[Int]()
    if not all_laned:
        order = longest_first(pairs, reference_texts, query_texts, workers)
    var total = pairs if all_laned else len(order)
    for slot in range(total):
        var index = slot if all_laned else order[slot]
        if laned_ptr[unsafe_offset=index]:
            if not found_ptr[unsafe_offset=index]:
                statuses[unsafe_offset=index] = ABOVE_MAX if capped else OUTSIDE_BAND
                continue
            var moves = List[UInt8]()
            swap(moves, path_ptr[unsafe_offset=index])
            var spelled = spelled_from_lanes(
                _byte_span(references[unsafe_offset=index], reference_lengths[unsafe_offset=index]),
                _byte_span(queries[unsafe_offset=index], query_lengths[unsafe_offset=index]),
                found_ptr[unsafe_offset=index].value(),
                moves^,
                span_ptr.unsafe_offset(4 * index),
                penalties.value(),
                wanted_costs,
                wanted_mode,
                asked.band,
                asked.ties,
                asked.eqx,
                limit,
                space,
                ksw2_traced=(asked.ties == Ties.KSW2),
            )
            if spelled:
                statuses[unsafe_offset=index] = written(
                    spelled.take(), alignments.unsafe_offset(index * ALIGNMENT_FIELDS)
                )
                continue
        statuses[unsafe_offset=index] = align_into(
            references[unsafe_offset=index],
            reference_lengths[unsafe_offset=index],
            queries[unsafe_offset=index],
            query_lengths[unsafe_offset=index],
            wanted_costs,
            wanted_mode,
            asked,
            alignments.unsafe_offset(index * ALIGNMENT_FIELDS),
            space,
        )


comptime DISTANCES = 0
"""A `SharedBatch` of `karan_distances`."""
comptime ALIGNMENTS = 1
"""A `SharedBatch` of `karan_alignments`."""


def pair_weights(pairs: Int, reference_lengths: CInts, query_lengths: CInts) -> List[Int]:
    """Each pair's letters, by which `dealt_chunks` orders the work."""
    var weights = List[Int](capacity=pairs)
    for index in range(pairs):
        weights.append(max(reference_lengths[unsafe_offset=index], 0) + max(query_lengths[unsafe_offset=index], 0))
    return weights^


def dealt_chunks(weights: List[Int], workers: Int) -> List[Int]:
    """The items in eight chunks a worker, or one an item when there are fewer, as `api.scores` deals a
    batch: each chunk's first item and the one past its last, the heaviest chunk first, so the longest
    work starts first and the rest fills in around it."""
    var items = len(weights)
    var count = max(min(items, workers * 8), 1)
    var totals = List[Int](length=count, fill=0)
    for chunk in range(count):
        for index in range(items * chunk // count, items * (chunk + 1) // count):
            totals[chunk] += weights[index]
    var order = List[Int](capacity=count)
    for chunk in range(count):
        order.append(chunk)

    def heavier(left: Int, right: Int) {imm totals} -> Bool:
        """Whether chunk `left` goes before `right`: the heavier, then the earlier."""
        if totals[left] != totals[right]:
            return totals[left] > totals[right]
        return left < right

    sort(order, heavier)
    var bounds = List[Int](capacity=2 * count)
    for chunk in order:
        bounds.append(items * chunk // count)
        bounds.append(items * (chunk + 1) // count)
    return bounds^


struct SharedBatch(Movable):
    """A C batch dealt out over threads the library starts itself (see `shared_out`), each chunk of it a
    batch of its own on one thread.

    Not Mojo's own threads: two of a caller's threads each asking a batch for several at once could leave
    one waiting on the runtime for good, and a C caller's threads are its own to run as it likes."""

    var kind: Int
    """`DISTANCES` or `ALIGNMENTS`."""
    var bounds: List[Int]
    """The chunks, in the order they are taken (see `dealt_chunks`)."""
    var next: Atomic[Int64]
    """The next chunk to take."""
    var references: Int
    """The caller's arrays, as addresses: what a C caller hands over outlives its call."""
    var reference_lengths: Int
    var queries: Int
    var query_lengths: Int
    var costs: Costs
    var mode: Mode
    var asked: Options
    var results: Int
    """Distances' results, or alignments' records."""
    var statuses: Int
    """Alignments' statuses."""

    def __init__(
        out self,
        kind: Int,
        var bounds: List[Int],
        references: CSequences,
        reference_lengths: CInts,
        queries: CSequences,
        query_lengths: CInts,
        costs: Costs,
        mode: Mode,
        asked: Options,
        results: MutPointer[Int, MutAnyOrigin],
        statuses: MutPointer[Int, MutAnyOrigin],
    ):
        self.kind = kind
        self.bounds = bounds^
        self.next = Atomic[Int64](0)
        self.references = Int(references)
        self.reference_lengths = Int(reference_lengths)
        self.queries = Int(queries)
        self.query_lengths = Int(query_lengths)
        self.costs = costs
        self.mode = mode
        self.asked = asked
        self.results = Int(results)
        self.statuses = Int(statuses)

    def run(self, chunk: Int, mut space: SearchSpace):
        """Chunk `chunk`'s pairs, reusing the worker thread's `SearchSpace`."""
        var first = self.bounds[2 * chunk]
        var pairs = self.bounds[2 * chunk + 1] - first
        if pairs <= 0:
            return
        var references = CSequences(unsafe_from_address=self.references).unsafe_offset(first)
        var reference_lengths = CInts(unsafe_from_address=self.reference_lengths).unsafe_offset(first)
        var queries = CSequences(unsafe_from_address=self.queries).unsafe_offset(first)
        var query_lengths = CInts(unsafe_from_address=self.query_lengths).unsafe_offset(first)
        var results = MutPointer[Int, MutAnyOrigin](unsafe_from_address=self.results)
        if self.kind == DISTANCES:
            distances_part(
                pairs,
                references,
                reference_lengths,
                queries,
                query_lengths,
                self.costs,
                self.mode,
                self.asked,
                results.unsafe_offset(first),
                space,
            )
        else:
            alignments_part(
                pairs,
                references,
                reference_lengths,
                queries,
                query_lengths,
                self.costs,
                self.mode,
                self.asked,
                results.unsafe_offset(first * ALIGNMENT_FIELDS),
                MutPointer[Int, MutAnyOrigin](unsafe_from_address=self.statuses).unsafe_offset(first),
                space,
            )


def batch_worker(argument: Raw) abi("C") -> Raw:
    """A thread's share of a `SharedBatch`: the next chunk until none is left."""
    var floats = IeeeFloats()
    var space = SearchSpace()
    ref job = argument.unsafe_bitcast[SharedBatch]()[]
    var chunks = len(job.bounds) // 2
    while True:
        var chunk = Int(job.next.fetch_add(1))
        if chunk >= chunks:
            _ = floats^
            return argument
        job.run(chunk, space)


def shared_out(mut job: SharedBatch, workers: Int):
    """`job` on `workers` threads (see `start_threads`)."""
    start_threads(
        batch_worker, Pointer(to=job).unsafe_origin_cast[MutUntrackedOrigin]().unsafe_bitcast[NoneType](), workers
    )


def copied(text: String) -> OptCBytes:
    """`text`, NUL-terminated, in memory from C's `malloc`, for the caller to free with `karan_free`."""
    var bytes = text.as_bytes()
    var copy = external_call["malloc", OptCBytes](len(bytes) + 1)
    if not copy:
        return None
    var at = copy.value()
    for index in range(len(bytes)):
        at[unsafe_offset=index] = bytes[index]
    at[unsafe_offset=len(bytes)] = 0
    return copy


@export("karan_free")
def karan_free(text: OptCBytes) abi("C"):
    """Frees a CIGAR a function here allocated, with the C library's `free` that matches its `malloc`;
    null is nothing to free."""
    if text:
        external_call["free", NoneType](text.value())


@export("karan_search")
def karan_search(
    count: Int,
    references: CSequences,
    reference_lengths: CInts,
    query: ImmPointer[UInt8, MutAnyOrigin],
    query_length: Int,
    costs: OptCInts,
    mode: OptCInts,
    options: OptCInts,
    best: Int,
    threads: Int,
    indices: MutPointer[Int, MutAnyOrigin],
    scores: MutPointer[Int, MutAnyOrigin],
) abi("C") -> Int:
    """The query against `count` references (see `search`): the hits, best first, their places into
    `indices` and their scores into `scores`, each with room for `count`, and their number back, or a
    negative code. `best` above zero keeps that many; the options' cap drops what passes it. The
    references spread over `threads` threads the library starts itself (see `SharedSearch`). A band in the
    options is refused, `KARAN_INVALID_MODE`."""
    if count <= 0:
        return 0
    for index in range(count):
        var refused = pair_code(
            references[unsafe_offset=index], reference_lengths[unsafe_offset=index], query, query_length
        )
        if refused != 0:
            return refused
    var wanted_costs: Costs
    var wanted_mode: Mode
    try:
        wanted_costs = costs_of(costs)
        wanted_mode = mode_of(mode)
    except error:
        return failure(error)
    var asked = options_of(options)
    if not asked.band.covers_any():
        # A search takes no band: its hits would come from outside it without a word.
        return INVALID_MODE
    var workers = workers_for(count, threads)
    var weights = List[Int](capacity=count)
    for index in range(count):
        weights.append(reference_lengths[unsafe_offset=index])
    var job = SharedSearch(
        dealt_chunks(weights, workers),
        references,
        reference_lengths,
        query,
        query_length,
        wanted_costs,
        wanted_mode,
        asked.max_cost,
        best,
    )
    start_threads(
        search_worker, Pointer(to=job).unsafe_origin_cast[MutUntrackedOrigin]().unsafe_bitcast[NoneType](), workers
    )
    # The code a serial search raises: the first chunk's, in the references' order, holding one.
    var chunks = len(job.codes)
    var first_code = 0
    var first_at = Int.max
    for chunk in range(chunks):
        if job.codes[chunk] != 0 and job.bounds[2 * chunk] < first_at:
            first_code = job.codes[chunk]
            first_at = job.bounds[2 * chunk]
    if first_code != 0:
        return first_code
    # The best first, ties by the references' order, as `search` ranks them.
    var places = List[Int]()
    var values = List[Int]()
    for chunk in range(chunks):
        for hit in job.hits[chunk]:
            places.append(hit.index + job.bounds[2 * chunk])
            values.append(hit.score)
    var order = List[Int](capacity=len(places))
    for rank in range(len(places)):
        order.append(rank)

    def ahead(left: Int, right: Int) {imm places, imm values} -> Bool:
        """Whether hit `left` ranks before `right`: the higher score, then the earlier reference."""
        if values[left] != values[right]:
            return values[left] > values[right]
        return places[left] < places[right]

    sort(order, ahead)
    var kept = min(len(order), best) if best > 0 else len(order)
    for rank in range(kept):
        indices[unsafe_offset=rank] = places[order[rank]]
        scores[unsafe_offset=rank] = values[order[rank]]
    return kept


struct SharedSearch(Movable):
    """`karan_search` dealt out as `SharedBatch` deals a batch: each chunk of the references searched directly
    over the caller's C buffers without copying strings, its hits kept for the merge."""

    var bounds: List[Int]
    var next: Atomic[Int64]
    var references: Int
    var reference_lengths: Int
    var query: Int
    var query_length: Int
    var costs: Costs
    var mode: Mode
    var max_cost: Int
    var best: Int
    var hits: List[List[Hit]]
    """Each chunk's hits, its own references numbered from zero."""
    var codes: List[Int]
    """Each chunk's code, zero when it searched."""

    def __init__(
        out self,
        var bounds: List[Int],
        references: CSequences,
        reference_lengths: CInts,
        query: ImmPointer[UInt8, MutAnyOrigin],
        query_length: Int,
        costs: Costs,
        mode: Mode,
        max_cost: Int,
        best: Int,
    ):
        var chunks = len(bounds) // 2
        self.bounds = bounds^
        self.next = Atomic[Int64](0)
        self.references = Int(references)
        self.reference_lengths = Int(reference_lengths)
        self.query = Int(query)
        self.query_length = query_length
        self.costs = costs
        self.mode = mode
        self.max_cost = max_cost
        self.best = best
        self.hits = List[List[Hit]](capacity=chunks)
        for _ in range(chunks):
            self.hits.append(List[Hit]())
        self.codes = List[Int](length=chunks, fill=0)

    def run(mut self, chunk: Int):
        """Chunk `chunk`'s references searched directly over raw C spans, its hits or error code kept."""
        var first = self.bounds[2 * chunk]
        var count = self.bounds[2 * chunk + 1] - first
        if count <= 0:
            return
        var refs = CSequences(unsafe_from_address=self.references).unsafe_offset(first)
        var ref_lens = CInts(unsafe_from_address=self.reference_lengths).unsafe_offset(first)
        var q_ptr = (
            ImmPointer[UInt8, MutAnyOrigin](unsafe_from_address=self.query) if self.query_length > 0
            and self.query != 0 else ImmPointer[UInt8, MutAnyOrigin].unsafe_dangling()
        )
        var q_span = _byte_span(q_ptr, self.query_length)
        var ref_texts = ByteTexts.of(refs, ref_lens)
        var q_texts = SpanTexts(q_ptr.unsafe_origin_cast[ImmUntrackedOrigin](), self.query_length)
        try:
            if self.max_cost >= 0 and self.mode.is_scored():
                raise AlignmentError(ErrorKind.INVALID_ARGUMENT, "a mode with a match score takes no cost cap")
            var scores = List[Int](length=count, fill=Int.min)
            if self.mode.kind == Mode.SMITH_WATERMAN and self.mode.match_score > 0:
                _ = penalties_of(self.costs)
                var found = List[Int32](length=count, fill=0)
                var settled = List[Bool](length=count, fill=False)
                _ = lane_local_scores(
                    count,
                    ref_texts,
                    q_texts,
                    LocalCosts.of(self.costs, self.mode.match_score),
                    (FIRST_SENTINEL, SECOND_SENTINEL),
                    1,
                    found.unsafe_ptr(),
                    settled.unsafe_ptr(),
                )
                for index in range(count):
                    if settled[index]:
                        scores[index] = Int(found[index])
                    else:
                        scores[index] = score(
                            _byte_span(refs[unsafe_offset=index], ref_lens[unsafe_offset=index]),
                            q_span,
                            self.costs,
                            self.mode,
                        )
            elif not self.mode.is_scored():
                var cap = self.max_cost if self.max_cost >= 0 else Int.max
                var found = capped_distances_texts(
                    count, ref_texts, q_texts, self.costs, self.mode, Band(), cap, Optional[Int](1)
                )
                for index in range(count):
                    if found[index]:
                        scores[index] = -found[index].value()
            else:
                for index in range(count):
                    scores[index] = score(
                        _byte_span(refs[unsafe_offset=index], ref_lens[unsafe_offset=index]),
                        q_span,
                        self.costs,
                        self.mode,
                    )
            var order = List[Int](capacity=count)
            for index in range(count):
                if scores[index] != Int.min:
                    order.append(index)

            def ahead(left: Int, right: Int) {imm scores} -> Bool:
                if scores[left] != scores[right]:
                    return scores[left] > scores[right]
                return left < right

            sort(order, ahead)
            var kept = min(len(order), self.best) if self.best > 0 else len(order)
            var chunk_hits = List[Hit](capacity=kept)
            for rank in range(kept):
                var idx = order[rank]
                chunk_hits.append(Hit(idx, scores[idx], None))
            self.hits[chunk] = chunk_hits^
        except error:
            self.codes[chunk] = failure(error)


def search_worker(argument: Raw) abi("C") -> Raw:
    """A thread's share of a `SharedSearch`: the next chunk until none is left."""
    var floats = IeeeFloats()
    ref job = argument.unsafe_bitcast[SharedSearch]()[]
    var chunks = len(job.bounds) // 2
    while True:
        var chunk = Int(job.next.fetch_add(1))
        if chunk >= chunks:
            _ = floats^
            return argument
        job.run(chunk)


def scoring_of(fields: OptCInts) raises AlignmentError -> Scoring:
    """`karan_scoring`: alphabet pointer, alphabet length, int8 substitution matrix pointer, gap opening
    (<= 0) and gap extension (< 0). Null is `Scoring.dna()`."""
    if not fields:
        return Scoring.dna()
    var at = fields.value()
    var alpha_len = at[unsafe_offset=1]
    if alpha_len <= 0:
        raise AlignmentError(ErrorKind.INVALID_SCORING, "an empty alphabet")
    var alpha_ptr = at.unsafe_offset(0).unsafe_bitcast[ImmPointer[UInt8, MutAnyOrigin]]()[]
    var sub_ptr = at.unsafe_offset(2).unsafe_bitcast[ImmPointer[Int8, MutAnyOrigin]]()[]
    var opening = at[unsafe_offset=3]
    var extension = at[unsafe_offset=4]
    var alphabet = text_of(Span(unsafe_ptr=alpha_ptr, length=alpha_len))
    var cells = alpha_len * alpha_len
    var table = List[Int8](capacity=cells)
    for idx in range(cells):
        table.append(sub_ptr[unsafe_offset=idx])
    return Scoring.tabulated(alphabet, table^, opening, extension)


def scoring_failure(error: Error) -> Int:
    """Maps a `Scoring` call's `Error` to its `KARAN_` status code."""
    var msg = String(error)
    if "unknown" in msg or ("letter" in msg and "alphabet" in msg):
        return UNSUPPORTED_SYMBOLS
    if "band" in msg or "mode" in msg or "match score" in msg or "cap" in msg or "Z-drop" in msg or "bonus" in msg:
        return INVALID_MODE
    if "memory" in msg or "too long" in msg or "32 bits" in msg:
        return OUT_OF_MEMORY
    if "gap" in msg or "scores for" in msg or "alphabet" in msg or "reward" in msg:
        return INVALID_COSTS
    return UNSUPPORTED_SYMBOLS


@export("karan_scoring_score")
def karan_scoring_score(
    reference: ImmPointer[UInt8, MutAnyOrigin],
    reference_length: Int,
    query: ImmPointer[UInt8, MutAnyOrigin],
    query_length: Int,
    scoring: OptCInts,
    mode: OptCInts,
    found: MutPointer[Int, MutAnyOrigin],
) abi("C") -> Int:
    """Optimal score under a `karan_scoring` substitution table (null for DNA defaults), into `*found`.
    Zero on success, else a negative `KARAN_` code."""
    if reference_length < 0 or query_length < 0:
        return INVALID_LENGTH
    var parsed_scoring: Scoring
    var parsed_mode: Mode
    try:
        parsed_scoring = scoring_of(scoring)
        parsed_mode = mode_of(mode)
    except error:
        return failure(error)
    try:
        var first = sequence(reference, reference_length)
        var second = sequence(query, query_length)
        found[] = score(first, second, parsed_scoring, parsed_mode)
        return 0
    except error:
        return scoring_failure(error)


@export("karan_scoring_align")
def karan_scoring_align(
    reference: ImmPointer[UInt8, MutAnyOrigin],
    reference_length: Int,
    query: ImmPointer[UInt8, MutAnyOrigin],
    query_length: Int,
    scoring: OptCInts,
    mode: OptCInts,
    options: OptCInts,
    alignment: MutPointer[Int, MutAnyOrigin],
) abi("C") -> Int:
    """Optimal alignment under a `karan_scoring` substitution table (null for DNA defaults), into
    `alignment`. Zero on success, else a negative `KARAN_` code."""
    if reference_length < 0 or query_length < 0:
        return INVALID_LENGTH
    var parsed_scoring: Scoring
    var parsed_mode: Mode
    try:
        parsed_scoring = scoring_of(scoring)
        parsed_mode = mode_of(mode)
    except error:
        return failure(error)
    var asked = options_of(options)
    if asked.max_cost >= 0:
        return INVALID_MODE
    try:
        var first = sequence(reference, reference_length)
        var second = sequence(query, query_length)
        var result = align(
            first,
            second,
            parsed_scoring,
            parsed_mode,
            eqx=asked.eqx,
            max_memory=asked.max_memory,
        )
        return written(result, alignment)
    except error:
        return scoring_failure(error)


def _valid_scoring_lengths(pairs: Int, reference_lengths: CInts, query_lengths: CInts) -> Bool:
    """Whether every pair in a scoring batch has non-negative lengths."""
    for i in range(pairs):
        if reference_lengths[unsafe_offset=i] < 0 or query_lengths[unsafe_offset=i] < 0:
            return False
    return True


def _collect_scoring_strings(
    pairs: Int,
    references: CSequences,
    reference_lengths: CInts,
    queries: CSequences,
    query_lengths: CInts,
    mut refs: List[String],
    mut qs: List[String],
):
    """Copies `pairs` C byte sequences into `refs` and `qs` for scoring APIs."""
    for i in range(pairs):
        refs.append(sequence(references[unsafe_offset=i], reference_lengths[unsafe_offset=i]))
        qs.append(sequence(queries[unsafe_offset=i], query_lengths[unsafe_offset=i]))


@export("karan_scoring_scores")
def karan_scoring_scores(
    pairs: Int,
    references: CSequences,
    reference_lengths: CInts,
    queries: CSequences,
    query_lengths: CInts,
    scoring: OptCInts,
    mode: OptCInts,
    threads: Int,
    results: MutPointer[Int, MutAnyOrigin],
    statuses: MutPointer[Int, MutAnyOrigin],
) abi("C") -> Int:
    """Batch `karan_scoring_score` across `threads` threads (0 or 1: caller's thread). Writes each pair's
    score to `results[i]` and status (0 or `KARAN_` code) to `statuses[i]`."""
    var parsed_scoring: Scoring
    var parsed_mode: Mode
    try:
        parsed_scoring = scoring_of(scoring)
        parsed_mode = mode_of(mode)
    except error:
        return failure(error)
    if pairs <= 0:
        return 0
    var workers = max(threads, 1)
    if _valid_scoring_lengths(pairs, reference_lengths, query_lengths):
        var refs = List[String](capacity=pairs)
        var qs = List[String](capacity=pairs)
        _collect_scoring_strings(pairs, references, reference_lengths, queries, query_lengths, refs, qs)
        try:
            var batch = scores(refs, qs, parsed_scoring, parsed_mode, placement=Placement.on_cpu(workers))
            for i in range(pairs):
                results[unsafe_offset=i] = batch[i]
                statuses[unsafe_offset=i] = 0
            return 0
        except _:
            pass
    for i in range(pairs):
        var rlen = reference_lengths[unsafe_offset=i]
        var qlen = query_lengths[unsafe_offset=i]
        if rlen < 0 or qlen < 0:
            results[unsafe_offset=i] = 0
            statuses[unsafe_offset=i] = INVALID_LENGTH
            continue
        try:
            var first = sequence(references[unsafe_offset=i], rlen)
            var second = sequence(queries[unsafe_offset=i], qlen)
            results[unsafe_offset=i] = score(first, second, parsed_scoring, parsed_mode)
            statuses[unsafe_offset=i] = 0
        except error:
            results[unsafe_offset=i] = 0
            statuses[unsafe_offset=i] = scoring_failure(error)
    return 0


@export("karan_scoring_alignments")
def karan_scoring_alignments(
    pairs: Int,
    references: CSequences,
    reference_lengths: CInts,
    queries: CSequences,
    query_lengths: CInts,
    scoring: OptCInts,
    mode: OptCInts,
    options: OptCInts,
    threads: Int,
    out_alignments: MutPointer[Int, MutAnyOrigin],
    statuses: MutPointer[Int, MutAnyOrigin],
) abi("C") -> Int:
    """Batch `karan_scoring_align` across `threads` threads (0 or 1: caller's thread). Writes each pair's
    alignment to `out_alignments[i]` and status (0 or `KARAN_` code) to `statuses[i]`."""
    var parsed_scoring: Scoring
    var parsed_mode: Mode
    try:
        parsed_scoring = scoring_of(scoring)
        parsed_mode = mode_of(mode)
    except error:
        return failure(error)
    var asked = options_of(options)
    if asked.max_cost >= 0:
        return INVALID_MODE
    if pairs <= 0:
        return 0
    var workers = max(threads, 1)
    if _valid_scoring_lengths(pairs, reference_lengths, query_lengths):
        var refs = List[String](capacity=pairs)
        var qs = List[String](capacity=pairs)
        _collect_scoring_strings(pairs, references, reference_lengths, queries, query_lengths, refs, qs)
        try:
            var batch = alignments(
                refs,
                qs,
                parsed_scoring,
                parsed_mode,
                eqx=asked.eqx,
                placement=Placement.on_cpu(workers),
                max_memory=asked.max_memory,
            )
            for i in range(pairs):
                statuses[unsafe_offset=i] = written(batch[i], out_alignments.unsafe_offset(i * ALIGNMENT_FIELDS))
            return 0
        except _:
            pass
    for i in range(pairs):
        var rlen = reference_lengths[unsafe_offset=i]
        var qlen = query_lengths[unsafe_offset=i]
        if rlen < 0 or qlen < 0:
            statuses[unsafe_offset=i] = INVALID_LENGTH
            continue
        try:
            var first = sequence(references[unsafe_offset=i], rlen)
            var second = sequence(queries[unsafe_offset=i], qlen)
            var result = align(
                first,
                second,
                parsed_scoring,
                parsed_mode,
                eqx=asked.eqx,
                max_memory=asked.max_memory,
            )
            statuses[unsafe_offset=i] = written(result, out_alignments.unsafe_offset(i * ALIGNMENT_FIELDS))
        except error:
            statuses[unsafe_offset=i] = scoring_failure(error)
    return 0
