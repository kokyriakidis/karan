"""
One query against many references, a database search: every reference's best score or least cost,
the hits ranked, the best kept, and alignments for those alone (see `search`).

A local alignment scores many references at once, one to a SIMD lane, as SWIPE (Rognes, 2011) and
hyalite's database mode do, through the lanes a batch's local scores take (see
`lanes.lane_local_scores`): each lane a reference against the query, a group of references of about one
length costing about what one of them costs alone, every lane busy on every cell. Each pair's own sweep
keeps its lanes along one pair's anti-diagonals, which a short pair fills only in part; across references
there is no such waste. Other modes take each pair's own search, the pairs spread over the threads asked
for.
"""

from .common import FIRST_SENTINEL, SECOND_SENTINEL, short_workers, spread
from .lane_local import LocalCosts, lane_local_scores
from .lanes import SpanTexts, StringTexts
from .modes import Alignment, Costs


@fieldwise_init
struct Hit(Copyable, Movable, Writable):
    """One reference's result in a search: its place in the list searched, its best score (minus its
    least cost for a mode with no reward), and its alignment when asked for."""

    var index: Int
    var score: Int
    var alignment: Optional[Alignment]


def _holds_sentinel(text: ImmSpan[UInt8, _]) -> Bool:
    """Whether `text` holds 0xFE (`FIRST_SENTINEL`) or 0xFF (`SECOND_SENTINEL`), the end markers
    `lane_local_scores` reads past each lane's letters."""
    comptime CHUNK = 32
    comptime HALF = CHUNK // 2
    var bytes = text.unsafe_ptr()
    var count = len(text)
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


def local_scores_by_lane(
    query: String, references: List[String], costs: Costs, match_score: Int, threads: Int
) -> List[Optional[Int]]:
    """Every reference's best local score against the query, a reference a lane, as `lanes.lane_local_scores`
    scores a batch's pairs, the references by length so a group's lanes end about together; None for one the
    lanes leave (including any sequence holding 0xFE or 0xFF), which the caller scores alone. Past a
    reference's or the query's end each lane reads a byte no UTF-8 text holds, which matches nothing."""
    var count = len(references)
    var scores = List[Optional[Int]](capacity=count)
    if count == 0:
        return scores^
    if _holds_sentinel(query.as_bytes()):
        for _ in range(count):
            scores.append(None)
        return scores^
    var workers = max(threads, 1)
    var found = List[Int32](length=count, fill=0)
    var settled = List[Bool](length=count, fill=False)
    _ = lane_local_scores(
        count,
        StringTexts.of(references),
        SpanTexts.of(query.as_bytes()),
        LocalCosts.of(costs, match_score),
        (FIRST_SENTINEL, SECOND_SENTINEL),
        workers,
        found.unsafe_ptr(),
        settled.unsafe_ptr(),
    )
    var settled_ptr = settled.unsafe_ptr()
    var stretches = max(min(short_workers(workers), count // 256), 1)
    if stretches > 1:

        def clear_sentinels(stretch: Int) {imm references, imm count, imm stretches, imm settled_ptr}:
            for index in range(count * stretch // stretches, count * (stretch + 1) // stretches):
                if settled_ptr[unsafe_offset=index] and _holds_sentinel(references[index].as_bytes()):
                    settled_ptr[unsafe_offset=index] = False

        spread(clear_sentinels, stretches, stretches)
    else:
        for index in range(count):
            if settled_ptr[unsafe_offset=index] and _holds_sentinel(references[index].as_bytes()):
                settled_ptr[unsafe_offset=index] = False
    for index in range(count):
        scores.append(Optional[Int](Int(found[index])) if settled[index] else None)
    return scores^
