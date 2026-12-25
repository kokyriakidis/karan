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

from .common import FIRST_SENTINEL, SECOND_SENTINEL
from .lane_local import LocalCosts, lane_local_scores
from .lanes import SpanTexts, StringTexts, holds_sentinel
from .modes import Alignment, Costs


@fieldwise_init
struct Hit(Copyable, Movable, Writable):
    """One reference's result in a search: its place in the list searched, its best score (minus its
    least cost for a mode with no reward), and its alignment when asked for."""

    var index: Int
    var score: Int
    var alignment: Optional[Alignment]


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
    var query_bytes = query.as_bytes()
    if holds_sentinel(query_bytes.unsafe_ptr(), len(query_bytes)):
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
    for index in range(count):
        scores.append(Optional[Int](Int(found[index])) if settled[index] else None)
    return scores^
