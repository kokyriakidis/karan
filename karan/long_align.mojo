"""
A long query, an assembled contig or a long read, aligned to a reference as minimap2 2.28 aligns it (`map.c`,
`hit.c`, `align.c`, `esterr.c`; MIT, Heng Li), from seeds the caller found: chains (see `chaining`), the primary and
secondary chains chosen, each chain aligned base by base and the alignments ranked again.

What minimap2 does after seeding is ported for its results, choices among equals included, so that where a gap
lands, a copy-number difference in a tandem array above all, is where minimap2 puts it:

- chaining by `mg_lchain_dp` (reads) or `mg_lchain_rmq` (assemblies), then the chains re-chained through gaps up
  to `bw_long` (minimap2's long join); chains ranked by score, ties by minimap2's hash of the query's name, length
  and first anchor (`mm_gen_regs`); primaries and secondaries by query overlap (`mm_set_parent`, `mm_select_sub`),
  secondaries on the other strand kept unless their estimated divergence is far above their primary's
  (`mm_est_err`);
- each chain aligned as `mm_align1` aligns it: bad ends and bad seeds left out (`mm_fix_bad_ends`,
  `mm_filter_bad_seeds`, `mm_filter_bad_seeds_alt`), the left end extended with Z-drop and end bonus, the stretches
  between anchors filled globally in a band of `1.5 bw_long + 1` (or the gap itself across a long join) by
  `karan.ksw2.ksw_extd2`, minimap2's own `ksw_extd2_sse` byte for byte, the Z-drop tested on each fill's CIGAR and
  the fill redone exactly where it drops, a fill that drops splitting the chain into two alignments, and the right
  end extended; an inversion between two pieces of a split aligned too (`mm_align1_inv`);
- each CIGAR's indels shifted left and adjacent insertions and deletions merged (`mm_fix_cigar`), the alignment
  scored with log gaps (`mm_update_extra`), filtered, re-ranked (`mm_update_dp_max`, `mm_hit_sort`), primaries
  chosen again and mapping qualities given (`mm_set_mapq`).

Seeds come from the caller (a k-mer index, minimizers, a graph walk); minimap2's own come from its minimizer index,
and a caller after minimap2's alignments exactly gives the same: its (w, k) minimizers, those above its occurrence
cutoffs left out, and the tandem flag (a query minimizer equal to its neighbour's). Unlike minimap2, one call
aligns to one reference sequence, and no splicing, short-read pairing or homopolymer-compressed seeds.
`ksw_extz2_sse`, which minimap2 runs when the two gap pieces are equal, is not ported: such costs run
`ksw_extd2` with equal pieces, the same scores, its own choices among equal alignments.

The port is laid out as minimap2's files are, each function named after the one it ports, so a difference from
minimap2 is looked up by name:

| module | minimap2 | holds |
| :-- | :-- | :-- |
| `long_types` | `minimap.h` | `Seed`, `LongPreset`, `LongAlignment`, `LongChain`, letter codes, the name hash |
| `chaining` | `lchain.c` | `mg_lchain_dp`, `mg_lchain_rmq`, the backtrack |
| `long_regions` | `hit.c`, `esterr.c` | regions from chains, parents and secondaries, divergence, filters, mapping quality |
| `long_fill` | `align.c` | `mm_align1` and `mm_align1_inv`: end extensions, gap filling, Z-drop, CIGAR fixing |
| `long_align` | `map.c` | `LongAligner`: the stages in order |
"""

from std.atomic import Atomic
from std.memory import unsafe_memcpy

from .chaining import (
    SEED_TANDEM,
    ChainSet,
    ChainSpace,
    Packed,
    chain_dp_into,
    chain_rmq_into,
    radix_sort_128x,
)
from .ksw2 import KswBuffers, KswResult
from .long_fill import align1, align1_inv, gen_mat_into, revcomp_into
from .common import next_share, spread, thread_count
from .errors import AlignmentError, ErrorKind
from .long_regions import (
    Region,
    est_err,
    filter_regs,
    filter_strand_retained,
    gen_regs,
    hit_sort,
    select_sub,
    set_mapq,
    set_parent,
    set_sam_pri,
    trace_regions,
    update_dp_max,
    wang32,
)
from .long_types import (
    CIGAR_DELETION,
    CIGAR_INSERTION,
    CIGAR_MATCH,
    LONG_TRACE,
    LongAlignment,
    LongChain,
    LongPreset,
    Seed,
    check_inputs,
    check_seeds,
    encode_nt4,
    name_hash,
    trace,
)


def trace_chains(stage: StaticString, a: List[Packed], u: List[UInt64]):
    """Each chain's trace line: its score, anchors, strand and its first and last anchors' ends (reference, query on
    the chain's strand)."""
    comptime if LONG_TRACE:
        var k = 0
        for index in range(len(u)):
            var count = Int(u[index] & 0xFFFFFFFF)
            var first = a[k]
            var last = a[k + count - 1]
            trace(
                String(
                    t"{stage}\tchain={index}\tscore={Int(u[index] >> 32)}\tcnt={count}\t"
                    t"{'-' if first.reverse() else '+'}\tfirst={first.reference_end()},{first.query_end()}\t"
                    t"last={last.reference_end()},{last.query_end()}"
                )
            )
            k += count


@always_inline
def _pack_and_collect_minimizers(
    qlen: Int,
    seeds: Span[Seed, _],
    mut input_order: List[Tuple[Int, Int, Int]],
    mut packed: List[Packed],
    mut mini: List[UInt64],
    mut mini_pos: List[UInt64],
):
    """Pack seeds in minimap2's `collect_seed_hits` order, radix-sort by `x`, and deduplicate `mini_pos`."""
    var n_seeds = len(seeds)
    # collect_seed_hits' input: the query's minimizers by position, each one's hits in the index's order, by
    # reference position; then minimap2's radix sort by x, which orders equal ones its own way.
    input_order.resize(unsafe_uninit_length=n_seeds)
    var order_ptr = input_order.unsafe_ptr()
    var seeds_ptr = seeds.unsafe_ptr()
    for index in range(n_seeds):
        var s = seeds_ptr[unsafe_offset=index]
        order_ptr[unsafe_offset=index] = (s.query, s.reference, index)
    sort(Span(input_order))
    packed.resize(unsafe_uninit_length=n_seeds)
    mini.resize(unsafe_uninit_length=n_seeds)
    var packed_ptr = packed.unsafe_ptr()
    var mini_ptr = mini.unsafe_ptr()
    for i in range(n_seeds):
        var s = seeds_ptr[unsafe_offset=order_ptr[unsafe_offset=i][2]]
        var span = UInt64(s.span & 0xFF)
        var x = UInt64(s.reference + s.span - 1)
        var y = span << 32
        var fwd_end = UInt64(s.query + s.span - 1)
        if s.reverse:
            x |= UInt64(1) << 63
            y |= UInt64(qlen - s.query - 1)
        else:
            y |= fwd_end
        if s.tandem:
            y |= SEED_TANDEM
        packed_ptr[unsafe_offset=i] = Packed(x, y)
        # Pack (fwd_end << 32) | span so default UInt64 sort matches (pos, span) order.
        mini_ptr[unsafe_offset=i] = (fwd_end << 32) | span

    radix_sort_128x(packed)

    # The query's seeded minimizers, by position, once each (mm_collect_matches' mini_pos).
    sort(Span(mini))
    if n_seeds > 0:
        mini_pos.reserve(n_seeds)
        var first = mini_ptr[unsafe_offset=0]
        var last_pos = first >> 32
        mini_pos.append(((first & 0xFFFFFFFF) << 32) | last_pos)
        for i in range(1, n_seeds):
            var value = mini_ptr[unsafe_offset=i]
            var pos = value >> 32
            if pos != last_pos:
                mini_pos.append(((value & 0xFFFFFFFF) << 32) | pos)
                last_pos = pos


def _maybe_long_join(
    qlen: Int,
    preset: LongPreset,
    pen_gap: Float32,
    pen_skip: Float32,
    mut a: List[Packed],
    mut packed: List[Packed],
    mut chains_u: List[UInt64],
    mut chain_space: ChainSpace,
):
    """Re-chain across gaps up to `bw_long` when minimap2's long-join condition triggers."""
    if preset.bw_long <= preset.bw or not preset.long_join or len(chains_u) <= 1:
        return
    var st = Int(a[0].query_end())
    var en = Int(a[Int(chains_u[0] & 0xFFFFFFFF) - 1].query_end())
    if qlen - (en - st) <= preset.rmq_rescue_size and Float32(en - st) <= Float32(qlen) * preset.rmq_rescue_ratio:
        return
    radix_sort_128x(a)
    # Reuse `packed` as the destination so input `a` and output never alias.
    chain_rmq_into(
        Int32(preset.max_gap),
        Int32(preset.rmq_inner_dist),
        Int32(preset.bw_long),
        preset.max_chain_skip,
        preset.rmq_size_cap,
        preset.min_cnt,
        Int32(preset.min_chain_score),
        pen_gap,
        pen_skip,
        a,
        chain_space,
        packed,
        chains_u,
    )
    swap(a, packed)
    trace_chains("long_join", a, chains_u)


def chain_seeds(
    reference_length: Int,
    qlen: Int,
    seeds: Span[Seed, _],
    preset: LongPreset,
    name_hash: UInt32,
    mut regs: List[Region],
    mut a: List[Packed],
    mut chains_u: List[UInt64],
    mut input_order: List[Tuple[Int, Int, Int]],
    mut packed: List[Packed],
    mut mini: List[UInt64],
    mut mini_pos: List[UInt64],
    mut chain_space: ChainSpace,
):
    """Minimap2's `mm_map_frag` up to its alignment: the seeds chained, re-chained across long gaps, the chains
    ranked, primaries chosen, and secondaries on the other strand filtered by divergence."""
    regs.clear()
    a.clear()
    chains_u.clear()
    input_order.clear()
    packed.clear()
    mini.clear()
    mini_pos.clear()
    _pack_and_collect_minimizers(qlen, seeds, input_order, packed, mini, mini_pos)

    var pen_gap = Float32(Float64(preset.chain_gap_scale) * 0.01 * Float64(preset.k))
    var pen_skip = Float32(Float64(preset.chain_skip_scale) * 0.01 * Float64(preset.k))
    var max_chain_gap_ref = preset.max_gap_ref if preset.max_gap_ref > 0 else preset.max_gap
    if preset.rmq:
        chain_rmq_into(
            Int32(preset.max_gap),
            Int32(preset.rmq_inner_dist),
            Int32(preset.bw),
            preset.max_chain_skip,
            preset.rmq_size_cap,
            preset.min_cnt,
            Int32(preset.min_chain_score),
            pen_gap,
            pen_skip,
            packed,
            chain_space,
            a,
            chains_u,
        )
        trace_chains("mg_lchain_rmq", a, chains_u)
    else:
        chain_dp_into(
            Int32(max_chain_gap_ref),
            Int32(preset.max_gap),
            Int32(preset.bw),
            preset.max_chain_skip,
            preset.max_chain_iter,
            preset.min_cnt,
            Int32(preset.min_chain_score),
            pen_gap,
            pen_skip,
            packed,
            chain_space,
            a,
            chains_u,
        )
        trace_chains("mg_lchain_dp", a, chains_u)
    _maybe_long_join(qlen, preset, pen_gap, pen_skip, a, packed, chains_u, chain_space)
    var hash = wang32(name_hash ^ (wang32(UInt32(qlen)) + wang32(11)))
    var tmp_a = List[Packed]()
    var tmp_u = List[UInt64]()
    swap(tmp_a, a)
    swap(tmp_u, chains_u)
    var chains = ChainSet(tmp_a^, tmp_u^)
    regs = gen_regs(hash, qlen, chains)
    trace_regions("mm_gen_regs", regs)
    set_parent(regs, preset.mask_level, preset.mask_len, preset.match_score * 2 + preset.mismatch)
    select_sub(regs, preset.pri_ratio, preset.k * 2, preset.best_n, True, Int(Float64(preset.max_gap) * 0.8))
    est_err(qlen, reference_length, regs, chains.a, mini_pos)
    filter_strand_retained(regs)
    trace_regions("mm_filter_strand_retained", regs)
    swap(a, chains.a)
    swap(chains_u, chains.u)


struct LongAligner(Movable):
    """One thread's long-query aligner: KSW2's memory, kept from call to call.

    ```mojo
    from karan import LongAligner, LongPreset, Seed, encode_nt4

    var reference = encode_nt4(reference_text.as_bytes())
    var query = encode_nt4(contig_text.as_bytes())
    var seeds: List[Seed] = ...  # the caller's exact matches, e.g. shared (w, k) minimizers
    var aligner = LongAligner()
    for hit in aligner.align(Span(reference), Span(query), Span(seeds), LongPreset.dipcall()):
        print(hit.reference_start, hit.reference_end, hit.cigar_string())
    ```"""

    var buf: KswBuffers
    var ez: KswResult
    var regs: List[Region]
    var a: List[Packed]
    var chains_u: List[UInt64]
    var qseq0: List[UInt8]
    var by_start: List[Tuple[Int, Int]]
    var squeezed: List[Packed]
    var input_order: List[Tuple[Int, Int, Int]]
    var packed: List[Packed]
    var mini: List[UInt64]
    var mini_pos: List[UInt64]
    var chain_space: ChainSpace
    var qrev: List[UInt8]
    var trev: List[UInt8]
    var mat: List[Int8]

    def __init__(out self):
        self.buf = KswBuffers()
        self.ez = KswResult()
        self.regs = List[Region]()
        self.a = List[Packed]()
        self.chains_u = List[UInt64]()
        self.qseq0 = List[UInt8]()
        self.by_start = List[Tuple[Int, Int]]()
        self.squeezed = List[Packed]()
        self.input_order = List[Tuple[Int, Int, Int]]()
        self.packed = List[Packed]()
        self.mini = List[UInt64]()
        self.mini_pos = List[UInt64]()
        self.chain_space = ChainSpace()
        self.qrev = List[UInt8]()
        self.trev = List[UInt8]()
        self.mat = List[Int8]()

    def _clear_scratch(mut self):
        """Clear all per-query scratch lists while keeping their allocations."""
        self.regs.clear()
        self.a.clear()
        self.chains_u.clear()
        self.qseq0.clear()
        self.by_start.clear()
        self.squeezed.clear()
        self.input_order.clear()
        self.packed.clear()
        self.mini.clear()
        self.mini_pos.clear()
        self.qrev.clear()
        self.trev.clear()

    def chains(
        mut self,
        reference_length: Int,
        query_length: Int,
        seeds: ImmSpan[Seed, _],
        preset: LongPreset,
        name_hash: UInt32 = 0,
    ) raises AlignmentError -> List[LongChain]:
        """The chains minimap2 would go on to align, best first, without aligning them: the seeds chained and
        re-chained, primaries and secondaries chosen. Raises as `align` does, on the preset or a seed past either
        length."""
        self._clear_scratch()
        preset.check()
        check_seeds(reference_length, query_length, seeds)
        if query_length == 0 or reference_length == 0 or len(seeds) == 0:
            return List[LongChain]()
        chain_seeds(
            reference_length,
            query_length,
            seeds,
            preset,
            name_hash,
            self.regs,
            self.a,
            self.chains_u,
            self.input_order,
            self.packed,
            self.mini,
            self.mini_pos,
            self.chain_space,
        )
        var out = List[LongChain](capacity=len(self.regs))
        for r in self.regs:
            out.append(LongChain(r.qs, r.qe, r.rs, r.re, r.rev, r.score, r.cnt, r.id == r.parent))
        return out^

    @always_inline
    def _build_qseq0(mut self, query: ImmSpan[UInt8, _]):
        """Populate `self.qseq0` with the forward query followed by its reverse complement."""
        var qlen = len(query)
        self.qseq0.resize(unsafe_uninit_length=2 * qlen)
        if qlen > 0:
            var qseq0_ptr = self.qseq0.unsafe_ptr()
            var q_ptr = query.unsafe_ptr()
            unsafe_memcpy(dest=qseq0_ptr, src=q_ptr, count=qlen)
            revcomp_into(qseq0_ptr.unsafe_offset(qlen), q_ptr, qlen)

    @always_inline
    def _squeeze_anchors(mut self):
        """`mm_squeeze_a`: lay the regions' anchors one after another in the order of their starts."""
        var n_regs = len(self.regs)
        self.by_start.resize(unsafe_uninit_length=n_regs)
        var by_start_ptr = self.by_start.unsafe_ptr()
        for index in range(n_regs):
            by_start_ptr[unsafe_offset=index] = (self.regs[index].as_, index)
        sort(Span(self.by_start))
        var a_ptr = self.a.unsafe_ptr()
        var total = 0
        for entry in self.by_start:
            total += self.regs[entry[1]].cnt
        self.squeezed.resize(unsafe_uninit_length=total)
        var dst_ptr = self.squeezed.unsafe_ptr()
        var offset = 0
        for entry in self.by_start:
            var reg_idx = entry[1]
            var cnt = self.regs[reg_idx].cnt
            if cnt > 0:
                unsafe_memcpy(
                    dest=dst_ptr.unsafe_offset(offset),
                    src=a_ptr.unsafe_offset(self.regs[reg_idx].as_),
                    count=cnt,
                )
            self.regs[reg_idx].as_ = offset
            offset += cnt
        swap(self.a, self.squeezed)

    @always_inline
    def _align_regions(
        mut self,
        reference: ImmSpan[UInt8, _],
        qlen: Int,
        preset: LongPreset,
    ) raises AlignmentError:
        """Align each chain region with `align1` and split inversions with `align1_inv`."""
        var i = 0
        while i < len(self.regs):
            var r2 = align1(
                self.buf,
                self.ez,
                preset,
                reference,
                Span(self.qseq0),
                qlen,
                self.regs[i],
                self.a,
                self.mat,
                self.qrev,
                self.trev,
            )
            if r2.cnt > 0:
                self.regs.insert(i + 1, r2^)
            if i > 0 and self.regs[i].split_inv and preset.inversions:
                var inv = align1_inv(
                    self.buf,
                    self.ez,
                    preset,
                    reference,
                    Span(self.qseq0),
                    qlen,
                    self.regs[i - 1],
                    self.regs[i],
                    self.mat,
                    self.qrev,
                    self.trev,
                )
                if inv:
                    self.regs.insert(i + 1, inv.take())
                    i += 1
            i += 1

    @always_inline
    def _collect_alignments(mut self) -> List[LongAlignment]:
        """Materialize public `LongAlignment` records for all regions with aligned output."""
        var out = List[LongAlignment](capacity=len(self.regs))
        for i in range(len(self.regs)):
            ref r = self.regs[i]
            if not r.has_p:
                continue
            var cigar = List[UInt32]()
            swap(cigar, r.cigar)
            out.append(
                LongAlignment(
                    r.qs,
                    r.qe,
                    r.rs,
                    r.re,
                    r.rev,
                    cigar^,
                    r.score,
                    r.subsc,
                    r.dp_score,
                    r.dp_max0,
                    r.mapq,
                    r.mlen,
                    r.blen,
                    r.id == r.parent,
                    r.id == r.parent and not r.sam_pri,
                    r.inv,
                )
            )
        return out^

    def align(
        mut self,
        reference: ImmSpan[UInt8, _],
        query: ImmSpan[UInt8, _],
        seeds: ImmSpan[Seed, _],
        preset: LongPreset,
        name_hash: UInt32 = 0,
        repeat_length: Int = 0,
    ) raises AlignmentError -> List[LongAlignment]:
        """The query's alignments to the reference as minimap2 makes them from these seeds, best first: primaries,
        then secondaries within `pri_ratio` of theirs. The sequences are minimap2's codes (`encode_nt4`); seeds
        hold forward-strand query positions. `name_hash` (`name_hash(query_name)`) breaks ties among equal chains
        as minimap2 breaks them for that name; `repeat_length`, the query letters under seeds left out as too
        frequent (minimap2's `rep_len`), lowers mapping qualities as minimap2's does.

        Raises an `AlignmentError` on a preset minimap2 refuses (`LongPreset.check`), a sequence longer than
        2^31 - 1 letters, a seed outside 1 to 255 letters inside both sequences, or a byte other than the codes 0 to 4
        in the query or in the stretch of the reference an alignment reads."""
        self._clear_scratch()
        preset.check()
        check_inputs(len(reference), query, seeds)
        var qlen = len(query)
        comptime if LONG_TRACE:
            trace(String(t"query\tqlen={qlen}\treference={len(reference)}\tseeds={len(seeds)}\tname_hash={name_hash}"))
        if qlen == 0 or len(reference) == 0 or len(seeds) == 0:
            return List[LongAlignment]()
        chain_seeds(
            len(reference),
            qlen,
            seeds,
            preset,
            name_hash,
            self.regs,
            self.a,
            self.chains_u,
            self.input_order,
            self.packed,
            self.mini,
            self.mini_pos,
            self.chain_space,
        )
        if len(self.regs) == 0:
            return List[LongAlignment]()
        self._build_qseq0(query)
        gen_mat_into(preset.match_score, preset.mismatch, preset.ambiguous, self.mat)
        self._squeeze_anchors()
        self._align_regions(reference, qlen, preset)
        trace_regions("mm_align1", self.regs)
        filter_regs(self.regs, preset, qlen)
        if qlen >= preset.rank_min_len:
            update_dp_max(qlen, self.regs, preset.rank_frac, preset.match_score, preset.mismatch)
            trace_regions("mm_update_dp_max", self.regs)
            filter_regs(self.regs, preset, qlen)
        hit_sort(self.regs)
        set_parent(self.regs, preset.mask_level, preset.mask_len, preset.match_score * 2 + preset.mismatch)
        select_sub(self.regs, preset.pri_ratio, preset.k * 2, preset.best_n, False, Int(Float64(preset.max_gap) * 0.8))
        _ = set_sam_pri(self.regs)
        set_mapq(self.regs, preset.min_chain_score, preset.match_score, repeat_length)
        trace_regions("mm_set_mapq", self.regs)
        return self._collect_alignments()

    @staticmethod
    def align_batch(
        reference: Span[UInt8, _],
        queries: List[List[UInt8]],
        seeds: List[List[Seed]],
        preset: LongPreset,
        name_hashes: List[UInt32] = List[UInt32](),
        repeat_lengths: List[Int] = List[Int](),
        threads: Int = 1,
    ) raises AlignmentError -> List[List[LongAlignment]]:
        """Aligns a batch of long queries against `reference` in parallel across `threads` CPU threads,
        maintaining byte-for-byte parity with serial `LongAligner.align`.

        Queries are scheduled longest-first (`len(query) + len(seeds)`) with dynamic `next_share` work-stealing,
        and each worker thread reuses its own `LongAligner` (`KswBuffers` and `KswResult`). If any query raises,
        the error raised is the earliest one in input order."""
        preset.check()
        var count = len(queries)
        if len(seeds) != count:
            raise AlignmentError(ErrorKind.INVALID_ARGUMENT, "align_batch: queries and seeds differ in length")
        if len(name_hashes) != 0 and len(name_hashes) != count:
            raise AlignmentError(ErrorKind.INVALID_ARGUMENT, "align_batch: name_hashes length mismatch")
        if len(repeat_lengths) != 0 and len(repeat_lengths) != count:
            raise AlignmentError(ErrorKind.INVALID_ARGUMENT, "align_batch: repeat_lengths length mismatch")
        var results = List[List[LongAlignment]](capacity=count)
        for _ in range(count):
            results.append(List[LongAlignment]())
        if count == 0:
            return results^
        var workers = thread_count(threads, count)
        if workers <= 1:
            var aligner = LongAligner()
            for index in range(count):
                var nh = name_hashes[index] if len(name_hashes) > 0 else UInt32(0)
                var rl = repeat_lengths[index] if len(repeat_lengths) > 0 else 0
                results[index] = aligner.align(reference, Span(queries[index]), Span(seeds[index]), preset, nh, rl)
            return results^
        # Longest-first work-stealing schedule across workers.
        var keys = List[Int](capacity=count)
        for index in range(count):
            var work = min(len(queries[index]) + len(seeds[index]), Int(Int32.max))
            keys.append(((Int(Int32.max) - work) << 32) | index)
        sort(keys)
        var order = List[Int](capacity=count)
        for key in keys:
            order.append(key & ((1 << 32) - 1))
        var out = results.unsafe_ptr()
        var failed = List[Bool](length=count, fill=False)
        var failed_ptr = failed.unsafe_ptr()
        var taken = Atomic[Int64](0)
        var has_hashes = len(name_hashes) > 0
        var has_repeats = len(repeat_lengths) > 0

        def worker(
            slot: Int,
        ) {
            mut taken,
            imm reference,
            imm queries,
            imm seeds,
            imm preset,
            imm name_hashes,
            imm repeat_lengths,
            imm has_hashes,
            imm has_repeats,
            imm order,
            imm count,
            imm workers,
            imm out,
            imm failed_ptr,
        }:
            """Each worker owns one reusable LongAligner and steals reads longest-first."""
            var aligner = LongAligner()
            var last = 0
            while True:
                var share = next_share(taken, count, workers, last)
                if share[0] >= count:
                    return
                for pos in range(share[0], share[1]):
                    var index = order[pos]
                    var nh = name_hashes[index] if has_hashes else UInt32(0)
                    var rl = repeat_lengths[index] if has_repeats else 0
                    try:
                        out[unsafe_offset=index] = aligner.align(
                            reference, Span(queries[index]), Span(seeds[index]), preset, nh, rl
                        )
                    except:
                        failed_ptr[unsafe_offset=index] = True

        spread(worker, workers, workers)
        for index in range(count):
            if failed[index]:
                var aligner = LongAligner()
                var nh = name_hashes[index] if has_hashes else UInt32(0)
                var rl = repeat_lengths[index] if has_repeats else 0
                results[index] = aligner.align(reference, Span(queries[index]), Span(seeds[index]), preset, nh, rl)
        return results^
