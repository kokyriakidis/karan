"""
The edit distance of a batch of pairs on the GPU: one thread a pair, each running Myers' bit-vector
recurrence over its pair, as Hyyrö's blocks and Edlib's `calculateBlock` write it for patterns longer
than a word.

The shorter sequence of each pair is the pattern, its letters down the bits of up to
`MAX_PATTERN_WORDS` words, and the longer one the text, a column a step. The host builds each pair's
match vectors, one row of words for each symbol the pattern holds and one, empty, for every other,
and codes the text by the same symbols; a thread then reads only its own pair's rows and text. The
pairs go out in the batch's own order, so a warp whose pairs differ in length runs as long as its
longest. A pair whose pattern is longer stays on the host (see `api.distances`).
"""

from std.math import ceildiv

from max.gpu import global_idx

from .common import DeviceScope, allocate, spread, zeroed

comptime MAX_PATTERN_WORDS = 64
"""Words of the longest pattern a thread holds, 4,096 letters: its two vectors stay in its own memory."""

comptime THREADS_PER_BLOCK = 128
"""Threads, and so pairs, a block carries."""


def myers_kernel[
    MAX_WORDS: Int = MAX_PATTERN_WORDS
](
    rows: ImmPointer[UInt64, MutAnyOrigin],
    row_offsets: ImmPointer[Int64, MutAnyOrigin],
    words_of: ImmPointer[Int32, MutAnyOrigin],
    lengths: ImmPointer[Int32, MutAnyOrigin],
    text: ImmPointer[UInt8, MutAnyOrigin],
    text_offsets: ImmPointer[Int64, MutAnyOrigin],
    results: MutPointer[Int32, MutAnyOrigin],
    pairs: Int32,
):
    """Pair `global_idx.x`'s edit distance into `results`: its pattern of `lengths` letters in
    `words_of` words (at most `MAX_WORDS`), its match rows from `row_offsets`, a symbol's row of words at
    the symbol's code times the words, and its text's codes between two `text_offsets`. The pattern's
    whole first column costs its letters, and each text letter one more on the top row, a global
    alignment's borders."""
    var pair = global_idx.x
    if pair >= Int(pairs):
        return
    var words = Int(words_of[unsafe_offset=pair])
    var length = Int(lengths[unsafe_offset=pair])
    var base = Int(row_offsets[unsafe_offset=pair])
    var last_bit = UInt64((length - 1) % 64)
    var positive = Array[UInt64, MAX_WORDS](fill=~UInt64(0))
    var negative = Array[UInt64, MAX_WORDS](fill=UInt64(0))
    var score = length
    for position in range(Int(text_offsets[unsafe_offset=pair]), Int(text_offsets[unsafe_offset=pair + 1])):
        var row = base + Int(text[unsafe_offset=position]) * words
        # The top row's cell grows by one a column: a horizontal step of +1 into the first word.
        var carry = 1
        for word in range(words):
            var equal = rows[unsafe_offset=row + word]
            var vertical_plus = positive[word]
            var vertical_minus = negative[word]
            # The step into this word's top from the word above, -1, 0 or +1.
            var carry_negative = UInt64(1) if carry < 0 else UInt64(0)
            var carry_positive = UInt64(1) if carry > 0 else UInt64(0)
            var crossing = equal | vertical_minus
            equal |= carry_negative
            var horizontal = (((equal & vertical_plus) + vertical_plus) ^ vertical_plus) | equal
            var plus = vertical_minus | ~(horizontal | vertical_plus)
            var minus = vertical_plus & horizontal
            # The step out of its bottom: the last word's at the pattern's last letter.
            var bit = last_bit if word == words - 1 else UInt64(63)
            carry = Int((plus >> bit) & 1) - Int((minus >> bit) & 1)
            plus = (plus << 1) | carry_positive
            minus = (minus << 1) | carry_negative
            positive[word] = minus | ~(crossing | plus)
            negative[word] = plus & crossing
        score += carry
    results[unsafe_offset=pair] = Int32(score)


def _order_pairs(patterns: List[String], texts: List[String]) -> List[Int]:
    """Orders pairs by `(text_length, pattern_words)` so every 32-thread warp runs matched lengths."""
    var pairs = len(patterns)
    var order = List[Int](capacity=pairs)
    if pairs <= 32:
        for pair in range(pairs):
            order.append(pair)
        return order^
    var keys = List[Int](capacity=pairs)
    for pair in range(pairs):
        var tlen = min(texts[pair].byte_length(), (1 << 24) - 1)
        var words = ceildiv(patterns[pair].byte_length(), 64)
        keys.append((tlen << 39) | (words << 32) | pair)
    sort(keys)
    for key in keys:
        order.append(key & ((1 << 32) - 1))
    return order^


@always_inline
def _count_pattern_symbols(pattern: ImmSpan[UInt8, _]) -> Int:
    """Number of distinct byte values in `pattern`."""
    var seen = SIMD[DType.uint64, 4](0)
    var count = 0
    for letter in pattern:
        var lane = Int(letter) // 64
        var bit = UInt64(1) << UInt64(Int(letter) % 64)
        if seen[lane] & bit == 0:
            seen[lane] |= bit
            count += 1
    return count


def _count_symbols(patterns: List[String], order: List[Int], workers: Int) -> List[Int]:
    """Counts distinct symbols in each ordered pair; inline when `workers == 1`."""
    var pairs = len(order)
    var symbols = List[Int](length=pairs, fill=0)
    var order_ptr = order.unsafe_ptr()
    var counts = symbols.unsafe_ptr()
    if workers <= 1:
        for slot in range(pairs):
            counts[unsafe_offset=slot] = _count_pattern_symbols(patterns[order_ptr[unsafe_offset=slot]].as_bytes())
        return symbols^
    var chunks = max(min(pairs, workers * 8), 1)

    def count_chunk(chunk: Int) {imm patterns, imm order_ptr, imm counts, imm pairs, imm chunks}:
        for slot in range(pairs * chunk // chunks, pairs * (chunk + 1) // chunks):
            counts[unsafe_offset=slot] = _count_pattern_symbols(patterns[order_ptr[unsafe_offset=slot]].as_bytes())

    spread(count_chunk, chunks, workers)
    return symbols^


def _fill_host_buffers(
    patterns: List[String],
    texts: List[String],
    order: List[Int],
    symbols: List[Int],
    ro_ptr: MutPointer[Int64, MutUntrackedOrigin],
    to_ptr: MutPointer[Int64, MutUntrackedOrigin],
    w_ptr: MutPointer[Int32, MutUntrackedOrigin],
    rows_at: MutPointer[UInt64, MutUntrackedOrigin],
    text_at: MutPointer[UInt8, MutUntrackedOrigin],
    workers: Int,
):
    """Fills page-locked match rows and text codes across `workers`, inline when `workers == 1`."""
    var pairs = len(order)
    var order_ptr = order.unsafe_ptr()
    var counts = symbols.unsafe_ptr()
    if workers <= 1:
        for slot in range(pairs):
            fill_pair(
                order_ptr[unsafe_offset=slot],
                Int(ro_ptr[unsafe_offset=slot]),
                Int(to_ptr[unsafe_offset=slot]),
                Int(w_ptr[unsafe_offset=slot]),
                counts[unsafe_offset=slot],
                patterns,
                texts,
                rows_at,
                text_at,
            )
        return
    var chunks = max(min(pairs, workers * 8), 1)

    def fill_chunk(
        chunk: Int,
    ) {
        imm patterns,
        imm texts,
        imm order_ptr,
        imm rows_at,
        imm text_at,
        imm ro_ptr,
        imm to_ptr,
        imm w_ptr,
        imm counts,
        imm pairs,
        imm chunks,
    }:
        for slot in range(pairs * chunk // chunks, pairs * (chunk + 1) // chunks):
            fill_pair(
                order_ptr[unsafe_offset=slot],
                Int(ro_ptr[unsafe_offset=slot]),
                Int(to_ptr[unsafe_offset=slot]),
                Int(w_ptr[unsafe_offset=slot]),
                counts[unsafe_offset=slot],
                patterns,
                texts,
                rows_at,
                text_at,
            )

    spread(fill_chunk, chunks, workers)


def _enqueue_myers[
    MAX_WORDS: Int
](
    scope: DeviceScope,
    rows: MutPointer[UInt64, _],
    row_offsets: MutPointer[Int64, _],
    words_of: MutPointer[Int32, _],
    lengths: MutPointer[Int32, _],
    text: MutPointer[UInt8, _],
    text_offsets: MutPointer[Int64, _],
    results: MutPointer[Int32, _],
    pairs: Int,
) raises:
    scope.context.enqueue_function[myers_kernel[MAX_WORDS]](
        rows,
        row_offsets,
        words_of,
        lengths,
        text,
        text_offsets,
        results,
        Int32(pairs),
        grid_dim=ceildiv(pairs, THREADS_PER_BLOCK),
        block_dim=THREADS_PER_BLOCK,
    )


def _launch_myers_tiered(
    scope: DeviceScope,
    max_words: Int,
    rows: MutPointer[UInt64, _],
    row_offsets: MutPointer[Int64, _],
    words_of: MutPointer[Int32, _],
    lengths: MutPointer[Int32, _],
    text: MutPointer[UInt8, _],
    text_offsets: MutPointer[Int64, _],
    results: MutPointer[Int32, _],
    pairs: Int,
) raises:
    """Dispatches the smallest `myers_kernel` tier whose per-thread state covers `max_words`."""
    if max_words <= 4:
        _enqueue_myers[4](scope, rows, row_offsets, words_of, lengths, text, text_offsets, results, pairs)
    elif max_words <= 16:
        _enqueue_myers[16](scope, rows, row_offsets, words_of, lengths, text, text_offsets, results, pairs)
    else:
        _enqueue_myers[MAX_PATTERN_WORDS](
            scope, rows, row_offsets, words_of, lengths, text, text_offsets, results, pairs
        )


def device_edit_distances(
    scope: DeviceScope, patterns: List[String], texts: List[String], threads: Int = 1
) raises -> List[Int]:
    """Every pair's edit distance on the device, `patterns[i]` against `texts[i]`, each pattern of one
    to `64 * MAX_PATTERN_WORDS` letters, ordered by `(text_length, pattern_words)` so every warp's threads
    finish together, packed directly into page-locked host memory over `threads` threads."""
    var pairs = len(patterns)
    if pairs == 0:
        return List[Int]()
    var order = _order_pairs(patterns, texts)
    var workers = max(min(max(threads, 1), pairs // 2048), 1)
    var symbols = _count_symbols(patterns, order, workers)

    # Pack directly into page-locked host buffers for full-rate PCIe DMA.
    var host_row_offsets = scope.context.enqueue_create_host_buffer[DType.int64](pairs + 1)
    var host_text_offsets = scope.context.enqueue_create_host_buffer[DType.int64](pairs + 1)
    var host_words = scope.context.enqueue_create_host_buffer[DType.int32](pairs)
    var host_lengths = scope.context.enqueue_create_host_buffer[DType.int32](pairs)
    var ro_ptr = host_row_offsets.unsafe_ptr()
    var to_ptr = host_text_offsets.unsafe_ptr()
    var w_ptr = host_words.unsafe_ptr()
    var l_ptr = host_lengths.unsafe_ptr()
    var row_total = 0
    var text_total = 0
    var max_words = 0
    for slot in range(pairs):
        var pair = order[slot]
        var plen = patterns[pair].byte_length()
        var words = ceildiv(plen, 64)
        if words > max_words:
            max_words = words
        ro_ptr[unsafe_offset=slot] = Int64(row_total)
        to_ptr[unsafe_offset=slot] = Int64(text_total)
        w_ptr[unsafe_offset=slot] = Int32(words)
        l_ptr[unsafe_offset=slot] = Int32(plen)
        row_total += (symbols[slot] + 1) * words
        text_total += texts[pair].byte_length()
    ro_ptr[unsafe_offset=pairs] = Int64(row_total)
    to_ptr[unsafe_offset=pairs] = Int64(text_total)

    var host_rows = scope.context.enqueue_create_host_buffer[DType.uint64](max(row_total, 1))
    var host_text = scope.context.enqueue_create_host_buffer[DType.uint8](max(text_total, 1))
    _fill_host_buffers(
        patterns, texts, order, symbols, ro_ptr, to_ptr, w_ptr, host_rows.unsafe_ptr(), host_text.unsafe_ptr(), workers
    )

    var rows_buffer = allocate[DType.uint64](scope, max(row_total, 1))
    var offsets_buffer = allocate[DType.int64](scope, pairs + 1)
    var words_buffer = allocate[DType.int32](scope, pairs)
    var lengths_buffer = allocate[DType.int32](scope, pairs)
    var text_buffer = allocate[DType.uint8](scope, max(text_total, 1))
    var text_offsets_buffer = allocate[DType.int64](scope, pairs + 1)
    var results_buffer = zeroed[DType.int32](scope, pairs)
    var host_results = scope.context.enqueue_create_host_buffer[DType.int32](pairs)
    scope.context.enqueue_copy(rows_buffer, host_rows)
    scope.context.enqueue_copy(offsets_buffer, host_row_offsets)
    scope.context.enqueue_copy(words_buffer, host_words)
    scope.context.enqueue_copy(lengths_buffer, host_lengths)
    scope.context.enqueue_copy(text_buffer, host_text)
    scope.context.enqueue_copy(text_offsets_buffer, host_text_offsets)
    _launch_myers_tiered(
        scope,
        max_words,
        rows_buffer.unsafe_ptr(),
        offsets_buffer.unsafe_ptr(),
        words_buffer.unsafe_ptr(),
        lengths_buffer.unsafe_ptr(),
        text_buffer.unsafe_ptr(),
        text_offsets_buffer.unsafe_ptr(),
        results_buffer.unsafe_ptr(),
        pairs,
    )
    scope.context.enqueue_copy(host_results, results_buffer)
    scope.context.synchronize()
    var results = List[Int](length=pairs, fill=0)
    var out_ptr = host_results.unsafe_ptr()
    for slot in range(pairs):
        results[order[slot]] = Int(out_ptr[unsafe_offset=slot])
    return results^


def fill_pair(
    pair: Int,
    start: Int,
    text_start: Int,
    words: Int,
    symbol_count: Int,
    patterns: List[String],
    texts: List[String],
    rows_at: MutPointer[UInt64, _],
    text_at: MutPointer[UInt8, _],
):
    """One pair's match rows and its text's codes, in their places.

    Accumulates match rows in cached host memory before streaming write-only stores to `rows_at`,
    avoiding read-modify-write stalls on uncached/write-combined page-locked GPU buffers.
    """
    var pattern = patterns[pair].as_bytes()
    var codes = Array[Int16, 256](fill=-1)
    var count = 0
    for letter in pattern:
        if codes[Int(letter)] < 0:
            codes[Int(letter)] = Int16(count)
            count += 1
    var total_words = (symbol_count + 1) * words
    var active_words = count * words
    if total_words <= 64:
        var local = Array[UInt64, 64](fill=UInt64(0))
        for index in range(len(pattern)):
            var at = Int(codes[Int(pattern[index])]) * words + index // 64
            local[at] |= UInt64(1) << UInt64(index % 64)
        for offset in range(active_words):
            rows_at[unsafe_offset=start + offset] = local[offset]
        for offset in range(active_words, total_words):
            rows_at[unsafe_offset=start + offset] = UInt64(0)
    else:
        var local = List[UInt64](length=total_words, fill=UInt64(0))
        var local_ptr = local.unsafe_ptr()
        for index in range(len(pattern)):
            var at = Int(codes[Int(pattern[index])]) * words + index // 64
            local_ptr[unsafe_offset=at] |= UInt64(1) << UInt64(index % 64)
        for offset in range(total_words):
            rows_at[unsafe_offset=start + offset] = local_ptr[unsafe_offset=offset]
    var position = text_start
    for letter in texts[pair].as_bytes():
        var code = Int(codes[Int(letter)])
        text_at[unsafe_offset=position] = UInt8(count if code < 0 else code)
        position += 1
