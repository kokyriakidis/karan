"""
Byte-for-byte determinism suite across thread counts, execution paths, and devices.

Verifies exact equality of CIGARs, costs, scores, and start/end coordinates across:
- Thread counts 1 vs 4 vs 18 for `distances`, `alignments` (unit, linear, affine, two-piece,
  asymmetric deletions; global, infix, prefix, suffix, local, overlap, extension; KSW2/LEFT/RIGHT
  ties), non-uniform `Scoring` tables (`scores` and `alignments`), `search(..., aligned=True)`,
  forced `gotoh.linear_path` (`max_memory=1024` and direct `linear_path` call), and
  `LongAligner.align_batch` on `tests/data/long`.
- Execution paths: single-pair `align` vs warmed `Aligner.align` vs byte-span `align` vs batch
  `alignments` (and `distance` counterparts).
- GPU vs CPU parity (runtime-gated via `DeviceContext.number_of_devices()` and a live probe).
"""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from karan.cigar import text_of
from karan.wavefront import KEPT_BYTES
from karan import (
    Aligner,
    Alignment,
    Band,
    Costs,
    Hit,
    LongAligner,
    LongAlignment,
    LongPreset,
    Mode,
    Placement,
    Scoring,
    Seed,
    Ties,
    align,
    alignments,
    distance,
    distances,
    encode_nt4,
    name_hash,
    score,
    scores,
    search,
)
from karan.common import DeviceScope, SubstitutionDType, SymbolDType, UNKNOWN_SYMBOL, code_table
from karan.scoring import unknown_letters
from karan.device_edit import device_edit_distances
from karan.gotoh import AffineGapCosts, Rectangle, RowPath, linear_path
from max.gpu.host import DeviceContext
from mm2_seeds import Mm2Index, mm2_seeds

comptime LONG_DATA = "tests/data/long/"
comptime DNA = "ACGT"


def thread_counts() -> List[Int]:
    """Parallel thread counts compared against single-threaded execution."""
    return [4, 18]


# region Helpers


def lcg_next(mut state: UInt64) -> UInt64:
    """Deterministic LCG step."""
    state = state * 6364136223846793005 + 1442695040888963407
    return state


def make_dna(length: Int, mut state: UInt64) -> String:
    """Generates a deterministic DNA sequence of exact length."""
    if length == 0:
        return String()
    var bytes = List[UInt8](capacity=length)
    var alphabet = DNA.as_bytes()
    for _ in range(length):
        bytes.append(alphabet[Int(lcg_next(state) >> 62)])
    return String(unsafe_from_utf8=bytes)


def make_repeat_dna(length: Int, period: Int, mut state: UInt64) -> String:
    """Generates a tandem-repeat-rich DNA sequence to provoke alignment ties."""
    if length == 0:
        return String()
    var motif = make_dna(period, state)
    var motif_bytes = motif.as_bytes()
    var bytes = List[UInt8](capacity=length)
    for i in range(length):
        if i > 0 and i % 17 == 0:
            bytes.append(DNA.as_bytes()[Int(lcg_next(state) >> 62)])
        else:
            bytes.append(motif_bytes[i % period])
    return String(unsafe_from_utf8=bytes)


def mutate_dna(src: String, sub_pct: Int, indel_pct: Int, mut state: UInt64) -> String:
    """Deterministically mutates `src` with substitutions and short indels."""
    var src_bytes = src.as_bytes()
    var n = len(src_bytes)
    if n == 0:
        return String()
    var alphabet = DNA.as_bytes()
    var out = List[UInt8](capacity=n + 16)
    var i = 0
    while i < n:
        var roll = Int((lcg_next(state) >> 32) % 100)
        if roll < indel_pct // 2:
            # Deletion (1..3 bases)
            var dlen = 1 + Int((lcg_next(state) >> 48) % 3)
            i += dlen
            continue
        elif roll < indel_pct:
            # Insertion (1..3 bases)
            var ilen = 1 + Int((lcg_next(state) >> 48) % 3)
            for _ in range(ilen):
                out.append(alphabet[Int(lcg_next(state) >> 62)])
        var ch = src_bytes[i]
        if Int((lcg_next(state) >> 32) % 100) < sub_pct:
            var offset = 1 + Int((lcg_next(state) >> 60) % 3)
            var base = 0
            for b in range(4):
                if alphabet[b] == ch:
                    base = b
                    break
            ch = alphabet[(base + offset) % 4]
        out.append(ch)
        i += 1
    return String(unsafe_from_utf8=out)


def make_corpus() -> Tuple[List[String], List[String]]:
    """Builds a deterministic corpus spanning lengths 0..1500 and multiple divergence rates."""
    var state: UInt64 = 0xD1B54A32D192ED03
    var lengths: List[Int] = [0, 1, 13, 48, 120, 250, 480, 900, 1500]
    var refs = List[String]()
    var qs = List[String]()

    for length in lengths:
        # 1) Low divergence (~3% sub, ~2% indel)
        var r_low = make_dna(length, state)
        var q_low = mutate_dna(r_low, 3, 2, state)
        refs.append(r_low^)
        qs.append(q_low^)

        # 2) Moderate divergence (~12% sub, ~6% indel)
        var r_mid = make_dna(length, state)
        var q_mid = mutate_dna(r_mid, 12, 6, state)
        refs.append(r_mid^)
        qs.append(q_mid^)

        # 3) Repeat-rich / tie-heavy or high divergence (~25% sub, ~10% indel)
        var r_hi = make_repeat_dna(length, 5 if length > 5 else 2, state)
        var q_hi = mutate_dna(r_hi, 25, 10, state)
        refs.append(r_hi^)
        qs.append(q_hi^)

    # Add unequal-length infix/prefix/suffix/overlap friendly pairs.
    var long_ref = make_dna(480, state)
    var inner_q = mutate_dna(String(long_ref[byte=120:240]), 5, 4, state)
    refs.append(long_ref)
    qs.append(inner_q^)
    refs.append(String(long_ref[byte=0:250]))
    qs.append(mutate_dna(long_ref, 4, 2, state))
    refs.append(make_dna(120, state))
    qs.append(make_dna(0, state))
    refs.append(make_dna(0, state))
    qs.append(make_dna(13, state))

    return (refs^, qs^)


def non_uniform_scoring() raises -> Scoring:
    """A non-uniform 4x4 DNA substitution table with transition/transversion asymmetry."""
    var matrix: List[Scalar[SubstitutionDType]] = [
        4,
        -2,
        -1,
        -3,
        -2,
        5,
        -3,
        -1,
        -1,
        -3,
        4,
        -2,
        -3,
        -1,
        -2,
        5,
    ]
    return Scoring.tabulated(DNA, matrix^, -6, -2)


def encode_acgt(seq: String) -> List[Scalar[SymbolDType]]:
    """Encodes uppercase ACGT string into 0..3 symbol indices."""
    var bytes = seq.as_bytes()
    var out = List[Scalar[SymbolDType]](capacity=len(bytes))
    for i in range(len(bytes)):
        var ch = bytes[i]
        if ch == UInt8(ord("A")):
            out.append(0)
        elif ch == UInt8(ord("C")):
            out.append(1)
        elif ch == UInt8(ord("G")):
            out.append(2)
        else:
            out.append(3)
    return out^


def read_fasta(path: String) raises -> Tuple[List[String], List[List[UInt8]]]:
    """Reads FASTA records into parallel name and byte-sequence lists."""
    var names = List[String]()
    var seqs = List[List[UInt8]]()
    with open(path, "r") as f:
        for line in f.read().split("\n"):
            if line.byte_length() == 0:
                continue
            if line.startswith(">"):
                names.append(String(line[byte=1:].split(" ")[0]))
                seqs.append(List[UInt8]())
            else:
                seqs[len(seqs) - 1].extend(line.as_bytes())
    return (names^, seqs^)


def assert_same_alignment(got: Alignment, want: Alignment, label: String) raises:
    """Asserts byte-identical cost, score, CIGAR, and start/end coordinates."""
    assert_equal(got.cost, want.cost, String(label, " cost"))
    assert_equal(got.score, want.score, String(label, " score"))
    assert_equal(got.cigar, want.cigar, String(label, " cigar"))
    assert_equal(got.reference_start, want.reference_start, String(label, " reference_start"))
    assert_equal(got.reference_end, want.reference_end, String(label, " reference_end"))
    assert_equal(got.query_start, want.query_start, String(label, " query_start"))
    assert_equal(got.query_end, want.query_end, String(label, " query_end"))


def assert_same_long_alignment(got: LongAlignment, want: LongAlignment, label: String) raises:
    """Asserts byte-identical long-alignment fields and CIGAR."""
    assert_equal(got.query_start, want.query_start, String(label, " query_start"))
    assert_equal(got.query_end, want.query_end, String(label, " query_end"))
    assert_equal(got.reference_start, want.reference_start, String(label, " reference_start"))
    assert_equal(got.reference_end, want.reference_end, String(label, " reference_end"))
    assert_equal(got.reverse, want.reverse, String(label, " reverse"))
    assert_equal(got.cigar_string(), want.cigar_string(), String(label, " cigar"))
    assert_equal(got.chain_score, want.chain_score, String(label, " chain_score"))
    assert_equal(got.secondary_score, want.secondary_score, String(label, " secondary_score"))
    assert_equal(got.score, want.score, String(label, " score"))
    assert_equal(got.dp_max, want.dp_max, String(label, " dp_max"))
    assert_equal(got.mapq, want.mapq, String(label, " mapq"))
    assert_equal(got.matches, want.matches, String(label, " matches"))
    assert_equal(got.block_length, want.block_length, String(label, " block_length"))
    assert_equal(got.primary, want.primary, String(label, " primary"))
    assert_equal(got.supplementary, want.supplementary, String(label, " supplementary"))
    assert_equal(got.inversion, want.inversion, String(label, " inversion"))


def assert_same_hits(got: List[Hit], want: List[Hit], label: String) raises:
    """Asserts identical hit ordering, scores, and alignments."""
    assert_equal(len(got), len(want), String(label, " len"))
    for i in range(len(want)):
        var item_label = String(label, "[", i, "]")
        assert_equal(got[i].index, want[i].index, String(item_label, " index"))
        assert_equal(got[i].score, want[i].score, String(item_label, " score"))
        assert_true(Bool(got[i].alignment) == Bool(want[i].alignment), String(item_label, " has_alignment"))
        if want[i].alignment:
            assert_same_alignment(got[i].alignment.value(), want[i].alignment.value(), item_label)


def cigar_spans(cigar: String) -> Tuple[Int, Int]:
    """Computes (reference_span, query_span) consumed by a CIGAR string."""
    var bytes = cigar.as_bytes()
    var ref_span = 0
    var q_span = 0
    var num = 0
    for i in range(len(bytes)):
        var b = bytes[i]
        if b >= UInt8(ord("0")) and b <= UInt8(ord("9")):
            num = num * 10 + Int(b - UInt8(ord("0")))
        else:
            if b == UInt8(ord("=")) or b == UInt8(ord("X")) or b == UInt8(ord("M")):
                ref_span += num
                q_span += num
            elif b == UInt8(ord("D")):
                ref_span += num
            elif b == UInt8(ord("I")):
                q_span += num
            num = 0
    return (ref_span, q_span)


def cost_models() raises -> Tuple[List[String], List[Costs]]:
    """Returns the five cost models tested across thread counts and modes."""
    var names: List[String] = ["edit", "linear", "affine", "two_piece", "asym_del"]
    var models: List[Costs] = [
        Costs.edit(),
        Costs.linear(3, 2),
        Costs.affine(4, 6, 2),
        Costs.two_piece(4, 6, 2, 24, 1),
        Costs.affine(4, 5, 2).with_deletions(6, 1),
    ]
    return (names^, models^)


def free_end_modes() -> Tuple[List[String], List[Mode]]:
    """Returns modes with no match reward (valid for `distances` and `alignments`)."""
    var names: List[String] = ["GLOBAL", "INFIX", "PREFIX", "SUFFIX"]
    var modes: List[Mode] = [Mode.GLOBAL, Mode.INFIX, Mode.PREFIX, Mode.SUFFIX]
    return (names^, modes^)


def all_modes() raises -> Tuple[List[String], List[Mode]]:
    """Returns all seven alignment modes including scored modes."""
    var names: List[String] = ["GLOBAL", "INFIX", "PREFIX", "SUFFIX", "local(2)", "overlap(2)", "extension(2)"]
    var modes: List[Mode] = [
        Mode.GLOBAL,
        Mode.INFIX,
        Mode.PREFIX,
        Mode.SUFFIX,
        Mode.local(2),
        Mode.overlap(2),
        Mode.extension(2),
    ]
    return (names^, modes^)


def tie_rules() -> Tuple[List[String], List[Ties]]:
    """Returns all tie-breaking rules."""
    var names: List[String] = ["KSW2", "LEFT", "RIGHT"]
    var rules: List[Ties] = [Ties.KSW2, Ties.LEFT, Ties.RIGHT]
    return (names^, rules^)


def gpu_available() raises -> Bool:
    """Checks device count and runs a live probe before attempting GPU parity tests."""
    if DeviceContext.number_of_devices() <= 0:
        return False
    try:
        _ = score("AC", "CA", Scoring.dna(), Mode.GLOBAL, placement=Placement.on_gpu(0, 1))
        return True
    except:
        return False


# endregion Helpers


# region Determinism Tests


def test_distances_thread_determinism() raises:
    """`distances` matches byte-for-byte across 1, 4, and 18 threads for all cost models and free-end modes."""
    var corpus = make_corpus()
    ref refs = corpus[0]
    ref qs = corpus[1]
    var models = cost_models()
    var modes = free_end_modes()

    for c_idx in range(len(models[1])):
        for m_idx in range(len(modes[1])):
            var base = distances(refs, qs, models[1][c_idx], modes[1][m_idx], threads=1)
            for t in thread_counts():
                var got = distances(refs, qs, models[1][c_idx], modes[1][m_idx], threads=t)
                assert_equal(len(got), len(base))
                for i in range(len(base)):
                    assert_equal(
                        got[i],
                        base[i],
                        String("distances ", models[0][c_idx], " ", modes[0][m_idx], " t=", t, " pair=", i),
                    )


def test_alignments_thread_determinism() raises:
    """`alignments` matches byte-for-byte across 1, 4, and 18 threads for all costs, modes, and ties."""
    var corpus = make_corpus()
    ref refs = corpus[0]
    ref qs = corpus[1]
    var models = cost_models()
    var modes = all_modes()
    var ties = tie_rules()

    for c_idx in range(len(models[1])):
        for m_idx in range(len(modes[1])):
            for ti_idx in range(len(ties[1])):
                var base = alignments(refs, qs, models[1][c_idx], modes[1][m_idx], ties=ties[1][ti_idx], threads=1)
                for t in thread_counts():
                    var got = alignments(refs, qs, models[1][c_idx], modes[1][m_idx], ties=ties[1][ti_idx], threads=t)
                    assert_equal(len(got), len(base))
                    for i in range(len(base)):
                        assert_same_alignment(
                            got[i],
                            base[i],
                            String(
                                "alignments ",
                                models[0][c_idx],
                                " ",
                                modes[0][m_idx],
                                " ",
                                ties[0][ti_idx],
                                " t=",
                                t,
                                " pair=",
                                i,
                            ),
                        )


def test_scoring_table_thread_determinism() raises:
    """`scores` and `alignments` under non-uniform `Scoring` and `Scoring.dna()` match across 1, 4, 18 threads."""
    var corpus = make_corpus()
    ref refs = corpus[0]
    ref qs = corpus[1]
    var scoring_names: List[String] = ["non_uniform", "dna"]
    var scorings: List[Scoring] = [non_uniform_scoring(), Scoring.dna()]
    var mode_names: List[String] = ["GLOBAL", "local()"]
    var modes: List[Mode] = [Mode.GLOBAL, Mode.local()]

    for s_idx in range(len(scorings)):
        for m_idx in range(len(modes)):
            var base_scores = scores(refs, qs, scorings[s_idx], modes[m_idx], placement=Placement.on_cpu(1))
            var base_aligns = alignments(refs, qs, scorings[s_idx], modes[m_idx], placement=Placement.on_cpu(1))
            for t in thread_counts():
                var got_scores = scores(refs, qs, scorings[s_idx], modes[m_idx], placement=Placement.on_cpu(t))
                var got_aligns = alignments(refs, qs, scorings[s_idx], modes[m_idx], placement=Placement.on_cpu(t))
                assert_equal(len(got_scores), len(base_scores))
                assert_equal(len(got_aligns), len(base_aligns))
                for i in range(len(base_scores)):
                    assert_equal(
                        got_scores[i],
                        base_scores[i],
                        String("scores ", scoring_names[s_idx], " ", mode_names[m_idx], " t=", t, " pair=", i),
                    )
                    assert_same_alignment(
                        got_aligns[i],
                        base_aligns[i],
                        String("scoring_align ", scoring_names[s_idx], " ", mode_names[m_idx], " t=", t, " pair=", i),
                    )


def test_search_aligned_thread_determinism() raises:
    """`search(..., aligned=True)` matches byte-for-byte across 1, 4, and 18 threads."""
    var state: UInt64 = 0x517CC1B727220A95
    var lengths: List[Int] = [0, 1, 13, 48, 120, 250, 480, 900, 1500]
    var db = List[String]()
    var query_250 = make_dna(250, state)
    for length in lengths:
        db.append(make_dna(length, state))
        var planted = make_dna(length, state)
        if length >= 330:
            var mutated_q = mutate_dna(query_250, 6, 3, state)
            db.append(String(planted[byte=0:40], mutated_q, planted[byte=290:]))
        else:
            db.append(mutate_dna(planted, 10, 4, state))
    # Duplicate entries to verify tie ordering stability across threads.
    db.append(db[len(db) - 2])
    db.append(make_repeat_dna(250, 4, state))

    var mode_names: List[String] = ["GLOBAL", "INFIX", "local(2)", "overlap(2)", "extension(2)"]
    var modes: List[Mode] = [Mode.GLOBAL, Mode.INFIX, Mode.local(2), Mode.overlap(2), Mode.extension(2)]
    var costs = Costs.affine(4, 6, 2)

    for m_idx in range(len(modes)):
        var base = search(db, query_250, costs, modes[m_idx], aligned=True, threads=1)
        for t in thread_counts():
            var got = search(db, query_250, costs, modes[m_idx], aligned=True, threads=t)
            assert_same_hits(got, base, String("search ", mode_names[m_idx], " t=", t))

    # Also verify edit costs for GLOBAL and INFIX.
    for m_idx in range(2):
        var base = search(db, query_250, Costs.edit(), modes[m_idx], aligned=True, threads=1)
        for t in thread_counts():
            var got = search(db, query_250, Costs.edit(), modes[m_idx], aligned=True, threads=t)
            assert_same_hits(got, base, String("search edit ", mode_names[m_idx], " t=", t))


def test_forced_linear_path_thread_determinism() raises:
    """Forced `gotoh.linear_path` (`max_memory=1024` and direct call) matches across 1, 4, and 18 threads."""
    var scoring = non_uniform_scoring()
    var state: UInt64 = 0x9E3779B97F4A7C15
    var test_lengths: List[Int] = [120, 250, 480, 900]

    for length in test_lengths:
        var first = make_dna(length, state)
        var second = mutate_dna(first, 14, 8, state)

        # Public API forced through linear_global / tight max_memory=1024.
        var base_g = align(first, second, scoring, Mode.GLOBAL, placement=Placement.on_cpu(1), max_memory=1024)
        var base_l = align(first, second, scoring, Mode.local(), placement=Placement.on_cpu(1), max_memory=1024)
        for t in thread_counts():
            var got_g = align(first, second, scoring, Mode.GLOBAL, placement=Placement.on_cpu(t), max_memory=1024)
            var got_l = align(first, second, scoring, Mode.local(), placement=Placement.on_cpu(t), max_memory=1024)
            assert_same_alignment(got_g, base_g, String("forced_linear GLOBAL len=", length, " t=", t))
            assert_same_alignment(got_l, base_l, String("forced_linear local len=", length, " t=", t))

        # Direct gotoh.linear_path call with small leaf_cells to force deep parallel splitting.
        var sym_first = encode_acgt(first)
        var sym_second = encode_acgt(second)
        var window = Rectangle(0, len(sym_first), 0, len(sym_second))
        var gaps = AffineGapCosts(-6, -2)

        var base_path = RowPath(len(sym_first))
        linear_path(
            Span(sym_first),
            Span(sym_second),
            window,
            Span(scoring.substitutions),
            scoring.alphabet_size(),
            gaps,
            64,
            base_path,
            threads=1,
        )
        var base_score = base_path.score(
            Span(sym_first), Span(sym_second), Span(scoring.substitutions), scoring.alphabet_size(), gaps
        )
        for t in thread_counts():
            var path = RowPath(len(sym_first))
            linear_path(
                Span(sym_first),
                Span(sym_second),
                window,
                Span(scoring.substitutions),
                scoring.alphabet_size(),
                gaps,
                64,
                path,
                threads=t,
            )
            var got_score = path.score(
                Span(sym_first), Span(sym_second), Span(scoring.substitutions), scoring.alphabet_size(), gaps
            )
            assert_equal(got_score, base_score, String("linear_path score len=", length, " t=", t))
            assert_equal(len(path.columns), len(base_path.columns))
            for r in range(len(base_path.columns)):
                assert_equal(
                    path.columns[r], base_path.columns[r], String("linear_path col len=", length, " t=", t, " r=", r)
                )
                assert_equal(
                    path.layers[r].kind,
                    base_path.layers[r].kind,
                    String("linear_path layer len=", length, " t=", t, " r=", r),
                )


def test_long_aligner_batch_determinism() raises:
    """`LongAligner.align_batch` matches serial `LongAligner.align` byte-for-byte across 1, 4, and 18 threads."""
    var ref_in = read_fasta(LONG_DATA + "ref.fa")
    var ref_encoded = encode_nt4(Span(ref_in[1][0]))
    var index = Mm2Index(Span(ref_in[1][0]), 19, 19)

    var dataset_names: List[String] = ["reads.fa", "contig.fa"]
    var presets: List[LongPreset] = [LongPreset.map_hifi(), LongPreset.dipcall()]

    for d_idx in range(len(dataset_names)):
        var q_in = read_fasta(LONG_DATA + dataset_names[d_idx])
        var queries = List[List[UInt8]]()
        var all_seeds = List[List[Seed]]()
        var hashes = List[UInt32]()
        var repeats = List[Int]()
        for i in range(len(q_in[0])):
            var seeded = mm2_seeds(index, Span(q_in[1][i]))
            queries.append(encode_nt4(Span(q_in[1][i])))
            all_seeds.append(seeded[0].copy())
            hashes.append(name_hash(q_in[0][i]))
            repeats.append(seeded[1])

        var serial = LongAligner()
        var base = List[List[LongAlignment]]()
        for i in range(len(queries)):
            base.append(
                serial.align(
                    Span(ref_encoded),
                    Span(queries[i]),
                    Span(all_seeds[i]),
                    presets[d_idx],
                    hashes[i],
                    repeats[i],
                )
            )

        var check_threads: List[Int] = [1, 4, 18]
        for t in check_threads:
            var batch = LongAligner.align_batch(
                Span(ref_encoded),
                queries,
                all_seeds,
                presets[d_idx],
                hashes,
                repeats,
                threads=t,
            )
            assert_equal(len(batch), len(base))
            for i in range(len(base)):
                assert_equal(len(batch[i]), len(base[i]), String("long ", dataset_names[d_idx], " t=", t, " q=", i))
                for j in range(len(base[i])):
                    assert_same_long_alignment(
                        batch[i][j],
                        base[i][j],
                        String("long ", dataset_names[d_idx], " t=", t, " q=", i, " h=", j),
                    )


def test_execution_path_parity() raises:
    """Single `align`, warmed `Aligner.align`, byte-span `align`, and batch `alignments` match byte-for-byte."""
    var corpus = make_corpus()
    ref refs = corpus[0]
    ref qs = corpus[1]
    var models = cost_models()
    var modes = all_modes()
    var ties = tie_rules()
    var aligner = Aligner(warm=True)

    for c_idx in range(len(models[1])):
        for m_idx in range(len(modes[1])):
            for ti_idx in range(len(ties[1])):
                var label = String(models[0][c_idx], " ", modes[0][m_idx], " ", ties[0][ti_idx])
                var batch_a = alignments(refs, qs, models[1][c_idx], modes[1][m_idx], ties=ties[1][ti_idx], threads=1)
                for i in range(len(refs)):
                    var single_a = align(refs[i], qs[i], models[1][c_idx], modes[1][m_idx], ties=ties[1][ti_idx])
                    var warmed_a = aligner.align(
                        refs[i], qs[i], models[1][c_idx], modes[1][m_idx], ties=ties[1][ti_idx]
                    )
                    var span_a = align(
                        refs[i].as_bytes(), qs[i].as_bytes(), models[1][c_idx], modes[1][m_idx], ties=ties[1][ti_idx]
                    )
                    var warm_span_a = aligner.align(
                        refs[i].as_bytes(), qs[i].as_bytes(), models[1][c_idx], modes[1][m_idx], ties=ties[1][ti_idx]
                    )
                    var pair_label = String(label, " pair=", i)
                    assert_same_alignment(warmed_a, single_a, String("warmed ", pair_label))
                    assert_same_alignment(span_a, single_a, String("span ", pair_label))
                    assert_same_alignment(warm_span_a, single_a, String("warm_span ", pair_label))
                    assert_same_alignment(batch_a[i], single_a, String("batch ", pair_label))

    # Also verify `distance` execution paths on free-end modes.
    var fe = free_end_modes()
    for c_idx in range(len(models[1])):
        for m_idx in range(len(fe[1])):
            var batch_d = distances(refs, qs, models[1][c_idx], fe[1][m_idx], threads=1)
            for i in range(len(refs)):
                var single_d = distance(refs[i], qs[i], models[1][c_idx], fe[1][m_idx])
                var warmed_d = aligner.distance(refs[i], qs[i], models[1][c_idx], fe[1][m_idx])
                var span_d = distance(refs[i].as_bytes(), qs[i].as_bytes(), models[1][c_idx], fe[1][m_idx])
                assert_equal(warmed_d, single_d)
                assert_equal(span_d, single_d)
                assert_equal(batch_d[i], single_d)


def test_gpu_cpu_parity() raises:
    """GPU matches CPU on edit `distances`, `scores`, and `alignments` score/cost/spans when a GPU answers."""
    if not gpu_available():
        print("    skipped: no GPU device serves a real alignment here")
        return

    var state: UInt64 = 0x243F6A8885A308D3
    var lengths: List[Int] = [0, 1, 13, 48, 120, 250, 480, 900, 1500]
    var refs = List[String]()
    var qs = List[String]()
    for length in lengths:
        var r = make_dna(length, state)
        refs.append(r)
        qs.append(mutate_dna(r, 8, 4, state))
        var r2 = make_dna(length, state)
        refs.append(r2)
        qs.append(mutate_dna(r2, 25, 8, state))

    var gpu = Placement.on_gpu(0, 4)
    var cpu = Placement.on_cpu(4)

    # Unit edit distances: exact match.
    var cpu_d = distances(refs, qs, Costs.edit(), Mode.GLOBAL, placement=cpu)
    var gpu_d = distances(refs, qs, Costs.edit(), Mode.GLOBAL, placement=gpu)
    assert_equal(len(gpu_d), len(cpu_d))
    for i in range(len(cpu_d)):
        assert_equal(gpu_d[i], cpu_d[i], String("gpu edit distance pair=", i))

    # Scoring tables: exact score/cost and valid CIGAR spans (tie-breaking may differ between GPU and CPU).
    var s_names: List[String] = ["dna", "non_uniform"]
    var scorings: List[Scoring] = [Scoring.dna(), non_uniform_scoring()]
    var m_names: List[String] = ["GLOBAL", "local()"]
    var modes: List[Mode] = [Mode.GLOBAL, Mode.local()]

    for s_idx in range(len(scorings)):
        for m_idx in range(len(modes)):
            var cpu_s = scores(refs, qs, scorings[s_idx], modes[m_idx], placement=cpu)
            var gpu_s = scores(refs, qs, scorings[s_idx], modes[m_idx], placement=gpu)
            var cpu_a = alignments(refs, qs, scorings[s_idx], modes[m_idx], placement=cpu)
            var gpu_a = alignments(refs, qs, scorings[s_idx], modes[m_idx], placement=gpu)
            assert_equal(len(gpu_s), len(cpu_s))
            assert_equal(len(gpu_a), len(cpu_a))
            for i in range(len(cpu_s)):
                var label = String("gpu ", s_names[s_idx], " ", m_names[m_idx], " pair=", i)
                assert_equal(gpu_s[i], cpu_s[i], String(label, " scores"))
                assert_equal(gpu_a[i].score, cpu_a[i].score, String(label, " align.score"))
                assert_equal(gpu_a[i].cost, cpu_a[i].cost, String(label, " align.cost"))
                assert_equal(gpu_a[i].score, gpu_s[i], String(label, " align.score==scores"))
                var spans = cigar_spans(gpu_a[i].cigar)
                assert_equal(spans[0], gpu_a[i].reference_end - gpu_a[i].reference_start, String(label, " ref_span"))
                assert_equal(spans[1], gpu_a[i].query_end - gpu_a[i].query_start, String(label, " query_span"))
                assert_true(gpu_a[i].reference_start >= 0 and gpu_a[i].reference_end <= refs[i].byte_length())
                assert_true(gpu_a[i].query_start >= 0 and gpu_a[i].query_end <= qs[i].byte_length())


def _revcomp_nt4_det(seq: Span[UInt8, _]) -> List[UInt8]:
    var n = len(seq)
    var out = List[UInt8](capacity=n)
    for i in range(n - 1, -1, -1):
        var b = seq[i]
        out.append(UInt8(3) - b if b < 4 else UInt8(4))
    return out^


def _mutate_nt4_det(src: Span[UInt8, _], mut state: UInt64, sub_permille: Int, indel_permille: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=len(src) + 16)
    for i in range(len(src)):
        var r = Int((lcg_next(state) >> 33) % 1000)
        if r < indel_permille // 2:
            continue
        if r < indel_permille:
            out.append(UInt8(lcg_next(state) >> 62))
            out.append(src[i])
        elif r < indel_permille + sub_permille:
            var b = UInt8(lcg_next(state) >> 62)
            if b == src[i]:
                b = (b + 1) & 3
            out.append(b)
        else:
            out.append(src[i])
    return out^


def _exact_nt4_seeds_det(
    ref_enc: Span[UInt8, _],
    qry_enc: Span[UInt8, _],
    k: Int,
    step: Int,
) -> List[Seed]:
    var out = List[Seed]()
    var rlen = len(ref_enc)
    var qlen = len(qry_enc)
    var qrc = _revcomp_nt4_det(qry_enc)
    var r_pos = 0
    while r_pos + k <= rlen:
        var q_pos = 0
        while q_pos + k <= qlen:
            var eq_f = True
            var eq_r = True
            for j in range(k):
                var rb = ref_enc[r_pos + j]
                if eq_f and rb != qry_enc[q_pos + j]:
                    eq_f = False
                if eq_r and rb != qrc[q_pos + j]:
                    eq_r = False
                if not eq_f and not eq_r:
                    break
            if eq_f:
                out.append(Seed(r_pos, q_pos, k, False, False))
            if eq_r:
                out.append(Seed(r_pos, qlen - (q_pos + k), k, True, False))
            q_pos += step
        r_pos += step
    return out^


def test_long_aligner_synthetic_batch_1t_vs_18t() raises:
    """Synthetic forward + reverse reads with real exact seeds match identically between 1T and 18T align_batch."""
    var state: UInt64 = 0x517CC1B727220A95
    var ref_str = make_dna(6_000, state)
    var ref_enc = encode_nt4(ref_str.as_bytes())
    # Create a diverged repeat copy so multiple chains compete on every read.
    var copy_src = List[UInt8](capacity=1_500)
    for i in range(400, 1_900):
        copy_src.append(ref_enc[i])
    var copy_div = _mutate_nt4_det(Span(copy_src), state, 12, 0)
    for i in range(1_500):
        ref_enc[3_500 + i] = copy_div[i]

    var queries = List[List[UInt8]]()
    var all_seeds = List[List[Seed]]()
    var hashes = List[UInt32]()
    var repeats = List[Int]()

    var k = 19
    for idx in range(24):
        var slice_start = 400 if (idx % 3 != 2) else 2_000
        var slice_len = 1_500 if (idx % 3 != 2) else 900
        var sub_src = List[UInt8](capacity=slice_len)
        for i in range(slice_start, slice_start + slice_len):
            sub_src.append(ref_enc[i])
        var q = _mutate_nt4_det(Span(sub_src), state, 4 + (idx % 6), 2 + (idx % 4))
        if idx % 2 == 1:
            var q_rc = _revcomp_nt4_det(Span(q))
            q = q_rc^
        var seeds = List[Seed]() if idx == 11 else _exact_nt4_seeds_det(Span(ref_enc), Span(q), k, 25)
        queries.append(q^)
        all_seeds.append(seeds^)
        hashes.append(name_hash(String("syn_read_", idx)))
        repeats.append(idx * 5)

    var preset = LongPreset.map_hifi()
    preset.best_n = 5
    preset.pri_ratio = 0.5

    var res_1 = LongAligner.align_batch(Span(ref_enc), queries, all_seeds, preset, hashes, repeats, threads=1)
    var res_18 = LongAligner.align_batch(Span(ref_enc), queries, all_seeds, preset, hashes, repeats, threads=18)
    assert_equal(len(res_18), len(res_1))
    var seen_fwd = False
    var seen_rev = False
    for i in range(len(res_1)):
        assert_equal(len(res_18[i]), len(res_1[i]), String("syn_long read=", i, " len"))
        for j in range(len(res_1[i])):
            assert_same_long_alignment(res_18[i][j], res_1[i][j], String("syn_long read=", i, " hit=", j))
            if res_1[i][j].reverse:
                seen_rev = True
            else:
                seen_fwd = True
    assert_true(seen_fwd and seen_rev, "expected both forward and reverse synthetic alignments")


def _make_batch_pairs(count: Int, max_extra_len: Int, seed: UInt64) -> Tuple[List[String], List[String]]:
    var state = seed
    var refs = List[String](capacity=count)
    var qs = List[String](capacity=count)
    for i in range(count):
        var length = 16 + (i % max_extra_len)
        var r = make_dna(length, state)
        var q = mutate_dna(r, 8 + (i % 9), 4, state)
        refs.append(r^)
        qs.append(q^)
    return (refs^, qs^)


def test_batch_threshold_crossing_determinism() raises:
    """Crosses batch thread thresholds (100, 5_000, 40_000 pairs) at 1T vs 4T vs 18T for distances and alignments."""
    var sizes: List[Int] = [100, 5_000, 40_000]
    var affine = Costs.affine(4, 6, 2)

    for s_idx in range(len(sizes)):
        var count = sizes[s_idx]
        var pairs = _make_batch_pairs(count, 49, UInt64(0x13579BDF02468ACE + UInt64(s_idx)))
        ref refs = pairs[0]
        ref qs = pairs[1]

        # Edit distances across 1, 4, 18 threads.
        var base_d = distances(refs, qs, Costs.edit(), Mode.GLOBAL, threads=1)
        for t in thread_counts():
            var got_d = distances(refs, qs, Costs.edit(), Mode.GLOBAL, threads=t)
            assert_equal(len(got_d), len(base_d))
            for i in range(count):
                assert_equal(got_d[i], base_d[i], String("dist edit n=", count, " t=", t, " i=", i))

        # Edit alignments across 1, 4, 18 threads.
        var base_a = alignments(refs, qs, Costs.edit(), Mode.GLOBAL, threads=1)
        for t in thread_counts():
            var got_a = alignments(refs, qs, Costs.edit(), Mode.GLOBAL, threads=t)
            assert_equal(len(got_a), len(base_a))
            for i in range(count):
                assert_same_alignment(got_a[i], base_a[i], String("align edit n=", count, " t=", t, " i=", i))

        # Also check affine distances/alignments at 100 and 5_000 pairs.
        if count <= 5_000:
            var base_da = distances(refs, qs, affine, Mode.GLOBAL, threads=1)
            var base_aa = alignments(refs, qs, affine, Mode.GLOBAL, threads=1)
            for t in thread_counts():
                var got_da = distances(refs, qs, affine, Mode.GLOBAL, threads=t)
                var got_aa = alignments(refs, qs, affine, Mode.GLOBAL, threads=t)
                for i in range(count):
                    assert_equal(got_da[i], base_da[i], String("dist affine n=", count, " t=", t, " i=", i))
                    assert_same_alignment(got_aa[i], base_aa[i], String("align affine n=", count, " t=", t, " i=", i))


def test_scores_dna_local_placement_determinism() raises:
    """Verifies `scores(..., Scoring.dna(), Mode.local(), placement=Placement.on_cpu(1 | 4 | 18))` at 100 and 5_000 pairs.
    """
    var sizes: List[Int] = [100, 5_000]
    var dna = Scoring.dna()
    for s_idx in range(len(sizes)):
        var count = sizes[s_idx]
        var pairs = _make_batch_pairs(count, 81, UInt64(0xFEDCBA9876543210 + UInt64(s_idx)))
        ref refs = pairs[0]
        ref qs = pairs[1]

        var base = scores(refs, qs, dna, Mode.local(), placement=Placement.on_cpu(1))
        for t in thread_counts():
            var got = scores(refs, qs, dna, Mode.local(), placement=Placement.on_cpu(t))
            assert_equal(len(got), len(base))
            for i in range(count):
                assert_equal(got[i], base[i], String("scores dna local n=", count, " t=", t, " i=", i))


def test_linear_path_3k_8k_thread_determinism() raises:
    """Verifies `gotoh.linear_path` via `max_memory=1024` at 3_000 bp and 8_000 bp across 1, 4, and 18 threads."""
    var scoring = non_uniform_scoring()
    var state: UInt64 = 0xD1B54A32D192ED03
    var lengths: List[Int] = [3_000, 8_000]
    for length in lengths:
        var first = make_dna(length, state)
        var second = mutate_dna(first, 12, 6, state)
        var base = align(first, second, scoring, Mode.GLOBAL, placement=Placement.on_cpu(1), max_memory=1024)
        for t in thread_counts():
            var got = align(first, second, scoring, Mode.GLOBAL, placement=Placement.on_cpu(t), max_memory=1024)
            assert_same_alignment(got, base, String("linear_path_big len=", length, " t=", t))


def _make_infix_tie_corpus() -> Tuple[List[String], List[String]]:
    """Builds a 300-pair batch covering empty, len-1, unequal lengths, homopolymers, and repeats to trigger
    tie-breaking and exercise flat `PackedTexts` / `ByteTexts` reversal paths across 1/4/18 threads."""
    var state: UInt64 = 0x9E3779B97F4A7C15
    var refs = List[String](capacity=300)
    var qs = List[String](capacity=300)

    # Edge cases at the head of the batch.
    refs.append("")
    qs.append("")
    refs.append("")
    qs.append("ACGTACGT")
    refs.append("ACGTACGT")
    qs.append("")
    refs.append("A")
    qs.append("A")
    refs.append("A")
    qs.append("C")
    refs.append("A")
    qs.append("AAAAACGTAAAA")
    refs.append("TTTTACGTGGGG")
    qs.append("T")
    # Explicit tie-inducing homopolymers and tandem repeats.
    refs.append("AAAAACAAAAACAAAAA")
    qs.append("AAAACAAAA")
    refs.append("GGGGGAAAAACCCCCAAAAAGGGGG")
    qs.append("AAAAA")
    refs.append("ATATATATATATATATATATATAT")
    qs.append("ATATATAT")
    refs.append("CCCCCATTTTTCCCCCATTTTTCCCCC")
    qs.append("CCATTTTCC")

    # Fill to 300 pairs with a mix of empty, len-1, unequal, homopolymer-tie, and mutated DNA pairs.
    while len(refs) < 300:
        var i = len(refs)
        var bucket = i % 10
        if bucket == 0:
            refs.append("")
            qs.append(make_dna(1 + (i % 24), state))
        elif bucket == 1:
            refs.append(make_dna(1 + (i % 24), state))
            qs.append("")
        elif bucket == 2:
            refs.append("A" * (1 + (i % 2)))
            qs.append(make_dna(1 + (i % 30), state))
        elif bucket == 3:
            # Unequal: short query inside long ref with repeated motif for ties.
            var unit = "A" * (3 + (i % 5)) + "C"
            refs.append(unit * 8 + make_dna(20, state) + unit * 6)
            qs.append(unit * 2)
        elif bucket == 4:
            # Unequal: long query vs short ref.
            var r = make_dna(10 + (i % 15), state)
            var q = make_dna(40 + (i % 30), state) + r + make_dna(40 + (i % 25), state)
            refs.append(r^)
            qs.append(q^)
        elif bucket == 5:
            # Homopolymer insertion/deletion ties.
            var base_c = "A" if (i % 2 == 0) else "G"
            var alt_c = "C" if (i % 2 == 0) else "T"
            var left = base_c * (6 + (i % 12))
            var right = base_c * (6 + ((i * 3) % 12))
            refs.append(left + alt_c + right)
            qs.append(base_c * (4 + (i % 8)) + alt_c + base_c * (4 + (i % 8)))
        elif bucket == 6:
            # Tandem repeat pairs.
            var r = make_repeat_dna(60 + (i % 90), 2 + (i % 4), state)
            var q = mutate_dna(r, 8, 6, state)
            refs.append(r^)
            qs.append(q^)
        else:
            var rlen = 12 + (i % 140)
            var r = make_dna(rlen, state)
            var q = mutate_dna(r, 6 + (i % 12), 5, state)
            refs.append(r^)
            qs.append(q^)

    return (refs^, qs^)


def test_infix_and_ends_free_ties_batch_determinism() raises:
    """Torture-tests `Mode.INFIX` and `Mode.ends_free` batch determinism for BOTH `Ties.LEFT` and `Ties.RIGHT`
    across 1T vs 4T vs 18T (empty, len-1, unequal lengths, homopolymer ties) over flat `PackedTexts` reversal."""
    var corpus = _make_infix_tie_corpus()
    ref refs = corpus[0]
    ref qs = corpus[1]
    var n = len(refs)

    var mode_names: List[String] = [
        "INFIX",
        "ends_free(8,5,3,7)",
        "ends_free(15,0,6,0)",
        "ends_free(0,15,0,6)",
    ]
    var modes: List[Mode] = [
        Mode.INFIX,
        Mode.ends_free(reference_start=8, reference_end=5, query_start=3, query_end=7),
        Mode.ends_free(reference_start=15, reference_end=0, query_start=6, query_end=0),
        Mode.ends_free(reference_start=0, reference_end=15, query_start=0, query_end=6),
    ]
    var cost_names: List[String] = ["edit", "affine(4,6,2)"]
    var cost_list: List[Costs] = [Costs.edit(), Costs.affine(4, 6, 2)]
    var rules: List[Ties] = [Ties.LEFT, Ties.RIGHT]
    var rule_names: List[String] = ["LEFT", "RIGHT"]

    var saw_tie_diff = False
    for c_idx in range(len(cost_list)):
        var cost = cost_list[c_idx]
        var cname = cost_names[c_idx]
        for m_idx in range(len(modes)):
            var mode = modes[m_idx]
            var mname = mode_names[m_idx]
            var left_base = alignments(refs, qs, cost, mode, ties=Ties.LEFT, threads=1)
            var right_base = alignments(refs, qs, cost, mode, ties=Ties.RIGHT, threads=1)
            assert_equal(len(left_base), n)
            assert_equal(len(right_base), n)

            for i in range(n):
                if (
                    left_base[i].reference_start != right_base[i].reference_start
                    or left_base[i].query_start != right_base[i].query_start
                    or left_base[i].cigar != right_base[i].cigar
                ):
                    saw_tie_diff = True
                assert_equal(
                    left_base[i].cost,
                    right_base[i].cost,
                    String("left!=right cost ", cname, " ", mname, " i=", i),
                )

            for r_idx in range(len(rules)):
                var rule = rules[r_idx]
                var rname = rule_names[r_idx]
                ref base = left_base if r_idx == 0 else right_base
                for t in thread_counts():
                    var got = alignments(refs, qs, cost, mode, ties=rule, threads=t)
                    assert_equal(len(got), n)
                    for i in range(n):
                        var lbl = String(cname, " ", mname, " ties=", rname, " t=", t, " i=", i)
                        assert_same_alignment(got[i], base[i], lbl)
                        var spans = cigar_spans(got[i].cigar)
                        assert_equal(spans[0], got[i].reference_end - got[i].reference_start, String(lbl, " rspan"))
                        assert_equal(spans[1], got[i].query_end - got[i].query_start, String(lbl, " qspan"))
                        assert_true(
                            0 <= got[i].reference_start and got[i].reference_end <= refs[i].byte_length(),
                            String(lbl, " rbounds"),
                        )
                        assert_true(
                            0 <= got[i].query_start and got[i].query_end <= qs[i].byte_length(),
                            String(lbl, " qbounds"),
                        )

    assert_true(saw_tie_diff, "expected corpus to trigger at least one LEFT vs RIGHT tie difference")


def _make_seq_with_alphabet(length: Int, alphabet: String, mut state: UInt64) -> String:
    var alpha = alphabet.as_bytes()
    var k = len(alpha)
    var out = List[UInt8](capacity=length)
    for _ in range(length):
        out.append(alpha[Int(lcg_next(state) % UInt64(k))])
    return String(unsafe_from_utf8=out)


def _mutate_with_alphabet_det(src: String, alphabet: String, sub_pct: Int, indel_pct: Int, mut state: UInt64) -> String:
    var alpha = alphabet.as_bytes()
    var k = len(alpha)
    var bytes = src.as_bytes()
    var out = List[UInt8](capacity=len(bytes) + len(bytes) // 4 + 4)
    for i in range(len(bytes)):
        var roll = Int(lcg_next(state) % 100)
        if roll < indel_pct // 2:
            out.append(alpha[Int(lcg_next(state) % UInt64(k))])
            out.append(bytes[i])
        elif roll < indel_pct:
            continue
        elif roll < indel_pct + sub_pct:
            var cur = bytes[i]
            var next_b = alpha[Int(lcg_next(state) % UInt64(k))]
            if next_b == cur and k > 1:
                next_b = alpha[(Int(lcg_next(state) % UInt64(k - 1)) + 1) % k]
            out.append(next_b)
        else:
            out.append(bytes[i])
    return String(unsafe_from_utf8=out)


def _assert_device_tier_batch(
    scope: DeviceScope,
    patterns: List[String],
    texts: List[String],
    label: String,
    threads: Int = 1,
) raises:
    var got = device_edit_distances(scope, patterns, texts, threads)
    var want = distances(patterns, texts, Costs.edit(), Mode.GLOBAL, threads=1)
    assert_equal(len(got), len(want), String(label, " len"))
    for i in range(len(want)):
        assert_equal(
            got[i],
            want[i],
            String(label, " i=", i, " plen=", patterns[i].byte_length(), " tlen=", texts[i].byte_length()),
        )


def _append_tier_cases(
    mut patterns: List[String],
    mut texts: List[String],
    lengths: List[Int],
    mut state: UInt64,
):
    for idx in range(len(lengths)):
        var plen = lengths[idx]
        var extra = 0 if idx % 3 == 0 else (1 + Int(lcg_next(state) % UInt64(min(plen, 37))))
        var alpha = "ACGTN" if idx % 4 == 0 else DNA
        var pat = _make_seq_with_alphabet(plen, alpha, state)
        var txt = _make_seq_with_alphabet(plen + extra, alpha, state) if idx % 5 == 0 else pat
        if idx % 5 != 0:
            if idx % 2 == 1:
                txt = _mutate_with_alphabet_det(pat, alpha, 15, 8, state)
                if txt.byte_length() < plen:
                    txt += _make_seq_with_alphabet(plen - txt.byte_length() + extra, alpha, state)
            elif extra > 0:
                txt += _make_seq_with_alphabet(extra, alpha, state)
        patterns.append(pat^)
        texts.append(txt^)
        # Exact identical pair at every boundary length.
        var eq = _make_seq_with_alphabet(plen, DNA, state)
        patterns.append(eq)
        texts.append(eq^)
        # High-divergence / homopolymer mismatch stress.
        var all_a = "A" * plen
        var all_t = "T" * (plen + (idx % 3))
        patterns.append(all_a^)
        texts.append(all_t^)


def test_device_edit_distances_tier_parity() raises:
    """Metal/GPU `device_edit_distances` tier-crossing parity against CPU exact `distances(...)`:
    exercises all 3 `myers_kernel` tiers (`W=4`: <=256 bp, `W=16`: 257..1024 bp, `W=64`: 1025..1500 bp),
    exact boundary lengths (1, 64, 65, 256, 257, 1024, 1025 bp), and mixed-tier batches."""
    if DeviceContext.number_of_devices() <= 0 or not gpu_available():
        print("    skipped: no GPU device available")
        return

    var scope = DeviceScope(0)
    var state = UInt64(0x51A7BEEF90123456)

    # Tier W=4 (max_words <= 4, pattern <= 256 bp).
    var w4_lens: List[Int] = [1, 2, 63, 64, 65, 128, 192, 255, 256]
    var w4_p = List[String]()
    var w4_t = List[String]()
    _append_tier_cases(w4_p, w4_t, w4_lens, state)
    _assert_device_tier_batch(scope, w4_p, w4_t, "tier_W4_t1", threads=1)
    _assert_device_tier_batch(scope, w4_p, w4_t, "tier_W4_t4", threads=4)

    # Tier W=16 (5 <= max_words <= 16, pattern 257..1024 bp).
    var w16_lens: List[Int] = [257, 300, 512, 768, 1023, 1024]
    var w16_p = List[String]()
    var w16_t = List[String]()
    _append_tier_cases(w16_p, w16_t, w16_lens, state)
    _assert_device_tier_batch(scope, w16_p, w16_t, "tier_W16_t1", threads=1)
    _assert_device_tier_batch(scope, w16_p, w16_t, "tier_W16_t4", threads=4)

    # Tier W=64 (17 <= max_words <= 64, pattern 1025..1500 bp).
    var w64_lens: List[Int] = [1025, 1088, 1200, 1400, 1500]
    var w64_p = List[String]()
    var w64_t = List[String]()
    _append_tier_cases(w64_p, w64_t, w64_lens, state)
    _assert_device_tier_batch(scope, w64_p, w64_t, "tier_W64_t1", threads=1)
    _assert_device_tier_batch(scope, w64_p, w64_t, "tier_W64_t4", threads=4)

    # Mixed-tier batch spanning every boundary length and > 32 pairs (triggers `_order_pairs` sorting).
    var mixed_lens: List[Int] = [1, 64, 65, 256, 257, 1024, 1025, 1500, 1024, 64, 257, 1, 1025, 256, 65]
    var mix_p = List[String]()
    var mix_t = List[String]()
    _append_tier_cases(mix_p, mix_t, mixed_lens, state)
    assert_true(len(mix_p) > 32, "mixed-tier batch must exceed warp sorting threshold of 32")
    _assert_device_tier_batch(scope, mix_p, mix_t, "mixed_tier_t1", threads=1)
    _assert_device_tier_batch(scope, mix_p, mix_t, "mixed_tier_t4", threads=4)

    # High-level GPU `distances(...)` with mixed orientation (both ref <= qry and ref > qry).
    var hl_r = List[String]()
    var hl_q = List[String]()
    for i in range(len(mix_p)):
        if i % 2 == 0:
            hl_r.append(mix_p[i])
            hl_q.append(mix_t[i])
        else:
            hl_r.append(mix_t[i])
            hl_q.append(mix_p[i])
    var gpu_hl = distances(hl_r, hl_q, Costs.edit(), Mode.GLOBAL, placement=Placement.on_gpu(0, 4))
    var cpu_hl = distances(hl_r, hl_q, Costs.edit(), Mode.GLOBAL, threads=1)
    assert_equal(len(gpu_hl), len(cpu_hl))
    for i in range(len(cpu_hl)):
        assert_equal(gpu_hl[i], cpu_hl[i], String("highlevel_mixed_tier i=", i))


def test_ksw2_ties_batch_thread_determinism() raises:
    """1T vs 4T vs 18T determinism for batched `alignments(..., ties=Ties.KSW2)` in GLOBAL and INFIX
    across 1-piece, 2-piece (normal & swapped), and asymmetric costs with near/over-saturation pairs."""
    var state: UInt64 = 0xA5A5F0F012345678
    var refs = List[String]()
    var qs = List[String]()
    var edges = [
        ("", ""),
        ("A", ""),
        ("", "C"),
        ("A", "A"),
        ("A", "C"),
        ("AAAA", "AAAAAA"),
        ("ACGACGACG", "CGACGACGA"),
    ]
    for e in edges:
        refs.append(String(e[0]))
        qs.append(String(e[1]))
    while len(refs) < 168:
        var idx = len(refs)
        var n = 8 + (idx * 17) % 380
        var r = make_dna(n, state)
        var q = make_dna(max(1, n - (idx % 7)), state) if idx % 6 == 0 else mutate_dna(
            r, 1 + (idx % 12), idx % 5, state
        )
        if idx % 5 == 0:
            refs.append(String("TTTTTT", r, "GGGGGG"))
            qs.append(q)
        elif idx % 4 == 0:
            var h = "A" * (16 + (idx % 64))
            refs.append(h)
            qs.append("A" * (16 + ((idx + 3) % 64)))
        else:
            refs.append(r)
            qs.append(q)

    var models = List[Costs]()
    var model_names = List[String]()
    models.append(Costs.edit())
    model_names.append("edit")
    models.append(Costs.affine(4, 6, 2))
    model_names.append("affine")
    models.append(Costs.affine(1, 6, 2))
    model_names.append("affine_sat")
    models.append(Costs.two_piece(4, 4, 2, 24, 1))
    model_names.append("two_piece_norm")
    models.append(Costs.two_piece(4, 24, 1, 4, 2))
    model_names.append("two_piece_swap")
    models.append(Costs.affine(4, 6, 2).with_deletions(3, 1))
    model_names.append("asym_del")

    var modes = List[Mode]()
    var mode_names = List[String]()
    modes.append(Mode.GLOBAL)
    mode_names.append("GLOBAL")
    modes.append(Mode.INFIX)
    mode_names.append("INFIX")

    for c_idx in range(len(models)):
        for m_idx in range(len(modes)):
            var base = alignments(refs, qs, models[c_idx], modes[m_idx], ties=Ties.KSW2, threads=1)
            for t in thread_counts():
                var got = alignments(refs, qs, models[c_idx], modes[m_idx], ties=Ties.KSW2, threads=t)
                assert_equal(len(got), len(base))
                for i in range(len(base)):
                    assert_same_alignment(
                        got[i],
                        base[i],
                        String("ksw2_det ", model_names[c_idx], " ", mode_names[m_idx], " t=", t, " i=", i),
                    )


def test_search_local_u8_thread_determinism() raises:
    """1T vs 4T vs 18T determinism for `search(..., Mode.local(2))` exercising 64-lane u8 SWIPE,
    multi-worker cell dispatch (>16M cells), and both adaptive gate branches."""
    var state: UInt64 = 0x3C6EF372FE94F82B
    var query = make_dna(200, state)
    # 512 refs of ~200 bp => ~20.5M cells (>16M LOCAL_CELLS_PER_WORKER) -> multi-threaded u8 SWIPE.
    var db_stay = List[String](capacity=512)
    var db_fall = List[String](capacity=512)
    for i in range(512):
        if i % 2 == 0:
            # Low similarity (<255 -> settles in u8).
            db_stay.append(make_dna(180 + (i % 41), state))
        else:
            # High similarity (>=255 -> saturates in u8).
            db_stay.append(mutate_dna(query, 2 + (i % 5), i % 2, state))
        if i % 4 == 0:
            db_fall.append(make_dna(200, state))
        else:
            db_fall.append(mutate_dna(query, 1 + (i % 4), 0, state))
    # Add short boundary refs so tail groups also mix lengths.
    db_stay.append("")
    db_stay.append("A")
    db_stay.append(String(query[byte=0:127]))
    db_stay.append(String(query[byte=0:128]))

    var models = List[Costs]()
    var model_names = List[String]()
    models.append(Costs.affine(4, 6, 2))
    model_names.append("aff_1p")
    models.append(Costs.two_piece(4, 4, 2, 24, 1))
    model_names.append("tp_2p")

    for c_idx in range(len(models)):
        var mode = Mode.local(2)
        var base_stay = search(db_stay, query, models[c_idx], mode, threads=1)
        var base_fall = search(db_fall, query, models[c_idx], mode, threads=1)
        var base_aln = search(db_stay, query, models[c_idx], mode, best=20, aligned=True, threads=1)
        for t in thread_counts():
            var got_stay = search(db_stay, query, models[c_idx], mode, threads=t)
            var got_fall = search(db_fall, query, models[c_idx], mode, threads=t)
            var got_aln = search(db_stay, query, models[c_idx], mode, best=20, aligned=True, threads=t)
            assert_same_hits(got_stay, base_stay, String("u8_stay ", model_names[c_idx], " t=", t))
            assert_same_hits(got_fall, base_fall, String("u8_fall ", model_names[c_idx], " t=", t))
            assert_same_hits(got_aln, base_aln, String("u8_aln ", model_names[c_idx], " t=", t))


def test_long_aligner_exact_stretch_and_max_sw_mat_determinism() raises:
    """1T vs 4T vs 18T determinism for `LongAligner.align_batch` on exact-match ACGT inter-anchor
    stretches (hitting the fast path), stretches with ambiguous N (fallback), and `max_sw_mat` cap."""
    var state: UInt64 = 0x7F4A7C159E3779B9
    var ref_str = make_dna(8_000, state)
    var ref_enc = encode_nt4(ref_str.as_bytes())

    var queries = List[List[UInt8]]()
    var all_seeds = List[List[Seed]]()
    var hashes = List[UInt32]()
    var repeats = List[Int]()

    var k = 19
    var anchors: List[Int] = [0, 300, 600, 920, 1220]
    for idx in range(24):
        var r_start = 400 + (idx % 6) * 600
        var q_len = 1_260
        var q = List[UInt8](capacity=q_len)
        for i in range(q_len):
            q.append(ref_enc[r_start + i])
        if idx % 3 == 1:
            # Put an ambiguous N base (4) inside one inter-anchor stretch so `_is_exact_acgt_match` is False.
            q[450] = UInt8(4)
        elif idx % 3 == 2:
            # Put a small substitution in the last stretch while keeping earlier stretches exact ACGT.
            q[1_050] = UInt8((Int(q[1_050]) + 1) % 4)
        var seeds = List[Seed]()
        for a in anchors:
            seeds.append(Seed(r_start + a, a, k, False, False))
        queries.append(q^)
        all_seeds.append(seeds^)
        hashes.append(name_hash(String("exact_stretch_", idx)))
        repeats.append(idx * 3)

    # 1. Default max_sw_mat (100_000_000): exact 281-bp and 301-bp ACGT stretches take fast path.
    var preset_uncapped = LongPreset.map_hifi()
    var base_u = LongAligner.align_batch(Span(ref_enc), queries, all_seeds, preset_uncapped, hashes, repeats, threads=1)
    var saw_hit = False
    for i in range(len(base_u)):
        if len(base_u[i]) > 0:
            saw_hit = True
    assert_true(saw_hit, "expected uncapped exact-stretch batch to emit alignments")
    for t in thread_counts():
        var got_u = LongAligner.align_batch(
            Span(ref_enc), queries, all_seeds, preset_uncapped, hashes, repeats, threads=t
        )
        assert_equal(len(got_u), len(base_u))
        for i in range(len(base_u)):
            assert_equal(len(got_u[i]), len(base_u[i]), String("long_exact uncapped t=", t, " q=", i, " len"))
            for j in range(len(base_u[i])):
                assert_same_long_alignment(
                    got_u[i][j], base_u[i][j], String("long_exact uncapped t=", t, " q=", i, " h=", j)
                )

    # 2. Tight max_sw_mat=50_000: 281*281 = 78_961 > 50_000 blocks fast path and Z-drops in align_pair.
    var preset_capped = LongPreset.map_hifi()
    preset_capped.max_sw_mat = 50_000
    var base_c = LongAligner.align_batch(Span(ref_enc), queries, all_seeds, preset_capped, hashes, repeats, threads=1)
    for t in thread_counts():
        var got_c = LongAligner.align_batch(
            Span(ref_enc), queries, all_seeds, preset_capped, hashes, repeats, threads=t
        )
        assert_equal(len(got_c), len(base_c))
        for i in range(len(base_c)):
            assert_equal(len(got_c[i]), len(base_c[i]), String("long_exact capped t=", t, " q=", i, " len"))
            for j in range(len(base_c[i])):
                assert_same_long_alignment(
                    got_c[i][j], base_c[i][j], String("long_exact capped t=", t, " q=", i, " h=", j)
                )

    # 3. Exact boundary max_sw_mat=78_961 (= 281*281 allows 281-bp exact stretches, blocks 301*301=90_601).
    var preset_edge = LongPreset.map_hifi()
    preset_edge.max_sw_mat = 78_961
    var base_e = LongAligner.align_batch(Span(ref_enc), queries, all_seeds, preset_edge, hashes, repeats, threads=1)
    for t in thread_counts():
        var got_e = LongAligner.align_batch(Span(ref_enc), queries, all_seeds, preset_edge, hashes, repeats, threads=t)
        assert_equal(len(got_e), len(base_e))
        for i in range(len(base_e)):
            assert_equal(len(got_e[i]), len(base_e[i]), String("long_exact edge t=", t, " q=", i, " len"))
            for j in range(len(base_e[i])):
                assert_same_long_alignment(
                    got_e[i][j], base_e[i][j], String("long_exact edge t=", t, " q=", i, " h=", j)
                )


def _det_sso_gap_pair(long_runs: Int, total_runs: Int) -> Tuple[String, String]:
    var r = List[UInt8]()
    var q = List[UInt8]()
    var alphabet = "ACGT".as_bytes()
    var step = 0
    for block in range(total_runs):
        var run_len = 10 if block < long_runs else 5
        for _ in range(run_len):
            var b = alphabet[(step * 3 + block) % 4]
            r.append(b)
            q.append(b)
            step += 1
        if block + 1 < total_runs:
            var prev = r[len(r) - 1]
            var del_b = UInt8(ord("A")) if prev != UInt8(ord("A")) else UInt8(ord("C"))
            r.append(del_b)
            step += 1
    return (text_of(Span(r)), text_of(Span(q)))


def test_fused_spelled_and_local_ends_determinism() raises:
    """1T vs 4T vs 18T determinism and single-pair parity for fused zero-alloc lane CIGAR spelling
    (including SSO boundary, empty, byte saturation, non-UTF-8 bytes, capped max_cost, narrow Band,
    and tight max_memory split) and `search(..., Mode.local(2), best=80, aligned=True)`."""
    var state: UInt64 = 0x9E3779B97F4A7C15
    var refs = List[String](capacity=84)
    var qs = List[String](capacity=84)

    # Empty, SSO boundary (21..26+ bytes), non-UTF-8 non-sentinel bytes, and byte-saturated pairs.
    var edges = [("", ""), ("", "ACGT"), ("ACGT", ""), ("A", "C")]
    for e in edges:
        refs.append(String(e[0]))
        qs.append(String(e[1]))
    for long_runs in range(6):
        var gp = _det_sso_gap_pair(long_runs, 6)
        refs.append(gp[0])
        qs.append(gp[1])
    var raw_r: List[UInt8] = [0x80, 0x41, 0xB5, 0x43, 0xC3, 0x47, 0xFD, 0x54, 0x80, 0x41]
    var raw_q: List[UInt8] = [0x80, 0x43, 0xB5, 0x43, 0xFD, 0x47, 0xFD, 0x54, 0x80, 0x41]
    refs.append(text_of(Span(raw_r)))
    qs.append(text_of(Span(raw_q)))
    for mm in [61, 62, 63, 64]:
        var mr = List[UInt8](capacity=mm + 8)
        var mq = List[UInt8](capacity=mm + 8)
        for j in range(mm + 8):
            if j < mm:
                mr.append(UInt8(ord("A")))
                mq.append(UInt8(ord("C")))
            else:
                var b = UInt8(ord("G")) if (j % 2 == 0) else UInt8(ord("T"))
                mr.append(b)
                mq.append(b)
        refs.append(text_of(Span(mr)))
        qs.append(text_of(Span(mq)))
    while len(refs) < 84:
        var r = make_dna(20 + Int(lcg_next(state) % 45), state)
        var q = mutate_dna(r, 8 + Int(lcg_next(state) % 18), 4, state)
        refs.append(r^)
        qs.append(q^)

    var costs = Costs.affine(4, 6, 2)
    var modes = [
        Mode.GLOBAL,
        Mode.INFIX,
        Mode.ends_free(reference_start=6, reference_end=5, query_start=3, query_end=4),
    ]
    var ties_list = [Ties.LEFT, Ties.RIGHT, Ties.KSW2]
    for m_idx in range(len(modes)):
        var mode = modes[m_idx]
        for ties in ties_list:
            for eqx_flag in [True, False]:
                var base = alignments(refs, qs, costs, mode, ties=ties, eqx=eqx_flag, threads=1)
                for i in range(len(refs)):
                    var single = align(refs[i], qs[i], costs, mode, ties=ties, eqx=eqx_flag)
                    assert_same_alignment(base[i], single, String("fused_det single m=", m_idx, " i=", i))
                for t in thread_counts():
                    var got = alignments(refs, qs, costs, mode, ties=ties, eqx=eqx_flag, threads=t)
                    assert_equal(len(got), len(base))
                    for i in range(len(base)):
                        assert_same_alignment(got[i], base[i], String("fused_det m=", m_idx, " t=", t, " i=", i))

    # Capped max_cost + narrow Band + tight max_memory split determinism across 1T / 4T / 18T.
    var narrow = Band(-2, 2)
    var small_mem = 512 * KEPT_BYTES
    for ties in ties_list:
        var base_cap = alignments(refs, qs, costs, Mode.GLOBAL, max_cost=28, band=narrow, ties=ties, threads=1)
        var base_split = alignments(refs, qs, costs, Mode.GLOBAL, ties=ties, threads=1, max_memory=small_mem)
        for t in thread_counts():
            var got_cap = alignments(refs, qs, costs, Mode.GLOBAL, max_cost=28, band=narrow, ties=ties, threads=t)
            var got_split = alignments(refs, qs, costs, Mode.GLOBAL, ties=ties, threads=t, max_memory=small_mem)
            for i in range(len(refs)):
                assert_true(Bool(got_cap[i]) == Bool(base_cap[i]), String("cap_det presence t=", t, " i=", i))
                if base_cap[i]:
                    assert_same_alignment(got_cap[i].value(), base_cap[i].value(), String("cap_det t=", t, " i=", i))
                assert_same_alignment(got_split[i], base_split[i], String("split_det t=", t, " i=", i))

    # search(..., Mode.local(2), best=80, aligned=True) exercising lane_local_ends (kept=80 >= 16).
    var qry = make_dna(40, state)
    var db = List[String](capacity=88)
    for i in range(88):
        if i % 4 == 0:
            # Repeat motif for heavy ties.
            db.append(make_repeat_dna(24 + (i % 40), 4, state))
        elif i % 4 == 1:
            db.append(make_dna(20 + (i % 15), state))  # shorter than query
        elif i % 4 == 2:
            db.append(mutate_dna(qry, 10, 2, state))  # ~equal length
        else:
            db.append(String("TTTTTT", mutate_dna(qry, 6, 1, state), "GGGGGGGG"))  # longer than query
    var local_mode = Mode.local(2)
    for ties in ties_list:
        var base_hits = search(db, qry, costs, local_mode, best=80, aligned=True, ties=ties, threads=1)
        assert_equal(len(base_hits), 80, "must keep 80 hits (>= 16 for lane_local_ends)")
        for h_idx in range(len(base_hits)):
            var single = align(db[base_hits[h_idx].index], qry, costs, local_mode, ties=ties)
            assert_same_alignment(base_hits[h_idx].alignment.value(), single, String("local_ends single h=", h_idx))
        for t in thread_counts():
            var got_hits = search(db, qry, costs, local_mode, best=80, aligned=True, ties=ties, threads=t)
            assert_same_hits(got_hits, base_hits, String("local_ends_det t=", t))


def test_scoring_fused_lane_spelling_determinism() raises:
    """1T vs 4T vs 18T determinism and single-pair parity for `scoring.mojo` zero-alloc fused lane
    spelling across `eqx=True/False`, `scale=1/2/4`, a mixed 96-pair batch (normal, unknown-alphabet,
    empty, byte-saturating divergent, 21..26+ byte SSO CIGARs), and tight `max_memory` split-budget
    fallback right around `scale=2`."""
    var refs = List[String](capacity=96)
    var qs = List[String](capacity=96)

    # Empty sequences.
    refs.append("")
    qs.append("")
    refs.append("")
    qs.append("ACGTACGT")
    refs.append("ACGTACGT")
    qs.append("")
    refs.append("A")
    qs.append("C")

    # Normal short/edge DNA pairs filling the valid 96-pair batch (unknown-letter refusal tested below).
    refs.append("ACGTACGT")
    qs.append("ACGTACGT")
    refs.append("ACGT")
    qs.append("TGCA")
    refs.append("AAAA")
    qs.append("A")
    refs.append("G")
    qs.append("TTTT")

    # 23-byte SSO boundary CIGAR pairs (21..27 bytes).
    var sso21_r = String("ACGTA", "C", "GTACGTACGT", "A", "CGTACGTACG", "T", "ACGTACGTAC", "G", "TACGT")
    var sso21_q = String("ACGTA", "GTACGTACGT", "CGTACGTACG", "ACGTACGTAC", "TACGT")
    refs.append(sso21_r)
    qs.append(sso21_q)
    for long_runs in range(6):
        var gp = _det_sso_gap_pair(long_runs, 6)
        refs.append(gp[0])
        qs.append(gp[1])

    # Divergent byte-saturating pairs.
    for mm in [45, 63, 64, 90]:
        var mr = List[UInt8](capacity=mm + 8)
        var mq = List[UInt8](capacity=mm + 8)
        for j in range(mm + 8):
            if j < mm:
                mr.append(UInt8(ord("A")))
                mq.append(UInt8(ord("C")))
            else:
                var b = UInt8(ord("G")) if (j % 2 == 0) else UInt8(ord("T"))
                mr.append(b)
                mq.append(b)
        refs.append(text_of(Span(mr)))
        qs.append(text_of(Span(mq)))

    # Remainder: deterministic DNA pairs (total 96 > 64).
    var state: UInt64 = 0xD1B54A32D192ED03
    while len(refs) < 96:
        var r = make_dna(16 + Int(lcg_next(state) % 48), state)
        var q = mutate_dna(r, 6 + Int(lcg_next(state) % 18), 4, state)
        refs.append(r^)
        qs.append(q^)

    var models: List[Scoring] = [
        Scoring.uniform(1, -1, -1, -1),
        Scoring.dna(),
        Scoring.uniform(2, -2, -4, -2),
        Scoring.uniform(4, -4, -8, -4),
    ]
    var want_scales: List[Int] = [1, 2, 2, 4]
    var names: List[String] = ["s1", "s2_mm2", "s2_2242", "s4"]

    for m_idx in range(len(models)):
        var scoring = models[m_idx].copy()
        assert_equal(scoring.penalties().value().scale, want_scales[m_idx])
        for eqx_flag in [True, False]:
            var base = alignments(refs, qs, scoring, Mode.GLOBAL, eqx=eqx_flag, placement=Placement.on_cpu(1))
            for i in range(len(refs)):
                var single = align(refs[i], qs[i], scoring, Mode.GLOBAL, eqx=eqx_flag)
                assert_same_alignment(
                    base[i], single, String("sc_fused single ", names[m_idx], " eqx=", eqx_flag, " i=", i)
                )
            for t in thread_counts():
                var got = alignments(refs, qs, scoring, Mode.GLOBAL, eqx=eqx_flag, placement=Placement.on_cpu(t))
                assert_equal(len(got), len(base))
                for i in range(len(base)):
                    assert_same_alignment(
                        got[i], base[i], String("sc_fused det ", names[m_idx], " eqx=", eqx_flag, " t=", t, " i=", i)
                    )

    # Exact split-budget fallback around `scale=2` across 1T / 4T / 18T.
    var s2 = Scoring.uniform(2, -2, -4, -2)
    var s2_pen = s2.penalties().value()
    var probe_r = refs[20]
    var probe_q = qs[20]
    var probe_full = align(probe_r, probe_q, s2, Mode.GLOBAL, eqx=True)
    var len_sum = probe_r.byte_length() + probe_q.byte_length()
    var u_cost = (s2_pen.reward * len_sum - 2 * probe_full.score) // (2 * s2_pen.scale)
    var exact_req = 2 * (u_cost + 1) * (len_sum + 1)
    var wrong_half_req = 2 * (u_cost // 2 + 1) * (len_sum + 1)
    var tight_mem = ((((wrong_half_req + exact_req) // 2) * KEPT_BYTES) // 60) * 60
    assert_true(wrong_half_req <= tight_mem // KEPT_BYTES and tight_mem // KEPT_BYTES < exact_req)

    for eqx_flag in [True, False]:
        var base_t = alignments(
            refs, qs, s2, Mode.GLOBAL, eqx=eqx_flag, placement=Placement.on_cpu(1), max_memory=tight_mem
        )
        for i in range(len(refs)):
            var single_t = align(refs[i], qs[i], s2, Mode.GLOBAL, eqx=eqx_flag, max_memory=tight_mem)
            assert_same_alignment(base_t[i], single_t, String("sc_tight single eqx=", eqx_flag, " i=", i))
        for t in thread_counts():
            var got_t = alignments(
                refs, qs, s2, Mode.GLOBAL, eqx=eqx_flag, placement=Placement.on_cpu(t), max_memory=tight_mem
            )
            for i in range(len(base_t)):
                assert_same_alignment(got_t[i], base_t[i], String("sc_tight det eqx=", eqx_flag, " t=", t, " i=", i))

    # Unknown-letter pairs mixed into a >64-pair batch must raise consistently across 1T / 4T / 18T.
    var bad_refs = refs.copy()
    var bad_qs = qs.copy()
    bad_refs[4] = "ACGTNACGT"
    bad_refs[40] = "acgtACGT"
    bad_refs[80] = "XYZ"
    for t in [1, 4, 18]:
        with assert_raises():
            _ = alignments(bad_refs, bad_qs, s2, Mode.GLOBAL, eqx=True, placement=Placement.on_cpu(t))


def test_unknown_letters_multithread_determinism() raises:
    """Determinism across `threads = 1, 4, 18` for SIMD `unknown_letters` on >4096 pairs so
    `spread()` dispatches multiple workers, covering all 256 bytes and all filter modes."""
    var alphabets: List[String] = [
        "",
        "A",
        "AC",
        "ACGT",
        "ACac",
        "0123",
        "Aa",
        "ACGacg",
        "ACGTacgt",
        "ACGTN",
        "ACGTacg",
        "ACDEFGHIKLMNPQRSTVWY",
    ]
    var lengths: List[Int] = [0, 1, 7, 15, 16, 17, 31, 32, 33]
    var pairs = 8256  # > 2 * 4096 to exercise multi-worker spread().
    var state: UInt64 = 0x517CC1B727220A95

    for a_idx in range(len(alphabets)):
        var ab = alphabets[a_idx]
        var codes = code_table(ab)
        var ab_bytes = ab.as_bytes()
        var has_ab = len(ab_bytes) > 0
        var firsts = List[String](capacity=pairs)
        var seconds = List[String](capacity=pairs)
        var want = List[Bool](capacity=pairs)

        for i in range(pairs):
            var l1 = lengths[i % len(lengths)]
            var l2 = lengths[(i * 5 + 3) % len(lengths)]
            var b1 = List[UInt8](capacity=l1)
            var b2 = List[UInt8](capacity=l2)
            for p in range(l1):
                if has_ab:
                    b1.append(ab_bytes[(i + p) % len(ab_bytes)])
                else:
                    b1.append(UInt8(ord("A")))
            for p in range(l2):
                if has_ab:
                    b2.append(ab_bytes[(i * 3 + p) % len(ab_bytes)])
                else:
                    b2.append(UInt8(ord("C")))
            # Inject every byte value `0x00..0xFF` across both operands and start/mid/end positions.
            var bad = False
            if i % 3 == 0 and l1 > 0:
                var pos = (i // 3) % l1
                var byte_val = UInt8((Int(lcg_next(state) >> 40)) & 0xFF) if i >= 512 else UInt8(i % 256)
                b1[pos] = byte_val
            elif i % 3 == 1 and l2 > 0:
                var pos = (i // 3) % l2
                var byte_val = UInt8((Int(lcg_next(state) >> 40)) & 0xFF) if i >= 512 else UInt8(i % 256)
                b2[pos] = byte_val
            for byte in b1:
                if codes[Int(byte)] == UNKNOWN_SYMBOL:
                    bad = True
            for byte in b2:
                if codes[Int(byte)] == UNKNOWN_SYMBOL:
                    bad = True
            firsts.append(text_of(Span(b1)))
            seconds.append(text_of(Span(b2)))
            want.append(bad)

        var base = unknown_letters(firsts, seconds, ab, 1)
        assert_equal(len(base), pairs, String("unknown_det len ab=", ab))
        for i in range(pairs):
            assert_equal(base[i], want[i], String("unknown_det oracle ab=", ab, " i=", i))
        for t in [4, 18]:
            var got = unknown_letters(firsts, seconds, ab, t)
            assert_equal(len(got), pairs, String("unknown_det len ab=", ab, " t=", t))
            for i in range(pairs):
                assert_equal(got[i], base[i], String("unknown_det ab=", ab, " t=", t, " i=", i))


# endregion Determinism Tests


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
