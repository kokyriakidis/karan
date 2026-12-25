"""
The command line of karan: pairs of sequences in, their exact alignments out, as a table, SAM or
PAF.

    pixi run build-cli                                   # build/cli: the program and its runtime libraries
    build/cli/karan reference.fa reads.fq      # every read against the one reference
    build/cli/karan -r ACGTACGT -q ACGTTCGT    # one pair given whole
    build/cli/karan --pairs pairs.tsv          # name, reference, query a line

Run with `--help` for every option (see `USAGE`).
"""

from std.collections import Dict
from std.sys import argv, exit, stderr

from karan.common import hardware_threads, spread, thread_count

from karan import (
    Alignment,
    Anchor,
    Band,
    Costs,
    DEFAULT_MAX_MEMORY,
    Mode,
    Ties,
    alignments,
    distances,
)

comptime USAGE = """usage: karan [options] REFERENCE QUERY
       karan [options] -r SEQUENCE -q SEQUENCE
       karan [options] --pairs PAIRS.tsv

Aligns each query to its reference exactly and prints one line per pair.

Inputs:
  REFERENCE QUERY      FASTA or FASTQ files: the i-th query against the i-th reference, or every query
                       against the reference when the reference file holds one sequence
  -r, -q SEQUENCE      one reference and one query, given whole
  --pairs FILE         a file of `name<TAB>reference<TAB>query` lines

Costs (an alignment minimizes them):
  --costs edit                     unit costs, the edit distance (the default)
  --costs linear:X,G               a substitution X, every gapped letter G
  --costs affine:X,O,E             a gap of k letters O + kE (WFA2-lib's default is affine:4,6,2)
  --costs two-piece:X,O,E,O2,E2    a gap the less of O + kE and O2 + kE2 (minimap2's -O, -E)
  --deletions O,E[,O2,E2]          deletions, reference letters alone, priced apart (bwa's -O del,ins)

Modes:
  --mode global                    both sequences end to end (the default)
  --mode infix                     the whole query inside the reference
  --mode prefix | suffix           the whole query against a prefix, or a suffix, of the reference
  --mode ends:RS,RE,QS,QE          so many letters free at each end of each; the reference inside the
                                   query is ends:0,0,Q,Q with Q its length or more
  --mode local:A                   Smith-Waterman, a match earning A
  --mode overlap:A                 every end gap free, a match earning A
  --mode extension:A[,end]         fixed at the start (or end) of both, a match earning A
  --match-score A                  free ends rewarded: the best score rather than the least cost
  --zdrop Z                        an extension gives up past a fall of Z (KSW2's Z-drop)
  --end-bonus B                    an extension reaches the read's end when within B of its best (KSW2's)

Options:
  --band W | --band LOW,HIGH       every move within diagonals -W..=W, or LOW..=HIGH
  --max-cost C                     pairs costing more than C reported as unaligned
  --ties ksw2 | left | right       equally good alignments: KSW2's (minimap2's, the default), every edit
                                   left, or right (WFA2-lib's CIGAR)
  --cigar-m                        M for matches and substitutions alike, not = and X
  --both-strands                   also align each query's reverse complement, keep the better
  --distance                       the cost alone, no alignment
  --format tsv | sam | paf         the output (tsv by default)
  --threads N                      threads, every one this process may use by default
  --max-memory BYTES               the fronts kept for a traceback, about 80 MB by default
  -h, --help                       this text
"""


@fieldwise_init
struct Record(Copyable, Movable):
    """A FASTA or FASTQ record: its name, up to the first space, and its sequence."""

    var name: String
    var sequence: String


def fail(message: String):
    """Prints `message` to standard error and exits with status 2, as for a bad command line."""
    print("karan:", message, file=stderr)
    exit(2)


def read_records(path: String) raises -> List[Record]:
    """A FASTA or FASTQ file's records, each sequence upper case, whitespace dropped."""
    var text = open(path, "r").read()
    var lines = text.split("\n")
    var records = List[Record]()
    var index = 0
    while index < len(lines):
        var line = String(lines[index].strip())
        index += 1
        if line.byte_length() == 0:
            continue
        if line.startswith(">"):
            var name = record_name(line.removeprefix(">"), path)
            var sequence = String()
            while index < len(lines) and not String(lines[index]).startswith(">"):
                sequence += cleaned(String(lines[index]), path)
                index += 1
            records.append(Record(name, sequence))
        elif line.startswith("@"):
            var name = record_name(line.removeprefix("@"), path)
            # The sequence line, its `+` line and as many qualities, each a line of its own.
            if index + 2 >= len(lines):
                raise Error(String(path, ": the FASTQ record `", name, "` is cut short"))
            var sequence = cleaned(String(lines[index]), path)
            var plus = String(lines[index + 1].strip())
            var qualities = String(lines[index + 2].strip())
            if not plus.startswith("+") or qualities.byte_length() != sequence.byte_length():
                raise Error(String(path, ": the FASTQ record `", name, "` lacks its `+` line or its qualities"))
            index += 3
            records.append(Record(name, sequence))
        else:
            raise Error(String(path, ": neither FASTA nor FASTQ at `", line, "`"))
    return records^


def cleaned(line: String, path: String) raises -> String:
    """A sequence line from a file, upper-cased: whitespace anywhere in it dropped, ASCII alone, as `literal` takes
    a sequence on the command line."""
    var out = String()
    for word in line.split():
        out += String(word)
    for byte in out.as_bytes():
        if byte >= 0x80:
            raise Error(String(path, ": ASCII letters alone in a sequence"))
    return out.upper()


def record_name(header: StringSpan, path: String) raises -> String:
    """A record's name: its header up to the first space or tab, which SAM and PAF take as a field."""
    var words = String(header).split()
    if len(words) == 0:
        raise Error(String(path, ": a record without a name"))
    return String(words[0])


def literal(option: String, value: String) -> String:
    """A sequence given on the command line, upper-cased: ASCII alone. Its bytes come as they are, unchecked
    as UTF-8, and upper-casing a malformed one wrote the bytes the library ends its sequences with."""
    for byte in value.as_bytes():
        if byte >= 0x80:
            fail(String(option, ": ASCII letters alone"))
    return value.upper()


def numbers(text: String) raises -> List[Int]:
    """The integers of a comma-separated list, as `--band` and `--costs` take them."""
    var out = List[Int]()
    for part in text.split(","):
        out.append(Int(String(part)))
    return out^


def costs_of(text: String) raises -> Costs:
    """The `Costs` a `--costs` value names: `edit`, `linear:X,G`, `affine:X,O,E` or `two-piece:X,O,E,O2,E2`."""
    if len(text.split(":")) > 2:
        raise Error(String("--costs ", text, ": one value list"))
    var kind = String(text.split(":")[0])
    var values = numbers(String(text.split(":")[1])) if ":" in text else List[Int]()
    if kind == "edit" and ":" not in text:
        return Costs.edit()
    if kind == "linear" and len(values) == 2:
        return Costs.linear(values[0], values[1])
    if kind == "affine" and len(values) == 3:
        return Costs.affine(values[0], values[1], values[2])
    if kind == "two-piece" and len(values) == 5:
        return Costs.two_piece(values[0], values[1], values[2], values[3], values[4])
    raise Error(String("--costs ", text, ": edit, linear:X,G, affine:X,O,E or two-piece:X,O,E,O2,E2"))


def mode_of(text: String, match_score: Int, zdrop: Int, end_bonus: Int) raises -> Mode:
    """The `Mode` a `--mode` value names; free ends take `--match-score` when above zero, an extension
    `--zdrop` and `--end-bonus` when zero or more, and the other modes their reward from the value itself."""
    if len(text.split(":")) > 2:
        raise Error(String("--mode ", text, ": one value list"))
    var kind = String(text.split(":")[0])
    var values = numbers(String(text.split(":")[1])) if ":" in text and not text.endswith(",end") else List[Int]()
    var mode: Mode
    if kind in ["global", "infix", "prefix", "suffix"] and ":" in text:
        raise Error(String("--mode ", text, ": ", kind, " takes no values"))
    if kind == "global":
        mode = Mode.GLOBAL
    elif kind == "infix":
        mode = Mode.INFIX
    elif kind == "prefix":
        mode = Mode.PREFIX
    elif kind == "suffix":
        mode = Mode.SUFFIX
    elif kind == "ends" and len(values) == 4:
        mode = Mode.ends_free(
            reference_start=values[0], reference_end=values[1], query_start=values[2], query_end=values[3]
        )
    elif kind == "local" and len(values) == 1:
        return Mode.local(values[0])
    elif kind == "overlap" and len(values) == 1:
        # An overlap is free ends to the library, so the guard on `--match-score` after this would let it pass.
        if match_score > 0:
            fail("--match-score: free ends alone; local, overlap and extension take their reward in --mode")
        return Mode.overlap(values[0])
    elif kind == "extension":
        var parts = List[String]()
        if ":" in text:
            for part in String(text.split(":")[1]).split(","):
                parts.append(String(part))
        if len(parts) == 0 or len(parts) > 2 or (len(parts) == 2 and parts[1] != "end"):
            raise Error(String("--mode ", text, ": extension:R or extension:R,end"))
        var reward = Int(String(parts[0]))
        var anchor = Anchor.END if text.endswith(",end") else Anchor.START
        var drop = Optional[Int](zdrop) if zdrop >= 0 else None
        var bonus = Optional[Int](end_bonus) if end_bonus >= 0 else None
        return Mode.extension(reward, anchor, zdrop=drop, end_bonus=bonus)
    else:
        raise Error(String("--mode ", text, ": see --help"))
    return mode.with_match_score(match_score) if match_score > 0 else mode


def reverse_complement(sequence: String) -> String:
    """`sequence` read backward with A and T, C and G swapped; any other letter is kept as it is."""
    var bytes = sequence.as_bytes()
    var out = List[UInt8](capacity=len(bytes))
    for index in range(len(bytes) - 1, -1, -1):
        var letter = bytes[index]
        if letter == UInt8(ord("A")):
            letter = UInt8(ord("T"))
        elif letter == UInt8(ord("T")):
            letter = UInt8(ord("A"))
        elif letter == UInt8(ord("C")):
            letter = UInt8(ord("G"))
        elif letter == UInt8(ord("G")):
            letter = UInt8(ord("C"))
        out.append(letter)
    return String(unsafe_from_utf8=out)


def better(first: Alignment, second: Alignment, scored: Bool) -> Bool:
    """Whether `second` beats `first`: a higher score for a mode with a reward, else a lower cost."""
    return second.score > first.score if scored else second.cost < first.cost


def main():
    """Runs the command line, a failure printed as one line with exit status 2."""
    try:
        run()
    except error:
        # The library's refusals and a bad file both come back as a line, not a stack trace.
        fail(String(String(error).removeprefix("karan: ")))


@fieldwise_init
struct CliConfig(Copyable, Movable):
    """Parsed and validated command-line options and input selectors."""

    var positional: List[String]
    var literal_reference: Optional[String]
    var literal_query: Optional[String]
    var pairs_file: Optional[String]
    var costs: Costs
    var mode: Mode
    var band: Band
    var max_cost: Int
    var ties: Ties
    var eqx: Bool
    var both_strands: Bool
    var cost_only: Bool
    var format: String
    var threads: Optional[Int]
    var memory: Int


@fieldwise_init
struct PairInputs(Copyable, Movable):
    """Loaded sequence pairs ready for alignment and output formatting."""

    var names: List[String]
    var reference_names: List[String]
    var references: List[String]
    var queries: List[String]


def _parse_args() raises -> Optional[CliConfig]:
    """Parses and validates `argv()`; prints help and returns `None` for `-h`/`--help`."""
    var arguments = argv()
    var positional = List[String]()
    var literal_reference = Optional[String]()
    var literal_query = Optional[String]()
    var pairs_file = Optional[String]()
    var costs_text = String("edit")
    var deletions = Optional[String]()
    var mode_text = String("global")
    var match_score = 0
    var zdrop = -1
    var end_bonus = -1
    var band = Band()
    var max_cost = -1
    var ties = Ties.KSW2
    var eqx = True
    var both_strands = False
    var cost_only = False
    var format = String("tsv")
    var format_given = False
    var threads = Optional[Int]()
    var memory = DEFAULT_MAX_MEMORY
    var index = 1
    while index < len(arguments):
        var argument = String(arguments[index])
        var has_value = index + 1 < len(arguments)
        var value = String(arguments[index + 1]) if has_value else String()
        if argument == "-h" or argument == "--help":
            print(USAGE)
            return None
        var takes_value = argument in [
            "-r",
            "-q",
            "--pairs",
            "--costs",
            "--deletions",
            "--mode",
            "--match-score",
            "--zdrop",
            "--end-bonus",
            "--band",
            "--max-cost",
            "--ties",
            "--format",
            "--threads",
            "--max-memory",
        ]
        if takes_value and not has_value:
            fail(String(argument, " needs a value"))
        if argument == "-r":
            literal_reference = literal(argument, value)
        elif argument == "-q":
            literal_query = literal(argument, value)
        elif argument == "--pairs":
            pairs_file = value
        elif argument == "--costs":
            costs_text = value
        elif argument == "--deletions":
            deletions = value
        elif argument == "--mode":
            mode_text = value
        elif argument == "--match-score":
            match_score = Int(value)
            if match_score <= 0:
                fail("--match-score: above zero")
        elif argument == "--zdrop":
            zdrop = Int(value)
            if zdrop < 0:
                fail("--zdrop: zero or more")
        elif argument == "--end-bonus":
            end_bonus = Int(value)
            if end_bonus < 0:
                fail("--end-bonus: zero or more")
        elif argument == "--band":
            var edges = numbers(value)
            if len(edges) != 1 and len(edges) != 2:
                fail("--band: W, or LOW,HIGH")
            band = Band.around(edges[0]) if len(edges) == 1 else Band(edges[0], edges[1])
        elif argument == "--max-cost":
            max_cost = Int(value)
            if max_cost < 0:
                fail("--max-cost: zero or more")
        elif argument == "--ties":
            if value != "ksw2" and value != "left" and value != "right":
                fail("--ties: ksw2, left or right")
            ties = Ties.RIGHT if value == "right" else (Ties.LEFT if value == "left" else Ties.KSW2)
        elif argument == "--format":
            if value != "tsv" and value != "sam" and value != "paf":
                fail("--format: tsv, sam or paf")
            format = value
            format_given = True
        elif argument == "--threads":
            var count = Int(value)
            if count < 0:
                fail("--threads: a count of zero or more")
            threads = count
        elif argument == "--max-memory":
            memory = Int(value)
            if memory < 0:
                fail("--max-memory: zero or more bytes (zero for the default)")
            if memory == 0:
                memory = DEFAULT_MAX_MEMORY
        elif argument == "--cigar-m":
            eqx = False
        elif argument == "--both-strands":
            both_strands = True
        elif argument == "--distance":
            cost_only = True
        elif argument.startswith("-"):
            fail(String("unknown option ", argument, "; see --help"))
        else:
            positional.append(argument)
        index += 2 if takes_value else 1

    var costs = costs_of(costs_text)
    if deletions:
        var values = numbers(deletions.value())
        if len(values) == 2:
            costs = costs.with_deletions(values[0], values[1])
        elif len(values) == 4:
            costs = costs.with_deletions(values[0], values[1], values[2], values[3])
        else:
            fail("--deletions: O,E or O,E,O2,E2")
    var mode = mode_of(mode_text, match_score, zdrop, end_bonus)
    # Options that would otherwise be dropped without a word.
    if match_score > 0 and mode.kind != Mode.ENDS:
        fail("--match-score: free ends alone; local, overlap and extension take their reward in --mode")
    if (zdrop >= 0 or end_bonus >= 0) and mode.kind != Mode.EXTENSION:
        fail("--zdrop and --end-bonus: an extension alone")
    if mode.is_scored() and max_cost >= 0:
        fail("--max-cost: a mode with a match score takes no cap")
    if cost_only and (both_strands or format_given):
        fail("--distance prints costs alone, on the forward strand, as tsv")
    return CliConfig(
        positional^,
        literal_reference^,
        literal_query^,
        pairs_file^,
        costs,
        mode,
        band,
        max_cost,
        ties,
        eqx,
        both_strands,
        cost_only,
        format^,
        threads,
        memory,
    )


def _load_pairs(config: CliConfig) raises -> PairInputs:
    """Loads sequence pairs from `-r`/`-q`, `--pairs`, or FASTA/FASTQ positional files."""
    var names = List[String]()
    var reference_names = List[String]()
    var references = List[String]()
    var queries = List[String]()
    if config.literal_reference or config.literal_query:
        if not config.literal_reference or not config.literal_query:
            fail("-r and -q come together")
        names.append("query")
        reference_names.append("reference")
        references.append(config.literal_reference.value())
        queries.append(config.literal_query.value())
    elif config.pairs_file:
        var pairs_path = config.pairs_file.value()
        for raw in open(pairs_path, "r").read().split("\n"):
            var line = String(raw).removesuffix("\r")
            if line.byte_length() == 0:
                continue
            var fields = line.split("\t")
            if len(fields) < 3:
                fail(String(pairs_path, ": a line without name, reference and query"))
            names.append(String(fields[0]))
            reference_names.append(String(fields[0]))
            references.append(cleaned(String(fields[1]), pairs_path))
            queries.append(cleaned(String(fields[2]), pairs_path))
    elif len(config.positional) == 2:
        var targets = read_records(config.positional[0])
        var reads = read_records(config.positional[1])
        if len(targets) != 1 and len(targets) != len(reads):
            fail("the reference file holds one sequence, or as many as the query file")
        for item in range(len(reads)):
            ref target = targets[0 if len(targets) == 1 else item]
            names.append(reads[item].name)
            reference_names.append(target.name)
            references.append(target.sequence)
            queries.append(reads[item].sequence)
    else:
        print(USAGE)
        exit(2)
    return PairInputs(names^, reference_names^, references^, queries^)


def _reverse_complement_all(queries: List[String], workers: Int) -> List[String]:
    """Computes the reverse complement of every query, parallelized across `workers` when beneficial."""
    var pair_count = len(queries)
    if workers > 1 and pair_count > 1:
        var flipped = List[String](length=pair_count, fill=String())
        var flip_ptr = flipped.unsafe_ptr()
        var q_ptr = queries.unsafe_ptr()

        def rc_stretch(stretch: Int) {imm pair_count, imm workers, imm q_ptr, imm flip_ptr}:
            for pair in range(pair_count * stretch // workers, pair_count * (stretch + 1) // workers):
                flip_ptr[unsafe_offset=pair] = reverse_complement(q_ptr[unsafe_offset=pair])

        spread(rc_stretch, workers, workers)
        return flipped^
    var flipped = List[String](capacity=pair_count)
    for query in queries:
        flipped.append(reverse_complement(query))
    return flipped^


def _print_sam_header(inputs: PairInputs):
    """Prints the SAM header lines (`@HD`, unique `@SQ`, `@PG`)."""
    print("@HD\tVN:1.6\tSO:unsorted")
    var seen = Dict[String, Int]()
    for pair in range(len(inputs.references)):
        var length = inputs.references[pair].byte_length()
        var known = seen.get(inputs.reference_names[pair])
        if not known:
            seen[inputs.reference_names[pair]] = length
            print(String("@SQ\tSN:", inputs.reference_names[pair], "\tLN:", length))
        elif known.value() != length:
            fail(
                String(
                    "two references named ",
                    inputs.reference_names[pair],
                    " of different lengths, which SAM cannot tell apart",
                )
            )
    print("@PG\tID:karan\tPN:karan")


def _format_pair_line(
    format: String,
    name: String,
    ref_name: String,
    reference: String,
    query: String,
    strand: String,
    var found: Optional[Alignment],
) -> String:
    """Formats one alignment result as `tsv`, `sam`, or `paf` (empty string for unaligned PAF)."""
    var length = query.byte_length()
    # SAM writes an empty sequence as `*`, and an alignment of no letters is no mapping.
    var sequence = query if length > 0 else String("*")
    if format == "sam" and found and found.value().cigar.byte_length() == 0:
        found = None
    if not found:
        if format == "sam":
            # Flag 4: the read is unmapped.
            return String(name, "\t4\t*\t0\t0\t*\t*\t0\t0\t", sequence, "\t*")
        if format == "tsv":
            return String(name, "\t", ref_name, "\t*\t*\t*\t*\t*\t*\t*\t*")
        return String()
    ref hit = found.value()
    if format == "tsv":
        return String(
            name,
            "\t",
            ref_name,
            "\t",
            strand,
            "\t",
            hit.cost,
            "\t",
            hit.score,
            "\t",
            hit.reference_start,
            "\t",
            hit.reference_end,
            "\t",
            hit.query_start,
            "\t",
            hit.query_end,
            "\t",
            hit.cigar,
        )
    if format == "sam":
        # Flag 16 marks the reverse strand; a mapping quality of 255 is none given.
        var flag = 16 if strand == "-" else 0
        return String(
            name,
            "\t",
            flag,
            "\t",
            ref_name,
            "\t",
            hit.reference_start + 1,
            "\t255\t",
            hit.clipped_cigar(length),
            "\t*\t0\t0\t",
            sequence,
            "\t*\tNM:i:",
            hit.edit_distance(reference, query),
            "\tMD:Z:",
            hit.mismatch_string(reference, query),
            "\tAS:i:",
            hit.score,
        )
    var counted = hit.counts(reference, query)
    var columns = counted.matches + counted.mismatches + counted.deleted + counted.inserted
    # PAF counts the query's coordinates on the forward strand.
    var query_start = hit.query_start if strand == "+" else length - hit.query_end
    var query_end = hit.query_end if strand == "+" else length - hit.query_start
    return String(
        name,
        "\t",
        length,
        "\t",
        query_start,
        "\t",
        query_end,
        "\t",
        strand,
        "\t",
        ref_name,
        "\t",
        reference.byte_length(),
        "\t",
        hit.reference_start,
        "\t",
        hit.reference_end,
        "\t",
        counted.matches,
        "\t",
        columns,
        "\t255\tNM:i:",
        counted.mismatches + counted.deleted + counted.inserted,
        "\tAS:i:",
        hit.score,
        "\tcg:Z:",
        hit.cigar,
    )


def _emit_alignments(
    config: CliConfig,
    inputs: PairInputs,
    forward: List[Optional[Alignment]],
    reverse: List[Optional[Alignment]],
    flipped: List[String],
    workers: Int,
):
    """Prints the format header and every pair's formatted line in input order."""
    var format = config.format
    if format == "sam":
        _print_sam_header(inputs)
    elif format == "tsv":
        print("query\treference\tstrand\tcost\tscore\treference_start\treference_end\tquery_start\tquery_end\tcigar")

    var pair_count = len(inputs.references)
    var lines = List[String](length=pair_count, fill=String())
    var lines_ptr = lines.unsafe_ptr()
    var fwd_ptr = forward.unsafe_ptr()
    var rev_ptr = reverse.unsafe_ptr()
    var ref_ptr = inputs.references.unsafe_ptr()
    var q_ptr = inputs.queries.unsafe_ptr()
    var flip_ptr = flipped.unsafe_ptr()
    var name_ptr = inputs.names.unsafe_ptr()
    var ref_name_ptr = inputs.reference_names.unsafe_ptr()
    var both_strands = config.both_strands
    var scored_mode = config.mode.is_scored()

    def format_stretch(
        stretch: Int,
    ) {
        imm pair_count,
        imm workers,
        imm both_strands,
        imm scored_mode,
        imm format,
        imm fwd_ptr,
        imm rev_ptr,
        imm ref_ptr,
        imm q_ptr,
        imm flip_ptr,
        imm name_ptr,
        imm ref_name_ptr,
        imm lines_ptr,
    }:
        for pair in range(pair_count * stretch // workers, pair_count * (stretch + 1) // workers):
            var strand = "+"
            var found = fwd_ptr[unsafe_offset=pair].copy()
            var query = q_ptr[unsafe_offset=pair]
            if (
                both_strands
                and rev_ptr[unsafe_offset=pair]
                and (not found or better(found.value(), rev_ptr[unsafe_offset=pair].value(), scored_mode))
            ):
                found = rev_ptr[unsafe_offset=pair].copy()
                strand = "-"
                query = flip_ptr[unsafe_offset=pair]
            lines_ptr[unsafe_offset=pair] = _format_pair_line(
                format,
                name_ptr[unsafe_offset=pair],
                ref_name_ptr[unsafe_offset=pair],
                ref_ptr[unsafe_offset=pair],
                query,
                strand,
                found^,
            )

    if workers > 1 and pair_count > 1:
        spread(format_stretch, workers, workers)
    else:
        format_stretch(0)
    for line in lines:
        if line.byte_length() > 0:
            print(line)


def run() raises:
    """Reads the options and the pairs, aligns every pair and prints a line for each in the format asked."""
    var parsed = _parse_args()
    if not parsed:
        return
    var config = parsed.take()
    var inputs = _load_pairs(config)
    # The executable, not the library, spreads the work: every thread this process may use, unless asked.
    var threads = config.threads if config.threads else Optional[Int](hardware_threads())
    var cap = config.max_cost if config.max_cost >= 0 else Int.max
    if config.cost_only:
        var found = distances(
            inputs.references,
            inputs.queries,
            config.costs,
            config.mode,
            max_cost=cap,
            band=config.band,
            threads=threads,
        )
        print("query\treference\tcost")
        for pair in range(len(found)):
            print(
                inputs.names[pair],
                inputs.reference_names[pair],
                String(found[pair].value()) if found[pair] else "*",
                sep="\t",
            )
        return

    var forward = alignments(
        inputs.references,
        inputs.queries,
        config.costs,
        config.mode,
        max_cost=cap,
        band=config.band,
        ties=config.ties,
        eqx=config.eqx,
        threads=threads,
        max_memory=config.memory,
    ) if not config.mode.is_scored() else _scored(
        inputs.references,
        inputs.queries,
        config.costs,
        config.mode,
        config.band,
        config.ties,
        config.eqx,
        threads,
        config.memory,
    )
    var workers = thread_count(threads.or_else(1), len(inputs.references))
    var reverse = List[Optional[Alignment]]()
    var flipped = List[String]()
    if config.both_strands:
        flipped = _reverse_complement_all(inputs.queries, workers)
        reverse = alignments(
            inputs.references,
            flipped,
            config.costs,
            config.mode,
            max_cost=cap,
            band=config.band,
            ties=config.ties,
            eqx=config.eqx,
            threads=threads,
            max_memory=config.memory,
        ) if not config.mode.is_scored() else _scored(
            inputs.references,
            flipped,
            config.costs,
            config.mode,
            config.band,
            config.ties,
            config.eqx,
            threads,
            config.memory,
        )
    _emit_alignments(config, inputs, forward, reverse, flipped, workers)


def _scored(
    references: List[String],
    queries: List[String],
    costs: Costs,
    mode: Mode,
    band: Band,
    ties: Ties,
    eqx: Bool,
    threads: Optional[Int],
    memory: Int,
) raises -> List[Optional[Alignment]]:
    """Every pair's alignment under a mode with a match score, which takes no cap, so every pair is aligned."""
    var out = List[Optional[Alignment]]()
    for found in alignments(
        references, queries, costs, mode, band=band, ties=ties, eqx=eqx, threads=threads, max_memory=memory
    ):
        out.append(found.copy())
    return out^
