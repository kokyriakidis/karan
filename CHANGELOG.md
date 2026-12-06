# Changelog

Every release's changes, newest first. A tag `vX.Y.Z` publishes the section of that version as the
release's notes (see `.github/workflows/release.yml`).

## [Unreleased]

## [0.1.0] - 2026-12-06

The first release: exact pairwise alignment in every mode, from Mojo, C, C++, Python and the command
line.

Licensed under the MIT License (see LICENSE and NOTICE).

Formerly dinara-align: the project, the Mojo and Python packages (`karan`), the command line (`karan`)
and the C library (`libkaran`, `karan.h`, `karan_*`, `KARAN_*`, `karan::`) all take the one name.

### Layout

- No module imports one above it: `gap_affine` and `differences` no longer import each other (`penalties` holds the
  wavefront's costs and every conversion from `Costs`), and `gap_affine` no longer holds the other engines' memory
  (`search_space.SearchSpace`, over `gap_affine.WavefrontSpace`). `api` holds the public calls alone; `engines`
  chooses one pair's engine and `batches` runs many. Code that imported `SearchSpace` from `karan.gap_affine` imports
  it from `karan.search_space`; the internals `karan.api` gave (`cost_within`, `aligned_within`, `each_pair`, ...)
  come from `karan.engines` and `karan.batches`, `aligned` and `aligned_within` still through `karan.api` too.
- `LongAlignment.runs()`: its CIGAR as the rest of the library's runs, one reader for both.


Found by six reviews of the package and by running every test and fuzzer with all bounds checks on
(`-D ASSERT=all`), each with a test of its own:

- A base's 2-bit code (a byte 0 to 3) matched its letter in the bit-parallel engine alone, so a distance could
  change with a cap; a code now matches only itself in every engine, codes on both sides keeping the fast path.
- A real 0xFE or 0xFF byte matched a sequence's end marker in the wavefront (a false `OUTSIDE_BAND`, or a read past
  the sequence): the byte-span calls refuse it, as the C API did.
- Capped batches raised for a pair outside the band when the cap was `Int.MAX`, failing whole CLI and Python runs
  with `--band`; they answer None, and only the uncapped batches raise.
- The `Alignment` helpers read the runs of an alignment asked for as `runs`.
- The two-ended unit-cost search read the last front from freed memory once its rows outgrew the room set aside
  (`diagonal.grow_to` held a pointer across the list's resize).
- The seed heuristic counted every seed's edit when the second sequence was one seed long (12 letters for exact
  seeds, 15 or 16 for inexact ones), 1 or 2 over the cost where a window matched; the gap heuristic stands in
  there.
- Batches of `alignments` under the default `Ties.KSW2` traced short pairs in the lanes by `LEFT` and wrote each
  again by KSW2's rule, 4 to 21 times slower than each pair's own search walking KSW2's order (150 bp at 1%:
  18.9 to 1.6 µs a pair); global ones skip the lanes, from Mojo and C alike. The CIGARs are the same.
- `karan --max-memory 0` aligned in no memory at all, where its own message calls zero the default.
- An extension with a Z-drop stops where minimap2 does: its stop is minimap2's own (`ksw2.ksw_extension_stop`,
  `ksw_extd2` with its generic table for a `Scoring`), where karan's searches had given up on every alignment
  still growing rather than on each anti-diagonal's best cell at or past the best, so they stopped earlier; an
  empty side now aligns nothing, end bonus or not, as in KSW2. Costs past KSW2's eight-bit cells, deletions
  priced apart and a band keep karan's own search.
- `Ties.KSW2` on a single extension, local or free-end alignment wrote the span's CIGAR again by KSW2's rule in a
  sweep of its own (`ksw_ties.ksw_cigar`), 5 to 15 times the search; the span is now aligned as a global alignment is,
  the wavefront walking KSW2's order itself, `ksw_cigar` left for where it cannot: a 150 bp extension at 1% 22.0 to
  5.3 µs, a 5 kbp one at 2% 871 to 203. The CIGARs are the same.
- A batch asked for every core waited 64 to 148 µs a parallel call on the runtime's last thread to start, where all
  but one took 13 to 33; the batches' short passes (dealing, counting, placing, checking) and the lanes' sweeps now
  take one core fewer (`short_workers`), the per-pair searches every core: 500 pairs' distances on ten threads 1.0
  to 0.13 ms, 2,000 1.55 to 0.28, 200,000 25.8 to 21.2; affine alignments keep the tenth core's 6%.
- `LongAligner` sorted its anchors, chains and regions stably where minimap2's radix sort (klib's `rs_sort`) leaves
  equal keys in an order of its own past 64 of them; `chaining.radix_sort_128x` is klib's, its order the C's on
  44 arrays of up to 70,000 tied keys, fed each site's input in minimap2's order. On 2,221 HiFi records of another
  window two chain scores (`s1`) had differed from minimap2's; now every shared tag of 15,072 records over five
  windows is minimap2 2.28's. `LongAlignment.dp_max`, PAF's `ms`, is minimap2's `dp_max0`, before
  `mm_update_dp_max` rescales it, which it had been.
- An extension with a Z-drop sweeps every cell, as KSW2 with no band does, at the machine's widest vector.
- On the GPU a lone pair of 1 to 7 million cells came back as another equal alignment than in a batch, a lone
  pair's traceback held to a million cells; every pair is now held to `max_memory`, a lone pair of 1 to 2 kbp
  2 to 3.5 times slower (1.0 to 2.3 ms), alone on a device built for batches.
- `Ties.KSW2` returned a CIGAR that did not price to its cost once costs passed about 2^29.
- `ksw_extd2` set `qe` after swapping the gap pieces, the C before; the lanes and the GPU scored a wildcard of score
  zero `0`, KSW2 `-e2`; a long pair at large mismatch costs passed the lanes' sixteen bits and aligned off its band
  (`scores_fit`, enforced by `submit`).
- The command line kept whitespace and non-ASCII bytes inside sequence lines, dropped `--match-score` under an
  overlap, and took negative `--threads` and `--max-memory`; the C++ capped batches skipped the side check.
- An assert build stopped in `CigarWriter.finish`, on a byte it never wrote.

### Alignment

- A pair whose wavefront rings the bound from its lengths alone could pass `max_memory` is searched with its rings
  capped there, and refused only if they do pass it: at asm5's costs (`Costs.two_piece(40, 78, 7, 162, 3)`) two
  sequences of 80,900 letters one substitution apart align in 10 ms and 15 MB at `max_memory` 2 GiB, and two
  unrelated ones in 3.9 s and 630 MB, where both were refused before any search; `score` takes pairs of 5 kbp it
  refused under its 80 MB. A pair that is refused now is refused after the search has grown its rings to the cap
  (40 ms for two unrelated 80,900-letter sequences under `score`'s 80 MB; 171 ms and 285 MB for an infix of one
  80,900 in a window of 83 kbp at 2 GiB, whose free starts take every diagonal), with "this pair's fronts grew past
  N bytes". The rings and the kept fronts each stay within `max_memory`, as before, so a pair may take up to twice it. Pairs the bound admits take the same engine and answer, at the same speed. Extensions and scored modes keep
  the bound alone.
- `karan.ksw2`: minimap2's `ksw_extd2_sse` (2.31) ported line for line, so the same CIGARs as minimap2: two-piece
  gap costs, KSW2's choices among equal alignments (gaps as early as the score allows, or as late with `RIGHT`), its
  band, Z-drop, end bonus, exact or approximate maximum, extension-only and reversed-CIGAR modes. Byte for byte with
  the C on 23,000 random cases (600 kept in `tests/data`, `pixi run test-ksw2`); with sixty-four-lane vectors it fills
  1 kbp gaps faster than the C's SSE (0.65 s against 1.34 s for 2,000).
  `ksw_extd2[L, W]` computes `W` cells an instruction while following the C's `L`-wide vectors (the cells computed past
  a band's edge, which change results there): `ksw_extd2[16, 64]` is the C byte for byte at AVX-512's width (64-wide
  vectors alone differed from it on 19 of 9,812 of herro2's calls). On those calls it takes 0.75 s against the C's
  1.45 s: the exact maximum found 16 at a time (ties as the C's four-lane reduction breaks them), the arrays set up by
  `memset`, and each anti-diagonal's pieces run last to first so the shifted values come from one load.
- `karan.ksw2_lanes`: the same global gap filling for a batch of pairs at once, a pair a lane: the cells, codes and
  walk back of `ksw2`, so the same CIGARs wherever the band holds the alignment; twice as fast as `ksw2` on batches
  of like pieces. Each pair may have its own band (`bands`): its cells outside it held at minus infinity, so its
  CIGAR is the one its band gives alone, whatever pairs share its batch. A cell's code is kept as the eight
  comparisons that make it, each a mask of the batch's lanes, and the walk back decodes only what each step needs; a
  batch without a wildcard skips its check: 33 cycles a 32-lane step on Skylake-X, from 40.
- `karan.ksw2_gpu`: `ksw2_lanes` on a GPU (`ksw_lanes_gpu`): a warp a pair along its anti-diagonals, each lane a
  block of the pair's own band in registers, the codes stored a pair of anti-diagonals at a time and walked back on
  the GPU, so only CIGARs come home; every pair's CIGAR is the one `ksw_lanes` gives it alone in its band. About
  18 G cells/s on an RTX 2070, against 10 G for `ksw_lanes` on 10 Skylake-X cores.
- `karan.ksw2_gpu` for pipelines: the caller's threads pack pairs into `GpuSegment`s, `submit` starts them and
  `collect` gives their CIGARs, so the GPU aligns while the caller works; a `LanesGpu` runs its pairs in rounds within
  its `code_budget`, so two (each its own stream) can share a GPU; bands up to 384 diagonals. An fp16 kernel (two cells
  an instruction, `LanesGpu.half`) gives the same CIGARs but is slower on Turing and Apple GPUs, so it is off by
  default.

- `LongAligner`: a long query, a contig or a long read, aligned to a reference from the caller's seeds as minimap2
  2.28 aligns it (`karan.chaining`, `karan.long_align`): `mg_lchain_dp` and `mg_lchain_rmq` chaining and the long join
  across `bw_long`, chains ranked with minimap2's hash for ties, primaries and secondaries chosen (`mm_set_parent`,
  `mm_select_sub`, `mm_est_err`), each chain aligned as `mm_align1` aligns it with `karan.ksw2` (bad ends and seeds
  left out, approximate then exact Z-drop, a Z-drop splitting the chain, an inversion between the pieces), CIGARs
  fixed (`mm_fix_cigar`), alignments re-ranked and given mapping qualities. Presets `asm5`, `asm10`, `asm20`,
  `map_hifi`, `map_ont` and `dipcall`. From minimap2's own seeds it gives minimap2's lines byte for byte: on HG002
  contigs of chr19 tandem arrays, kb-scale copy-number gaps included, the same CIGARs and all 3,591 differences
  paftools calls; on 2,657 HiFi reads all 4,812 records the same, mapping qualities too (`pixi run test-long`).
  `mg_lchain_rmq`'s AVL tree is a segment tree and a 64-ary bit tree here, which take the leftmost of two anchors of
  equal priority; minimap2's `ksw_extz2_sse` (equal gap pieces) is not ported, so such costs run `ksw_extd2`.
  Laid out as minimap2's files are (`long_types`, `chaining`, `long_regions` for `hit.c` and `esterr.c`,
  `long_fill` for `align.c`, `long_align` for `map.c`), each function named after the one it ports. `align` and
  `chains` raise an `AlignmentError` on options minimap2's `mm_check_opt` refuses (`LongPreset.check`), on seeds
  outside either sequence, and on bytes other than `encode_nt4` codes in the query or in the reference an alignment
  reads. Seeds of unequal spans are safe: an anchor whose middle does not advance is stepped over, and an inversion
  whose local end falls in `ksw_ll_i16`'s padding starts in the gap's buffer as the C's does; `pixi run fuzz-long`
  aligns random seed sets with every read bounds-checked. A build with `-D KARAN_LONG_TRACE` (`pixi run
  build-long-trace`) traces each stage to standard error. `CIGAR_MATCH`,
  `CIGAR_INSERTION` and `CIGAR_DELETION`, which read `LongAlignment.cigar`, are exported from `karan`.
- One API for every cost model and mode: `distance`, `align` and `score` take `Costs` (unit, linear,
  gap-affine, two-piece gap-affine, deletions priced apart from insertions) and a `Mode` of three
  kinds, as WFA2-lib's ends-free and extension and abPOA's local: any free ends, with the presets
  global, infix, prefix, suffix and overlap, and a reward for every match when asked; an extension
  from either end with an optional Z-drop and end bonus; and local. The Z-drop weighs every alignment
  still growing, those inside a gap too, over the last move's worth of costs, as KSW2 does, rather than one
  cost's aligned front as WFA2-lib does, which gave up far earlier than minimap2 on noisy reads (a HiFi tail
  matching but for one deleted letter: 1,473 of 10,310 letters at Z-drop 400). An end bonus takes a band: the best
  stop and the best alignment through the query are both weighed inside it, as KSW2 weighs them in its band.
- Unit costs by A\*PA2's bit-parallel band doubling with its seed heuristic, near-identical pairs by
  diagonal transition first; every other cost model by a gap-affine wavefront, one search alone while it
  steps fewer diagonals than two would, as it measures them, then from both ends after BiWFA, the
  alignment the same either way; local alignment, overlaps and rewarded free
  ends by an anti-diagonal sweep in 16-bit lanes while the scores fit, one sweep for every score, a
  local alignment's start and a linear-space traceback's halves; all exact, every alignment's memory
  bounded (`max_memory`): costs so dear that a search's fronts could pass it are refused, and under a
  `Scoring` swept instead.
- A `Scoring`, any alphabet's substitution table with affine gap scores, in every mode on the CPU,
  and globally or locally on the GPU, scores and alignments: a batch's global scores there first over
  a band of sixteen diagonals, a thread a pair, each kept where the pair's own cost proves no path off
  the band could score as well, the rest over whole matrices, several pairs a warp; a pair too tall
  for one block's carry tiled over global memory, its alignment traced in linear space.
- Unit-cost distances on the GPU, globally, a thread a pair by Myers' bit-vectors.
- One rule for ties (`Ties`): of equally good alignments, KSW2's by default (`Ties.KSW2`, minimap2's and
  plegma's: the walk back from the end takes the diagonal at every tie, then a deletion, an insertion, the
  second gap piece's, so gaps come as early and substitutions as late as the cost allows), every edit left
  (`Ties.LEFT`), or every edit right, WFA2-lib's CIGAR byte for byte (`Ties.RIGHT`); with free ends the span
  first (`LEFT`'s for `KSW2`), whichever search found the cost, under any band or cap. At unit costs the edit
  engine walks `KSW2` itself through the fronts it searched (`ksw2_diagonal_into`), at no cost over `LEFT`; at
  gap-affine costs so does a global wavefront, its forward search keeping its gap layers and every front an
  optimal path passes (`ksw2_trace`), about a quarter over `RIGHT` on 1 kbp two-piece pieces; any other
  search's CIGAR (a full sweep, a pair split for memory, the lanes, free ends, extensions, scored modes) is
  written again by Gotoh's recurrence (`ksw_ties`), within `max_memory`, swept by anti-diagonal in sixteen
  lanes over only the cells an alignment no costlier than the search's can pass (its cost so far and the letters
  left at the cheaper extension), so the whole matrix's CIGAR for any pair; over minimap2's scores as costs it
  gives `ksw_extd2`'s CIGAR exactly. The C options' `ties` (formerly `right_ties`), Python's and the
  command line's `ties` take it too.
- A reused search keeps its rings as wide as the last pair grew them, clearing only what that pair wrote:
  each pair had grown them from narrow again, copying them at every doubling, an eighth of a 1 kbp pair's
  time at two-piece costs (20,000 pieces: 3.85 s to 3.26 s, any rule for ties).
- Bands of diagonals, cost caps (`max_cost`), and batches (`distances`, `alignments`, `scores`),
  capped too, many pairs at once in the lanes of a SIMD register: costs and alignments, globally and
  with free ends, an alignment's span found first, its end then its start, as the rule for ties picks
  it; local scores; and tables of up to sixteen entries.
- Every call runs on its caller's own thread and starts none unless asked (`threads`), and keeps no
  state between calls, so an application calls it from as many threads as it likes and spreads its
  work itself. An `Aligner`, one a thread, keeps its searches' memory from call to call; in C,
  `karan_aligner_new`, and in C++ and Python, `Aligner`. The command line spreads its pairs over
  every thread itself.
- The single-pair calls under `Costs`, `distance`, `align`, `score`, `local_scores` and `Aligner`'s, take
  the two sequences as byte spans (`Span[UInt8]`, of a `List[UInt8]` or any buffer) as well as `String`s,
  read where they lie down to the searches, the same costs and CIGARs: a caller holding bytes, as a POA
  graph does, makes no `String` a call.
- What a SAM record holds: soft- or hard-clipped CIGARs, `NM`, `MD`, identity
  (`Alignment.clipped_cigar`, `edit_distance`, `mismatch_string`, `identity`), and SSW's second-best
  local score for a mapping quality (`local_scores`).

### Interfaces

- `spread`, every threaded call's, runs on threads it starts itself (`common.start_threads`, the C API's), not the
  runtime's `parallelize`: two threads of an application each spreading at once had left one waiting for good, and
  plegma's library called from two threads at two threads each hung or crashed (2 x 2 to 8 x 2 callers by threads,
  200 calls each, now all finish). `pthread_create` and `pthread_join` are declared as sporos, dromos and the rest
  declare them, a program holding one signature a C function. A batch of 4,000 short reads over 8 threads took
  4.6 ms where it took 5.7, one of 64 over 2 takes 60 µs more.
- A C API with a C++ wrapper (`c/karan.h`, `pixi run build-c`), batches included: a batch or a
  search asked for threads starts its own, so the caller's threads may each ask at once; a length
  below zero is `KARAN_INVALID_LENGTH`.
- A Python package (`pixi run build-python`, `pixi run build-wheel`), any CPython 3: sequences
  ASCII `str` or `bytes`, anything else refused.
- A command-line aligner, `karan` (`pixi run build-cli`): FASTA, FASTQ or pairs in, a table,
  SAM or PAF out.

### Quality

- Builds with Mojo 1.3.0.dev2026112705 (`max` 26.8.0.dev2026112705); every answer, the long aligner's PAF and the
  command line's output byte for byte as on 1.2.0.dev2026102005.
- Every answer held to a full-matrix oracle by a differential fuzzer (`pixi run fuzz`), over pairs,
  costs, tables, modes, bands, caps, tie rules and memory budgets.
- WFA2-lib's regression set (`pixi run test-wfa`), byte for byte under `Ties.RIGHT`.
- Continuous integration on x86-64 and AArch64 Linux and Apple silicon.
- Benchmarks build every tool for the same CPU, named in each table, and run each through one aligner
  a file, as each tool's own runner keeps one: A\*PA2's and QuickEd's datasets, and real Illumina and
  PacBio HiFi reads of HG002 from Genome in a Bottle, each against the stretch of HG002's own assembly
  it maps to (`benchmarks/giab.py`).
