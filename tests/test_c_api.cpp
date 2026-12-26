// The C API through its C++ wrapper (see c/karan.h), and once through C's own structs: known distances
// and CIGARs, empty sequences, symbols past ACGT, every mode, long pairs whose CIGAR spells the distance,
// four threads at once, and batches.
//
//     pixi run test-c
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "karan.h"

// The checks failed so far; any one fails the run, after every check has been reported.
static int failures = 0;

// Reports `condition` with its place when it fails, and counts it, without stopping the run.
#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #condition); \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

// The substitutions and gaps a CIGAR counts, after checking it consumes both sequences exactly.
static int64_t edits(const std::string &cigar, size_t first_length, size_t second_length) {
    int64_t total = 0, length = 0;
    size_t columns = 0, rows = 0;
    for (char symbol : cigar) {
        if (symbol >= '0' && symbol <= '9') {
            length = length * 10 + (symbol - '0');
            continue;
        }
        if (symbol == 'D') columns += length, total += length;
        else if (symbol == 'I') rows += length, total += length;
        else columns += length, rows += length, total += symbol == 'X' ? length : 0;
        length = 0;
    }
    CHECK(columns == first_length && rows == second_length);
    return total;
}

// `text` with about a `rate` of its letters substituted, deleted or followed by an inserted letter, a
// third each.
static std::string mutated(const std::string &text, double rate, std::mt19937 &random) {
    static const char bases[] = "ACGT";
    std::uniform_real_distribution<double> roll(0.0, 1.0);
    std::uniform_int_distribution<int> base(0, 3);
    std::string out;
    for (char symbol : text) {
        double draw = roll(random);
        if (draw < rate / 3) out += bases[base(random)];
        else if (draw < 2 * rate / 3) continue;
        else if (draw < rate) out += symbol, out += bases[base(random)];
        else out += symbol;
    }
    return out;
}


// Verifies `karan_alignments` matches single-pair `karan_align` identically (status, cost, score, coords, CIGAR).
static void check_ksw2_batch_parity(
    const std::vector<std::string> &refs,
    const std::vector<std::string> &queries,
    const karan_costs *costs,
    const karan_mode *mode,
    const karan_options *options,
    int64_t threads
) {
    const int64_t pairs = static_cast<int64_t>(refs.size());
    std::vector<const char *> ref_ptrs(pairs), query_ptrs(pairs);
    std::vector<int64_t> ref_lens(pairs), query_lens(pairs);
    for (int64_t i = 0; i < pairs; ++i) {
        ref_ptrs[i] = refs[i].data();
        ref_lens[i] = static_cast<int64_t>(refs[i].size());
        query_ptrs[i] = queries[i].data();
        query_lens[i] = static_cast<int64_t>(queries[i].size());
    }
    std::vector<karan_alignment> batch_alns(pairs);
    std::vector<int64_t> batch_statuses(pairs, -999);
    int64_t rc = karan_alignments(
        pairs,
        ref_ptrs.data(),
        ref_lens.data(),
        query_ptrs.data(),
        query_lens.data(),
        costs,
        mode,
        options,
        threads,
        batch_alns.data(),
        batch_statuses.data()
    );
    CHECK(rc == 0);
    for (int64_t i = 0; i < pairs; ++i) {
        karan_alignment single{};
        int64_t single_status = karan_align(
            ref_ptrs[i], ref_lens[i], query_ptrs[i], query_lens[i], costs, mode, options, &single
        );
        CHECK(batch_statuses[i] == single_status);
        if (single_status == 0) {
            CHECK(batch_alns[i].cost == single.cost);
            CHECK(batch_alns[i].score == single.score);
            CHECK(batch_alns[i].reference_start == single.reference_start);
            CHECK(batch_alns[i].reference_end == single.reference_end);
            CHECK(batch_alns[i].query_start == single.query_start);
            CHECK(batch_alns[i].query_end == single.query_end);
            CHECK(batch_alns[i].cigar_length == single.cigar_length);
            std::string got(batch_alns[i].cigar ? batch_alns[i].cigar : "", batch_alns[i].cigar_length);
            std::string exp(single.cigar ? single.cigar : "", single.cigar_length);
            CHECK(got == exp);
            karan_free(single.cigar);
            karan_free(batch_alns[i].cigar);
        } else {
            CHECK(batch_alns[i].cigar == nullptr);
        }
    }
}

// Runs every check, and fails when any did.
int main() {
    using karan::Costs;
    using karan::Mode;
    CHECK(karan::distance("ACGTACGTTTGCA", "ACGTCGTTTTGCA") == 2);
    karan::Alignment aligned = karan::align("ACGTACGTTTGCA", "ACGTCGTTTTGCA");
    CHECK(aligned.cost == 2 && aligned.score == -2 && aligned.cigar == "4=1D2=1I6=");
    CHECK(aligned.reference_start == 0 && aligned.reference_end == 13 && aligned.query_end == 13);
    CHECK(karan::align("ACGTACGTTTGCA", "ACGTCGTTTTGCA", Costs::edit(), Mode::global(), {}, karan::Ties::left, false)
              .cigar == "4M1D2M1I6M");

    // The three rules for equal alignments: KSW2's by default, the gap before the substitution.
    CHECK(karan::align("GCTACAGTG", "GCTGAGTG").cigar == "3=1D1X4=");
    CHECK(karan::align("GCTACAGTG", "GCTGAGTG", Costs::edit(), Mode::global(), {}, karan::Ties::ksw2).cigar == "3=1D1X4=");
    CHECK(karan::align("GCTACAGTG", "GCTGAGTG", Costs::edit(), Mode::global(), {}, karan::Ties::left).cigar == "3=1X1D4=");
    CHECK(karan::align("ACGTTTTACG", "ACGTTTACG", Costs::edit(), Mode::global(), {}, karan::Ties::right).cigar == "6=1D3=");
    CHECK(karan::align("", "ACG").cigar == "3I");
    CHECK(karan::align("ACG", "").cigar == "3D");
    karan::Alignment empty = karan::align("", "");
    CHECK(empty.cost == 0 && empty.cigar.empty());

    CHECK(karan::align("ACGTNNAC", "ACGTNNAC").cigar == "8=");
    CHECK(karan::distance("ACGTN", "ACGTA") == 1);
    // More symbols than the bit-parallel sweep takes: the wavefront takes any byte.
    CHECK(karan::distance("NRYKMSW", "NRYKMSA") == 1);
    bool refused = false;
    try {
        karan::distance("\xfe", "A");
    } catch (const karan::UnsupportedSymbols &) {
        refused = true;
    }
    CHECK(refused);

    Costs affine = Costs::affine(4, 6, 2);
    karan::Alignment cost12 = karan::align("ACGTACGTTTGCA", "ACGTCGTTTTGCA", affine);
    CHECK(cost12.cost == 12 && cost12.cigar == "4=3X6=");
    CHECK(karan::align("ACGT", "", affine).cigar == "4D");
    CHECK(karan::align("ACGT", "", affine).cost == 14);
    bool invalid = false;
    try {
        karan::align("A", "C", Costs::affine(0, 6, 2));
    } catch (const std::invalid_argument &) {
        invalid = true;
    }
    CHECK(invalid);
    CHECK(karan::distance("ACGTACGTTTGCA", "ACGTCGTTTTGCA", affine) == 12);
    CHECK(karan::distance_within("ACGTACGTTTGCA", "ACGTCGTTTTGCA", 12, affine) == 12);
    CHECK(!karan::distance_within("ACGTACGTTTGCA", "ACGTCGTTTTGCA", 11, affine));
    CHECK(!karan::align_within("ACGTACGTTTGCA", "ACGTCGTTTTGCA", 11, affine));
    CHECK(karan::align_within("ACGTACGTTTGCA", "ACGTCGTTTTGCA", 12, affine)->cigar == "4=3X6=");
    // A read placed inside a reference: its span, and the CIGAR over it alone.
    karan::Alignment placed = karan::align("TTTTACGTACGTTTTT", "ACGTACGT", affine, Mode::infix());
    CHECK(placed.cost == 0 && placed.cigar == "8=" && placed.reference_start == 4 && placed.reference_end == 12);
    karan::Alignment found = karan::align("TTTTACGTACGTTTTT", "ACGTCGT", Costs::edit(), Mode::infix());
    CHECK(found.cost == 1 && found.reference_start == 4);
    CHECK(karan::distance("TTTTACGTACGTTTTT", "ACGTACGT", affine) > 0);
    CHECK(karan::distance("TTTTACGTACGTTTTT", "ACGTACGT", affine, Mode::infix()) == 0);
    CHECK(karan::distance("ACGTACGTTTTT", "ACGTACGT", affine, Mode::prefix()) == 0);
    CHECK(karan::distance("TTTTACGTACGT", "ACGTACGT", affine, Mode::suffix()) == 0);
    CHECK(karan::distance("TTTTACGTACGT", "ACGTACGT", Costs::edit(), Mode::suffix()) == 0);
    karan::Alignment overlap = karan::align("TTTTTACGTACGT", "ACGTACGTGGGGG", affine, Mode::ends_free(5, 0, 0, 5));
    CHECK(overlap.cost == 0 && overlap.cigar == "8=" && overlap.reference_start == 5 && overlap.query_end == 8);
    // Two-piece gap costs: a long gap at the second piece, 24 + 30, and a short one at the first, 6 + 2.
    std::string gapped = "GATTACAGCTTGCA" + std::string(30, 'C') + "TGGACCATGAGTCATTGACCAGTCGATC";
    std::string plain = "GATTACAGCTTGCATGGACCATGAGTCAGTTGACCAGTCGATC";
    Costs two_piece = Costs::two_piece(4, 6, 2, 24, 1);
    karan::Alignment two = karan::align(gapped, plain, two_piece);
    CHECK(two.cost == 62 && two.cigar == "14=30D14=1I14=");
    CHECK(karan::distance(gapped, plain, affine) == 74);
    CHECK(karan::distance(gapped, plain, two_piece) == 62);
    CHECK(karan::distance_within(gapped, plain, 62, two_piece) == 62);
    CHECK(!karan::distance_within(gapped, plain, 61, two_piece));
    CHECK(!karan::align_within(gapped, plain, 61, two_piece));
    CHECK(karan::align("TTTTACGTACGTTTTT", "ACGTACGT", two_piece, Mode::infix()).cost == 0);
    // Deletions dearer than insertions: a letter missing from the query costs a deletion's 20 + 5, one
    // extra in it an insertion's 2 + 1.
    Costs dear_deletions = Costs::affine(4, 2, 1).with_deletions(20, 5);
    CHECK(karan::align("ACGTACGT", "ACGACGT", dear_deletions).cost == 25);
    CHECK(karan::align("ACGACGT", "ACGTACGT", dear_deletions).cost == 3);
    CHECK(karan::align("ACGACGT", "ACGTACGT", dear_deletions).cigar == "3=1I4=");
    // A band of the one diagonal: substitutions only, where a gap either way would be cheaper.
    CHECK(karan::align("ACGTACGT", "ACGAACGT", affine, Mode::global(), karan::Band{0, 0}).cigar == "3=1X4=");
    CHECK(karan::distance("AAAACCCC", "CCCCAAAA", affine, Mode::global(), karan::Band::around(0)) == 32);
    CHECK(karan::distance("AAAACCCC", "CCCCAAAA", affine) < 32);
    CHECK(karan::distance("AAAACCCC", "CCCCAAAA", Costs::edit(), Mode::global(), karan::Band::around(0)) == 8);
    CHECK(!karan::distance_within("ACGT", "AC", 100, affine, Mode::global(), karan::Band::around(1)));
    bool outside = false;
    try {
        karan::distance("ACGT", "AC", affine, Mode::global(), karan::Band::around(1));
    } catch (const karan::OutsideBand &) {
        outside = true;
    }
    CHECK(outside);
    // A gap in a run of repeats: at its left end by default, as minimap2 places it, at its right end
    // under WFA2-lib's rule.
    CHECK(karan::align("ACGTTTTACG", "ACGTTTACG", affine).cigar == "3=1D6=");
    CHECK(karan::align("ACGTACGTTTGCA", "ACGTCGTTTTGCA", Costs::edit(), Mode::global(), {}, karan::Ties::right)
              .cigar == "4=1D5=1I3=");
    CHECK(karan::align("ACGTTTTACG", "ACGTTTACG", affine, Mode::global(), {}, karan::Ties::right).cigar ==
          "6=1D3=");
    // An extension stops where the read stops matching, from either end.
    karan::Alignment right = karan::align("ACGTTGCAAGGCTTTTTTTTTT", "ACGTTGCAAGGCGAGAGAGAGA", affine, Mode::extension(1));
    CHECK(right.score == 12 && right.cost == 0 && right.cigar == "12=" && right.reference_end == 12 &&
          right.query_end == 12);
    karan::Alignment left = karan::align("TTTTTTTTTTACGTTGCAAGGC", "GAGAGAGAGAACGTTGCAAGGC", affine,
                                           Mode::extension(1, karan::Anchor::end));
    CHECK(left.score == 12 && left.cigar == "12=" && left.reference_start == 10 && left.query_start == 10);
    CHECK(karan::align("ACGTTGCAAGGCTTTT", "ACGTTGCAAGGCGAGA", two_piece, Mode::extension(1)).score == 12);
    // With an end bonus past what stopping short gains, the read is aligned to its end, at its own score.
    karan::Alignment whole =
        karan::align("ACGTTGCAAGGCTTTT", "ACGTTGCAAGGCGAGA", affine, Mode::extension(1, karan::Anchor::start, 0, 1000));
    CHECK(whole.query_end == 16 && whole.score < 12);
    // A Z-drop gives up at the noise: the matching stretch past it is never reached.
    std::string seed_core(40, 'A'), noise_a = "CGTCGTCGTGCTGCTGACGT", noise_b = "TGCATGCATTGACGTACGTG",
                                    rest = std::string(30, 'C') + std::string(30, 'G') + std::string(30, 'T');
    CHECK(karan::align(seed_core + noise_a + rest, seed_core + noise_b + rest, affine, Mode::extension(1, karan::Anchor::start, 10))
              .reference_end == 40);
    CHECK(karan::align(seed_core + noise_a + rest, seed_core + noise_b + rest, affine, Mode::extension(1)).reference_end >
          40);
    // A local alignment: the shared core, whichever ends surround it.
    karan::Alignment local = karan::align("GGGGACGTACGTGGGG", "CCCCACGTACGTCCCC", affine, Mode::local(2));
    CHECK(local.score == 16 && local.cigar == "8=" && local.reference_start == 4 && local.query_start == 4);
    CHECK(karan::align("ACGT", "ACGT", Costs::edit(), Mode::local(1)).score == 4);
    // A score alone, with no alignment, and SSW's second best: the later copy of the core is the best end.
    CHECK(karan::score("GGGGACGTACGTGGGG", "CCCCACGTACGTCCCC", affine, Mode::local(2)) == 16);
    CHECK(karan::score("ACGTACGTTTGCA", "ACGTCGTTTTGCA", affine) == -12);
    karan_local_scores_result twice = karan::local_scores("ACGTACGTAC" + std::string(20, 'T') + "ACGTACGTAC", "ACGTACGTAC",
                                                     affine, Mode::local(2), 5);
    CHECK(twice.score == 20 && twice.reference_end == 40 && twice.second_score == 20 && twice.second_reference_end == 10);
    // A search: the planted copy first, then the one with a substitution.
    std::vector<karan::Hit> hits =
        karan::search({"TTTT", "ACGTACGTACGT", "ACGTTCGTACGT"}, "ACGTACGTACGT", affine, Mode::local(2), 2);
    CHECK(hits.size() == 2 && hits[0].index == 1 && hits[0].score == 24 && hits[1].index == 2);
    // An overlap of two reads, the first's suffix on the second's prefix.
    karan::Alignment over = karan::align("TTTTTACGTACGT", "ACGTACGTGGGGG", affine, Mode::overlap(2));
    CHECK(over.score == 16 && over.cigar == "8=" && over.reference_start == 5 && over.query_end == 8);
    // A read placed in a window as a mapper scores it, a match earning 2: 7 matches, one gap of 8.
    karan::Alignment placed_scored =
        karan::align("TTTTACGTACGTTTTT", "ACGTCGT", affine, Mode::infix().with_match_score(2));
    CHECK(placed_scored.score == 6 && placed_scored.cigar == "4=1D3=" && placed_scored.reference_start == 4);
    // The whole reference inside the query: one gap where it lies at 4, or two mismatches at 8, both 8.
    karan::Alignment inside = karan::align("ACGTCGT", "TTTTACGTACGTTTTT", affine, Mode::ends_free(0, 0, KARAN_ALL, KARAN_ALL));
    CHECK(inside.cost == 8 && inside.reference_start == 0 && inside.reference_end == 7);
    bool no_cost = false;
    try {
        karan::distance("ACGT", "ACGT", affine, Mode::extension(1));
    } catch (const std::invalid_argument &) {
        no_cost = true;
    }
    CHECK(no_cost);

    // The C structs themselves, null for every default.
    karan_alignment raw{};
    CHECK(karan_align("ACGTACGTTTGCA", 13, "ACGTCGTTTTGCA", 13, nullptr, nullptr, nullptr, &raw) == 0);
    CHECK(raw.cost == 2 && std::string(raw.cigar) == "4=1D2=1I6=" && raw.cigar_length == 10);
    karan_free(raw.cigar);
    karan_costs c_affine{4, 6, 2, -1, 0, 0, 0, -1, 0};
    karan_mode c_infix{KARAN_ENDS_FREE, KARAN_ALL, KARAN_ALL, 0, 0, 0, 0, 0};
    CHECK(karan_distance("TTTTACGTACGTTTTT", 16, "ACGTACGT", 8, &c_affine, &c_infix, nullptr) == 0);
    karan_options capped{INT64_MIN, INT64_MAX, 11, 1, 0, 0};
    CHECK(karan_distance("ACGTACGTTTGCA", 13, "ACGTCGTTTTGCA", 13, &c_affine, nullptr, &capped) == KARAN_ABOVE_MAX);
    CHECK(karan_align("ACGTACGTTTGCA", 13, "ACGTCGTTTTGCA", 13, &c_affine, nullptr, &capped, &raw) == KARAN_ABOVE_MAX);
    karan_costs c_free{0, 6, 2, -1, 0, 0, 0, -1, 0};
    CHECK(karan_distance("A", 1, "C", 1, &c_free, nullptr, nullptr) == KARAN_INVALID_COSTS);

    std::mt19937 random(7);
    std::uniform_int_distribution<int> base(0, 3);
    std::vector<std::pair<std::string, std::string>> pairs;
    for (double rate : {0.01, 0.05, 0.15, 0.3}) {
        std::string first;
        for (int index = 0; index < 20000; ++index) first += "ACGT"[base(random)];
        pairs.emplace_back(first, mutated(first, rate, random));
    }
    std::vector<int64_t> distances;
    for (auto &pair : pairs) {
        karan::Alignment long_aligned = karan::align(pair.first, pair.second);
        CHECK(long_aligned.cost == karan::distance(pair.first, pair.second));
        CHECK(edits(long_aligned.cigar, pair.first.size(), pair.second.size()) == long_aligned.cost);
        distances.push_back(long_aligned.cost);
        // Unit costs under a cap or a band take the wavefront, and the same CIGAR.
        CHECK(karan::align_within(pair.first, pair.second, long_aligned.cost, Costs::edit())->cigar ==
              long_aligned.cigar);
        CHECK(karan::distance(pair.first, pair.second, Costs::linear(2, 2)) == 2 * long_aligned.cost);
        // A memory budget of a few kilobytes splits the pair again and again, at the same cost.
        karan::Alignment small = karan::align(pair.first, pair.second, Costs::affine(4, 6, 2), Mode::global(), {},
                                                karan::Ties::left, true, 4096);
        CHECK(small.cost == karan::distance(pair.first, pair.second, Costs::affine(4, 6, 2)));
        CHECK(!karan::distance_within(pair.first, pair.second, long_aligned.cost - 1));
    }

    // No state between calls: four threads aligning the same pairs agree with the single thread.
    std::vector<std::vector<int64_t>> seen(4);
    std::vector<std::thread> threads;
    for (int worker = 0; worker < 4; ++worker)
        threads.emplace_back([&, worker] {
            for (auto &pair : pairs) seen[worker].push_back(karan::align(pair.first, pair.second).cost);
        });
    for (auto &thread : threads) thread.join();
    for (auto &worker : seen) CHECK(worker == distances);

    // A batch over every thread, and over two, agrees with the pairs one at a time.
    std::vector<std::string_view> firsts, seconds;
    for (auto &pair : pairs) firsts.push_back(pair.first), seconds.push_back(pair.second);
    CHECK(karan::distances(firsts, seconds) == distances);
    CHECK(karan::distances(firsts, seconds, Costs::edit(), Mode::global(), {}, 2) == distances);
    std::vector<int64_t> affine_costs;
    for (auto &pair : pairs) affine_costs.push_back(karan::distance(pair.first, pair.second, Costs::affine(4, 6, 2)));
    CHECK(karan::distances(firsts, seconds, Costs::affine(4, 6, 2)) == affine_costs);
    std::vector<karan::Alignment> batch = karan::alignments(firsts, seconds);
    for (size_t index = 0; index < batch.size(); ++index) {
        CHECK(batch[index].cost == distances[index]);
        CHECK(batch[index].cigar == karan::align(pairs[index].first, pairs[index].second).cigar);
    }
    // Affine batches too, which go many pairs at once into the lanes, each CIGAR the one either rule picks.
    for (karan::Ties ties : {karan::Ties::left, karan::Ties::right, karan::Ties::ksw2}) {
        std::vector<karan::Alignment> affine_batch =
            karan::alignments(firsts, seconds, Costs::affine(4, 6, 2), Mode::global(), {}, ties);
        for (size_t index = 0; index < affine_batch.size(); ++index) {
            karan::Alignment single =
                karan::align(pairs[index].first, pairs[index].second, Costs::affine(4, 6, 2), Mode::global(), {}, ties);
            CHECK(affine_batch[index].cost == affine_costs[index]);
            CHECK(affine_batch[index].cigar == single.cigar);
        }
    }
    // Free ends too: reads placed in windows and overlapping them, many pairs at once in the lanes, each
    // span and CIGAR the one a single call gives under either rule.
    std::vector<std::string> windows, reads;
    for (int index = 0; index < 80; ++index) {
        std::string window;
        for (int letter = 0; letter < 200; ++letter) window += "ACGT"[base(random)];
        size_t start = static_cast<size_t>(base(random)) * 12;
        reads.push_back(mutated(window.substr(start, 150), 0.03, random));
        windows.push_back(window);
    }
    std::vector<std::string_view> window_views(windows.begin(), windows.end()), read_views(reads.begin(), reads.end());
    for (Mode mode : {Mode::infix(), Mode::ends_free(0, 60, 60, 0)})
        for (Costs costs : {Costs::affine(4, 6, 2), Costs::edit()})
            for (karan::Ties ties : {karan::Ties::left, karan::Ties::right, karan::Ties::ksw2}) {
                std::vector<karan::Alignment> placed_batch = karan::alignments(window_views, read_views, costs, mode, {}, ties);
                for (size_t index = 0; index < windows.size(); ++index) {
                    karan::Alignment single = karan::align(windows[index], reads[index], costs, mode, {}, ties);
                    CHECK(placed_batch[index].cost == single.cost);
                    CHECK(placed_batch[index].cigar == single.cigar);
                    CHECK(placed_batch[index].reference_start == single.reference_start);
                    CHECK(placed_batch[index].query_start == single.query_start);
                }
            }
    // One thread's aligner, reused pair after pair, gives what the functions give; moved, it goes on.
    karan::Aligner aligner;
    for (karan::Ties ties : {karan::Ties::left, karan::Ties::right})
        for (size_t index = 0; index < pairs.size(); ++index) {
            auto &pair = pairs[index];
            CHECK(aligner.distance(pair.first, pair.second, Costs::affine(4, 6, 2)) == affine_costs[index]);
            CHECK(aligner.align(pair.first, pair.second, Costs::affine(4, 6, 2), Mode::global(), {}, ties).cigar ==
                  karan::align(pair.first, pair.second, Costs::affine(4, 6, 2), Mode::global(), {}, ties).cigar);
            CHECK(aligner.distance_within(pair.first, pair.second, distances[index]) == distances[index]);
        }
    karan::Aligner moved = std::move(aligner);
    CHECK(moved.distance(pairs[0].first, pairs[0].second) == distances[0]);
    karan_aligner_free(nullptr);
    // Under a cap, the pairs past it come back empty, the rest as they were.
    int64_t cap = distances[1];
    std::vector<std::optional<int64_t>> within = karan::distances_within(firsts, seconds, cap);
    std::vector<std::optional<karan::Alignment>> capped_aligned = karan::alignments_within(firsts, seconds, cap);
    for (size_t index = 0; index < pairs.size(); ++index) {
        CHECK(within[index].has_value() == (distances[index] <= cap));
        CHECK(capped_aligned[index].has_value() == (distances[index] <= cap));
        if (within[index]) CHECK(*within[index] == distances[index]);
        if (capped_aligned[index]) CHECK(capped_aligned[index]->cigar == batch[index].cigar);
    }
    // A negative cap still checks that the two sides pair up, as any other cap does.
    {
        std::vector<std::string_view> two = {"ACGT", "A"};
        std::vector<std::string_view> one = {"ACGT"};
        bool raised = false;
        try {
            karan::distances_within(two, one, -1);
        } catch (const std::invalid_argument &) {
            raised = true;
        }
        CHECK(raised);
        raised = false;
        try {
            karan::alignments_within(two, one, -1);
        } catch (const std::invalid_argument &) {
            raised = true;
        }
        CHECK(raised);
    }
    // A pair's own failure stays its own: a sentinel byte fails that pair alone.
    std::vector<std::string_view> odd_firsts{"ACGT", "\xfe", "ACGA"}, odd_seconds{"ACGT", "A", "ACGT"};
    std::vector<int64_t> codes(3);
    karan::detail::Batch odd(odd_firsts, odd_seconds);
    CHECK(karan_distances(3, odd.references.data(), odd.reference_lengths.data(), odd.queries.data(),
                           odd.query_lengths.data(), nullptr, nullptr, nullptr, 0, codes.data()) == 0);
    CHECK(codes[0] == 0 && codes[1] == KARAN_UNSUPPORTED_SYMBOLS && codes[2] == 1);
    bool batch_refused = false;
    try {
        karan::distances(odd_firsts, odd_seconds);
    } catch (const karan::UnsupportedSymbols &) {
        batch_refused = true;
    }
    CHECK(batch_refused);
    CHECK(karan_distances(3, odd.references.data(), odd.reference_lengths.data(), odd.queries.data(),
                           odd.query_lengths.data(), &c_free, nullptr, nullptr, 0, codes.data()) ==
          KARAN_INVALID_COSTS);

    // A negative length is that pair's own failure, never another's.
    std::vector<int64_t> negative_lengths{4, -4, 4};
    CHECK(karan_distances(3, odd.references.data(), odd.reference_lengths.data(), odd.queries.data(),
                           negative_lengths.data(), nullptr, nullptr, nullptr, 3, codes.data()) == 0);
    CHECK(codes[0] == 0 && codes[2] == 1);
    CHECK(karan_distance("ACGT", -1, "ACG", 3, nullptr, nullptr, nullptr) == KARAN_INVALID_LENGTH);
    int64_t no_index = 0, no_score = 0;
    CHECK(karan_search(-1, nullptr, nullptr, "ACGT", 4, nullptr, nullptr, nullptr, 0, 0, &no_index, &no_score) == 0);

    // Several of the caller's threads, each asking a batch for threads of its own, all at once: each batch
    // returns, as it would alone.
    std::vector<int64_t> alone(firsts.size());
    karan::detail::Batch shared(firsts, seconds);
    CHECK(karan_distances(firsts.size(), shared.references.data(), shared.reference_lengths.data(),
                           shared.queries.data(), shared.query_lengths.data(), nullptr, nullptr, nullptr, 0,
                           alone.data()) == 0);
    std::vector<int> agreed(6, 1);
    std::vector<std::thread> callers;
    for (int caller = 0; caller < 6; caller++) {
        callers.emplace_back([&, caller] {
            for (int round = 0; round < 10; round++) {
                std::vector<int64_t> found(firsts.size());
                karan_distances(firsts.size(), shared.references.data(), shared.reference_lengths.data(),
                                 shared.queries.data(), shared.query_lengths.data(), nullptr, nullptr, nullptr,
                                 2 + caller % 3, found.data());
                if (found != alone) agreed[caller] = 0;
            }
        });
    }
    for (auto &caller : callers) caller.join();
    for (int caller = 0; caller < 6; caller++) CHECK(agreed[caller]);

    // What the swarm found: a cap of INT64_MAX is a cap everywhere, a search refuses a band rather than
    // dropping it, a negative deletion extension is refused, and an aligner is built where it is aligned.
    const char *banded_reference = "ACGTACGTACGTACGTTTGACCA", *banded_query = "ACGTACGAACGTACCGTTGACA";
    karan_options top_cap{5, 6, INT64_MAX, 1, 0, 0};
    karan_alignment top_raw{};
    CHECK(karan_distance(banded_reference, 23, banded_query, 22, nullptr, nullptr, &top_cap) == KARAN_ABOVE_MAX);
    CHECK(karan_align(banded_reference, 23, banded_query, 22, nullptr, nullptr, &top_cap, &top_raw) ==
          KARAN_ABOVE_MAX);
    karan_options search_band{5, 6, -1, 1, 0, 0};
    const char *search_references[] = {banded_reference};
    int64_t search_lengths[] = {23};
    int64_t search_index = 0, search_score = 0;
    CHECK(karan_search(1, search_references, search_lengths, banded_query, 22, nullptr, nullptr, &search_band, 0, 0,
                        &search_index, &search_score) == KARAN_INVALID_MODE);
    karan_costs negative_deletions{4, 6, 2, -1, 0, 6, -1, -1, 0};
    CHECK(karan_distance("ACGT", 4, "AGT", 3, &negative_deletions, nullptr, nullptr) == KARAN_INVALID_COSTS);
    karan_aligner *aligned_place = karan_aligner_new();
    CHECK(aligned_place != nullptr && reinterpret_cast<uintptr_t>(aligned_place) % 32 == 0);
    karan_aligner_free(aligned_place);

    // C++ Scoring (custom substitution matrix, single pair + multi-threaded batches + error handling).
    {
        karan::Scoring dna = karan::Scoring::dna();
        CHECK(karan::score("ACGTACGT", "ACGTACGT", dna) == 16);
        karan::Alignment ga = karan::align("ACGTACGTTTGCA", "ACGTCGTTTTGCA", dna);
        CHECK(ga.score == karan::score("ACGTACGTTTGCA", "ACGTCGTTTTGCA", dna));
        karan::Alignment la = karan::align("GGGGACGTACGTGGGG", "CCCCACGTACGTCCCC", dna, karan::Mode::local());
        CHECK(la.score == 16 && la.cigar == "8=");
        // Non-uniform substitution table (transitions penalized less than transversions).
        std::vector<int8_t> ts_tv = {
            4, -3, -1, -3,
            -3, 4, -3, -1,
            -1, -3, 4, -3,
            -3, -1, -3, 4,
        };
        karan::Scoring custom = karan::Scoring::tabulated("ACGT", ts_tv, -4, -2);
        CHECK(karan::score("AAAA", "AAGA", custom) == 11);  // 3*4 + (-1)
        CHECK(karan::score("AAAA", "AACA", custom) == 9);   // 3*4 + (-3)
        std::vector<std::string> srefs = {"ACGTACGT", "GGGGACGTACGTGGGG", "AAAA"};
        std::vector<std::string> sqs = {"ACGTACGT", "CCCCACGTACGTCCCC", "AAGA"};
        auto bscores = karan::scores(srefs, sqs, custom, karan::Mode::local(), 2);
        auto balns = karan::alignments(srefs, sqs, custom, karan::Mode::local(), true, 2);
        CHECK(bscores.size() == 3 && balns.size() == 3);
        for (size_t i = 0; i < 3; ++i) {
            CHECK(bscores[i] == karan::score(srefs[i], sqs[i], custom, karan::Mode::local()));
            CHECK(balns[i].score == bscores[i]);
        }
        // Unknown letter raises UnsupportedSymbols.
        bool bad_sym = false;
        try {
            karan::score("ACGTZ", "ACGT", dna);
        } catch (const karan::UnsupportedSymbols &) {
            bad_sym = true;
        }
        CHECK(bad_sym);
    }

    // C++ Alignment SAM/PAF helpers (`runs`, `counts`, `gapped`, `clipped_cigar`, `edit_distance`, `identity`, `mismatch_string`).
    {
        std::string ref = "GGGGACGTACGTTGGGG";
        std::string qry = "CCCCACGTCGTCCCC";
        karan::Alignment hit = karan::align(ref, qry, karan::Costs::affine(4, 6, 2), karan::Mode::local(2));
        auto c = hit.counts(ref, qry);
        CHECK(c.matches > 0);
        CHECK(hit.edit_distance(ref, qry) == c.mismatches + c.deleted + c.inserted);
        CHECK(hit.identity(ref, qry) > 0.0 && hit.identity(ref, qry) <= 1.0);
        auto [top, bot] = hit.gapped(ref, qry);
        CHECK(top.size() == bot.size() && top.size() == static_cast<size_t>(c.matches + c.mismatches + c.deleted + c.inserted));
        karan::Alignment exact = karan::align("GGGGACGTACGTGGGG", "CCCCACGTACGTCCCC", karan::Costs::affine(4, 6, 2), karan::Mode::local(2));
        CHECK(exact.clipped_cigar(16) == "4S8=4S");
        CHECK(exact.clipped_cigar(16, true) == "4H8=4H");
        CHECK(exact.edit_distance("GGGGACGTACGTGGGG", "CCCCACGTACGTCCCC") == 0);
        CHECK(exact.mismatch_string("GGGGACGTACGTGGGG", "CCCCACGTACGTCCCC") == "8");
        karan::Alignment with_del = karan::align("ACGTACGTTTGCA", "ACGTCGTTTTGCA");
        CHECK(with_del.edit_distance("ACGTACGTTTGCA", "ACGTCGTTTTGCA") == 2);
        CHECK(with_del.mismatch_string("ACGTACGTTTGCA", "ACGTCGTTTTGCA") == "4^A8");
    }

    // `std::vector<std::string>` batch overloads and `search_aligned`.
    {
        std::vector<std::string> str_refs = {"TTTTACGTACGTTTTT", "ACGTACGTTTGCA", "GGGGCCCC"};
        std::vector<std::string> str_qs = {"ACGTACGT", "ACGTCGTTTTGCA", "GGGGCCCC"};
        auto d = karan::distances(str_refs, str_qs, karan::Costs::edit(), karan::Mode::global(), {}, 2);
        CHECK(d.size() == 3 && d[1] == 2 && d[2] == 0);
        auto a = karan::alignments(str_refs, str_qs, karan::Costs::edit(), karan::Mode::global(), {}, karan::Ties::ksw2, true, 2);
        CHECK(a.size() == 3 && a[1].cigar == "4=1D2=1I6=");
        auto ahits = karan::search_aligned(str_refs, "ACGTACGT", karan::Costs::affine(4, 6, 2), karan::Mode::local(2), 2, karan::Ties::ksw2, true, 2);
        CHECK(ahits.size() == 2 && ahits[0].index == 0 && ahits[0].score == 16 && ahits[0].alignment.cigar == "8=");
    }

    // Edge cases for the zero-copy C API: null pointers with length 0, non-UTF-8 bytes, invalid scoring matrices.
    {
        CHECK(karan_distance(nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr) == 0);
        CHECK(karan_distance(nullptr, 0, "ACG", 3, nullptr, nullptr, nullptr) == 3);
        CHECK(karan_distance("ACG", 3, nullptr, 0, nullptr, nullptr, nullptr) == 3);

        karan_alignment aln{};
        CHECK(karan_align(nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr, &aln) == 0);
        CHECK(aln.cost == 0 && aln.cigar_length == 0);
        karan_free(aln.cigar);
        karan_free(nullptr);
        karan_aligner_free(nullptr);

        int64_t sc = -99;
        CHECK(karan_score(nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr, &sc) == 0 && sc == 0);
        karan_mode local_mode{KARAN_LOCAL, 0, 0, 0, 0, 2, 0, 0, 0};
        karan_local_scores_result lres{};
        CHECK(karan_local_scores(nullptr, 0, nullptr, 0, nullptr, &local_mode, -1, &lres) == 0 && lres.score == 0);

        const char *null_refs[1] = {nullptr};
        int64_t null_lens[1] = {0};
        int64_t hit_idx[1] = {-1};
        int64_t hit_sc[1] = {-1};
        CHECK(karan_search(1, null_refs, null_lens, nullptr, 0, nullptr, nullptr, nullptr, 1, 1, hit_idx, hit_sc) == 1);
        CHECK(hit_idx[0] == 0 && hit_sc[0] == 0);
        int64_t dist_res[1] = {-99};
        CHECK(karan_distances(1, null_refs, null_lens, null_refs, null_lens, nullptr, nullptr, nullptr, 1, dist_res) == 0);
        CHECK(dist_res[0] == 0);
        karan_alignment batch_aln[1]{};
        int64_t batch_st[1] = {-99};
        CHECK(karan_alignments(1, null_refs, null_lens, null_refs, null_lens, nullptr, nullptr, nullptr, 1, batch_aln, batch_st) == 0);
        CHECK(batch_st[0] == 0 && batch_aln[0].cost == 0 && batch_aln[0].cigar_length == 0);
        karan_free(batch_aln[0].cigar);

        CHECK(karan_scoring_score(nullptr, 0, nullptr, 0, nullptr, nullptr, &sc) == 0 && sc == 0);
        CHECK(karan_scoring_align(nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr, &aln) == 0);
        CHECK(aln.score == 0 && aln.cigar_length == 0);
        karan_free(aln.cigar);

        // Non-UTF-8 bytes (0x80..0xFD, excluding sentinels 0xFE/0xFF) flow zero-copy without UTF-8 replacement.
        const char bin_a[] = {static_cast<char>(0x80), static_cast<char>(0x90), static_cast<char>(0xa0), static_cast<char>(0xfd)};
        const char bin_b[] = {static_cast<char>(0x80), static_cast<char>(0x91), static_cast<char>(0xa0), static_cast<char>(0xfd)};
        CHECK(karan_distance(bin_a, 4, bin_a, 4, nullptr, nullptr, nullptr) == 0);
        CHECK(karan_distance(bin_a, 4, bin_b, 4, nullptr, nullptr, nullptr) == 1);
        CHECK(karan_align(bin_a, 4, bin_b, 4, nullptr, nullptr, nullptr, &aln) == 0);
        CHECK(aln.cost == 1 && std::string(aln.cigar, aln.cigar_length) == "1=1X2=");
        karan_free(aln.cigar);
        CHECK(karan_score(bin_a, 4, bin_b, 4, nullptr, nullptr, nullptr, &sc) == 0 && sc == -1);
        CHECK(karan_local_scores(bin_a, 4, bin_a, 4, nullptr, &local_mode, -1, &lres) == 0 && lres.score == 8);

        // Invalid scoring matrix: empty alphabet must fail cleanly with KARAN_INVALID_COSTS.
        karan_scoring bad_scoring{nullptr, 0, nullptr, -4, -2};
        CHECK(karan_scoring_score("ACGT", 4, "ACGT", 4, &bad_scoring, nullptr, &sc) == KARAN_INVALID_COSTS);
        CHECK(karan_scoring_align("ACGT", 4, "ACGT", 4, &bad_scoring, nullptr, nullptr, &aln) == KARAN_INVALID_COSTS);
        // Invalid scoring batch fallback: one negative length alongside a valid pair.
        const char *b_refs[2] = {"ACGT", "ACGT"};
        int64_t b_rlens[2] = {4, -1};
        const char *b_qs[2] = {"ACGT", "ACGT"};
        int64_t b_qlens[2] = {4, 4};
        int64_t b_scores[2] = {0, 0};
        int64_t b_statuses[2] = {0, 0};
        CHECK(karan_scoring_scores(2, b_refs, b_rlens, b_qs, b_qlens, nullptr, nullptr, 1, b_scores, b_statuses) == 0);
        CHECK(b_statuses[0] == 0 && b_scores[0] == 8 && b_statuses[1] == KARAN_INVALID_LENGTH);
        karan_alignment b_alns[2]{};
        CHECK(karan_scoring_alignments(2, b_refs, b_rlens, b_qs, b_qlens, nullptr, nullptr, nullptr, 1, b_alns, b_statuses) == 0);
        CHECK(b_statuses[0] == 0 && b_alns[0].score == 8 && b_statuses[1] == KARAN_INVALID_LENGTH);
        karan_free(b_alns[0].cigar);
    }


    // Native Ties.KSW2 SIMD lanes parity in karan_alignments vs single-pair karan_align.
    {
        std::mt19937 rng(20261226u);
        static const char bases[] = "ACGT";
        auto random_dna = [&](size_t len) {
            std::string s;
            s.reserve(len);
            std::uniform_int_distribution<int> pick(0, 3);
            for (size_t i = 0; i < len; ++i) s += bases[pick(rng)];
            return s;
        };

        std::vector<std::string> refs, queries;
        auto add_pair = [&](std::string r, std::string q) {
            refs.push_back(std::move(r));
            queries.push_back(std::move(q));
        };
        // Classic tie cases, empties, identical pairs, binary non-UTF-8 bytes, and long-gap pairs.
        add_pair("", "");
        add_pair("", "ACG");
        add_pair("ACG", "");
        add_pair("GCTACAGTG", "GCTGAGTG");
        add_pair("ACGTTTTACG", "ACGTTTACG");
        add_pair("AAAACCCC", "AAAACCC");
        add_pair("ACGTACGTACGT", "ACGTACGTACGT");
        add_pair("AAAAAAAAAAAAAAAAAAAA", "AAAAATTTTAAAA");
        add_pair("ACGTACGTACGTACGTACGTACGTACGT", "ACGTACGTACGT");
        add_pair("ACGTACGTACGT", "ACGTACGTACGTACGTACGTACGTACGT");
        add_pair(
            std::string({static_cast<char>(0x80), static_cast<char>(0x90), static_cast<char>(0xa0), static_cast<char>(0xfd)}),
            std::string({static_cast<char>(0x80), static_cast<char>(0x91), static_cast<char>(0xa0), static_cast<char>(0xfd)})
        );
        // Fill past one full 64-lane SIMD wave (76 total pairs) including substring pairs for infix.
        for (int i = 0; i < 65; ++i) {
            size_t rlen = static_cast<size_t>(12 + (i * 7) % 85);
            std::string r = random_dna(rlen);
            std::string q;
            if (i % 3 == 0 && rlen >= 12) {
                size_t start = static_cast<size_t>(i % 5);
                size_t sublen = rlen - start - static_cast<size_t>((i / 2) % 6);
                q = mutated(r.substr(start, sublen), 0.12, rng);
            } else if (i % 5 == 0) {
                q = r;
            } else {
                q = mutated(r, 0.08 + 0.02 * (i % 5), rng);
            }
            add_pair(std::move(r), std::move(q));
        }

        const karan_costs affine{4, 6, 2, -1, 0, 0, 0, 0, 0};
        const karan_costs two_piece{4, 4, 2, 12, 1, 0, 0, 0, 0};
        const karan_mode global_mode{KARAN_ENDS_FREE, 0, 0, 0, 0, 0, 0, 0, 0};
        const karan_mode infix_mode{KARAN_ENDS_FREE, KARAN_ALL, KARAN_ALL, 0, 0, 0, 0, 0, 0};

        // 1 & 2. Global and infix affine, eqx={0,1}, threads={1,4}, default memory (all_laned=true).
        for (const karan_mode *m : {&global_mode, &infix_mode}) {
            for (int64_t eqx : {int64_t{0}, int64_t{1}}) {
                for (int64_t threads : {int64_t{1}, int64_t{4}}) {
                    karan_options opts{INT64_MIN, INT64_MAX, -1, eqx, 0, 0};
                    check_ksw2_batch_parity(refs, queries, &affine, m, &opts, threads);
                }
            }
        }

        // 3. Capped max_cost: zero (only identical pass), tight (some ABOVE_MAX), and generous.
        for (const karan_mode *m : {&global_mode, &infix_mode}) {
            for (int64_t cap : {int64_t{0}, int64_t{8}, int64_t{40}}) {
                for (int64_t threads : {int64_t{1}, int64_t{4}}) {
                    karan_options opts{INT64_MIN, INT64_MAX, cap, 1, 0, 0};
                    check_ksw2_batch_parity(refs, queries, &affine, m, &opts, threads);
                }
            }
        }

        // 4. Sentinel bytes 0xFE / 0xFF mixed in (forces all_laned=false mixed lane + scalar path).
        std::vector<std::string> mixed_refs = refs;
        std::vector<std::string> mixed_queries = queries;
        mixed_refs.push_back(std::string("ACG") + static_cast<char>(0xfe) + "T");
        mixed_queries.push_back("ACGTT");
        mixed_refs.push_back("ACGTT");
        mixed_queries.push_back(std::string("AC") + static_cast<char>(0xff) + "TT");
        for (const karan_mode *m : {&global_mode, &infix_mode}) {
            for (int64_t threads : {int64_t{1}, int64_t{4}}) {
                karan_options opts{INT64_MIN, INT64_MAX, -1, 1, 0, 0};
                check_ksw2_batch_parity(mixed_refs, mixed_queries, &affine, m, &opts, threads);
            }
        }

        // 5. Empty sequences standalone batch.
        std::vector<std::string> empty_refs = {"", "", "ACGT", ""};
        std::vector<std::string> empty_queries = {"", "ACGT", "", ""};
        for (const karan_mode *m : {&global_mode, &infix_mode}) {
            karan_options opts{INT64_MIN, INT64_MAX, -1, 1, 0, 0};
            check_ksw2_batch_parity(empty_refs, empty_queries, &affine, m, &opts, 1);
        }

        // 6. Tight max_memory fallback (forces split/scalar path for pairs exceeding the front budget).
        for (const karan_mode *m : {&global_mode, &infix_mode}) {
            for (int64_t mem : {int64_t{64}, int64_t{4096}}) {
                for (int64_t eqx : {int64_t{0}, int64_t{1}}) {
                    for (int64_t threads : {int64_t{1}, int64_t{4}}) {
                        karan_options opts{INT64_MIN, INT64_MAX, -1, eqx, 0, mem};
                        check_ksw2_batch_parity(refs, queries, &affine, m, &opts, threads);
                    }
                }
            }
        }

        // 7. Two-piece affine cost model (global and infix, eqx={0,1}, threads={1,4}).
        for (const karan_mode *m : {&global_mode, &infix_mode}) {
            for (int64_t eqx : {int64_t{0}, int64_t{1}}) {
                for (int64_t threads : {int64_t{1}, int64_t{4}}) {
                    karan_options opts{INT64_MIN, INT64_MAX, -1, eqx, 0, 0};
                    check_ksw2_batch_parity(refs, queries, &two_piece, m, &opts, threads);
                }
            }
        }
    }

    // Fused lane spelling parity across all tie rules, narrow band refusals, and Mojo 23-byte SSO boundaries.
    {
        std::mt19937 rng(70707u);
        static const char bases[] = "ACGT";
        auto random_dna = [&](size_t len) {
            std::string s;
            s.reserve(len);
            std::uniform_int_distribution<int> pick(0, 3);
            for (size_t i = 0; i < len; ++i) s += bases[pick(rng)];
            return s;
        };

        std::vector<std::string> refs, queries;
        auto add_pair = [&](std::string r, std::string q) {
            refs.push_back(std::move(r));
            queries.push_back(std::move(q));
        };
        add_pair("", "");
        add_pair("", "ACG");
        add_pair("ACG", "");
        add_pair("GCTACAGTG", "GCTGAGTG");
        add_pair("ACGTTTTACG", "ACGTTTACG");
        add_pair("AAAACCCC", "AAAACCC");
        add_pair("ACGTACGTTTGCA", "ACGTCGTTTTGCA");
        for (int i = 0; i < 64; ++i) {
            size_t rlen = static_cast<size_t>(10 + (i * 5) % 60);
            std::string r = random_dna(rlen);
            std::string q = (i % 4 == 0) ? r : mutated(r, 0.1 + 0.03 * (i % 4), rng);
            add_pair(std::move(r), std::move(q));
        }

        const karan_costs affine{4, 6, 2, -1, 0, 0, 0, 0, 0};
        const karan_mode global_mode{KARAN_ENDS_FREE, 0, 0, 0, 0, 0, 0, 0, 0};
        const karan_mode infix_mode{KARAN_ENDS_FREE, KARAN_ALL, KARAN_ALL, 0, 0, 0, 0, 0, 0};

        // 1. All tie rules: 0=KSW2, 1=RIGHT, 2=LEFT x eqx={0,1} x threads={1,4} (global and infix).
        for (int64_t ties : {int64_t{0}, int64_t{1}, int64_t{2}}) {
            for (const karan_mode *m : {&global_mode, &infix_mode}) {
                for (int64_t eqx : {int64_t{0}, int64_t{1}}) {
                    for (int64_t threads : {int64_t{1}, int64_t{4}}) {
                        karan_options opts{INT64_MIN, INT64_MAX, -1, eqx, ties, 0};
                        check_ksw2_batch_parity(refs, queries, &affine, m, &opts, threads);
                    }
                }
            }
        }

        // 2. Narrow band refusals: KARAN_OUTSIDE_BAND when uncapped, KARAN_ABOVE_MAX when capped.
        std::vector<std::string> band_refs = {
            "ACGT",           // len diff 2 -> outside [-1, 1]
            "ACGTACGT",       // len diff 0 -> inside [-1, 1]
            "ACGTACGTACGT",   // len diff 8 -> outside [-1, 1]
            "ACGTACGT",       // len diff 1 -> inside [-1, 1]
            "AAAAACCCCC",     // len diff 0 -> inside [-1, 1]
            "AC",             // len diff -4 -> outside [-1, 1]
        };
        std::vector<std::string> band_queries = {
            "AC",
            "ACGAACGT",
            "ACGT",
            "ACGTACG",
            "AAAACCCCCC",
            "ACGTAC",
        };
        const int64_t n_band = static_cast<int64_t>(band_refs.size());
        std::vector<const char *> br_ptrs(n_band), bq_ptrs(n_band);
        std::vector<int64_t> br_lens(n_band), bq_lens(n_band);
        for (int64_t i = 0; i < n_band; ++i) {
            br_ptrs[i] = band_refs[i].data();
            br_lens[i] = static_cast<int64_t>(band_refs[i].size());
            bq_ptrs[i] = band_queries[i].data();
            bq_lens[i] = static_cast<int64_t>(band_queries[i].size());
        }
        for (int64_t ties : {int64_t{0}, int64_t{1}, int64_t{2}}) {
            for (int64_t threads : {int64_t{1}, int64_t{4}}) {
                karan_options uncapped_band{-1, 1, -1, 1, ties, 0};
                check_ksw2_batch_parity(band_refs, band_queries, &affine, &global_mode, &uncapped_band, threads);
                std::vector<karan_alignment> alns(n_band);
                std::vector<int64_t> statuses(n_band, -999);
                CHECK(karan_alignments(n_band, br_ptrs.data(), br_lens.data(), bq_ptrs.data(), bq_lens.data(),
                                       &affine, &global_mode, &uncapped_band, threads, alns.data(), statuses.data()) == 0);
                CHECK(statuses[0] == KARAN_OUTSIDE_BAND && alns[0].cigar == nullptr);
                CHECK(statuses[1] == 0 && alns[1].cigar != nullptr);
                CHECK(statuses[2] == KARAN_OUTSIDE_BAND && alns[2].cigar == nullptr);
                CHECK(statuses[3] == 0 && alns[3].cigar != nullptr);
                CHECK(statuses[4] == 0 && alns[4].cigar != nullptr);
                CHECK(statuses[5] == KARAN_OUTSIDE_BAND && alns[5].cigar == nullptr);
                for (int64_t i = 0; i < n_band; ++i) karan_free(alns[i].cigar);

                karan_options capped_band{-1, 1, 1000, 1, ties, 0};
                check_ksw2_batch_parity(band_refs, band_queries, &affine, &global_mode, &capped_band, threads);
                std::fill(statuses.begin(), statuses.end(), -999);
                alns.assign(n_band, karan_alignment{});
                CHECK(karan_alignments(n_band, br_ptrs.data(), br_lens.data(), bq_ptrs.data(), bq_lens.data(),
                                       &affine, &global_mode, &capped_band, threads, alns.data(), statuses.data()) == 0);
                CHECK(statuses[0] == KARAN_ABOVE_MAX && alns[0].cigar == nullptr);
                CHECK(statuses[1] == 0 && alns[1].cigar != nullptr);
                CHECK(statuses[2] == KARAN_ABOVE_MAX && alns[2].cigar == nullptr);
                CHECK(statuses[3] == 0 && alns[3].cigar != nullptr);
                CHECK(statuses[4] == 0 && alns[4].cigar != nullptr);
                CHECK(statuses[5] == KARAN_ABOVE_MAX && alns[5].cigar == nullptr);
                for (int64_t i = 0; i < n_band; ++i) karan_free(alns[i].cigar);
            }
        }

        // 3. Mojo 23-byte SSO boundary CIGAR lengths: exact lengths 21, 22, 23, 24, 25, 26, 27, 28, 29, 32.
        std::vector<std::string> sso_refs, sso_queries;
        std::vector<int64_t> expected_lens = {21, 22, 23, 24, 25, 26, 27, 28, 29, 32};
        for (int64_t target : expected_lens) {
            int blocks = (target <= 25) ? 5 : ((target <= 29) ? 6 : 7);
            int tens = static_cast<int>(target) - blocks * 4;
            std::string r, q;
            for (int b = 0; b < blocks; ++b) {
                r += "A";
                q += "G";
                size_t run = (b < tens) ? 10 : 1;
                r.append(run, 'C');
                q.append(run, 'C');
            }
            sso_refs.push_back(std::move(r));
            sso_queries.push_back(std::move(q));
        }
        // Verify the fixtures actually span exact CIGAR lengths 21..29 and 32 under eqx=1.
        for (size_t i = 0; i < expected_lens.size(); ++i) {
            karan_options eqx_opts{INT64_MIN, INT64_MAX, -1, 1, 0, 0};
            karan_alignment single{};
            int64_t st = karan_align(sso_refs[i].data(), static_cast<int64_t>(sso_refs[i].size()),
                                     sso_queries[i].data(), static_cast<int64_t>(sso_queries[i].size()),
                                     &affine, &global_mode, &eqx_opts, &single);
            CHECK(st == 0 && single.cigar_length == expected_lens[i]);
            karan_free(single.cigar);
        }
        for (int64_t ties : {int64_t{0}, int64_t{1}, int64_t{2}}) {
            for (int64_t eqx : {int64_t{0}, int64_t{1}}) {
                for (int64_t threads : {int64_t{1}, int64_t{4}}) {
                    karan_options opts{INT64_MIN, INT64_MAX, -1, eqx, ties, 0};
                    check_ksw2_batch_parity(sso_refs, sso_queries, &affine, &global_mode, &opts, threads);
                }
            }
        }
    }

    if (failures) {
        std::fprintf(stderr, "%d checks failed\n", failures);
        return 1;
    }
    std::printf("C API: every check passed\n");
    return 0;
}
