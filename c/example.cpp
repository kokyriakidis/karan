// karan from C++: edit distance, gap-affine infix placement, SAM tags, and custom substitution
// scoring.
//
//     pixi run build-c
//     c++ -std=c++17 -O2 -I build/c c/example.cpp -L build/c -lkaran -Wl,-rpath,"$PWD/build/c" -o example
//     ./example ACGTACGTTTGCA ACGTCGTTTTGCA
#include <iostream>

#include "karan.h"

int main(int argc, char **argv) {
    std::string_view reference = argc > 2 ? argv[1] : "ACGTACGTTTGCA";
    std::string_view query = argc > 2 ? argv[2] : "ACGTCGTTTTGCA";
    try {
        karan::Alignment aligned = karan::align(reference, query);
        std::cout << "distance " << aligned.cost << "\ncigar    " << aligned.cigar << "\n"
                  << "NM       " << aligned.edit_distance(reference, query) << "\n"
                  << "MD       " << aligned.mismatch_string(reference, query) << "\n";

        karan::Alignment placed = karan::align(reference, query, karan::Costs::affine(4, 6, 2), karan::Mode::infix());
        std::cout << "placed   " << placed.cigar << " at " << placed.reference_start << ".." << placed.reference_end
                  << ", cost " << placed.cost << "\n";

        karan::Alignment local = karan::align(reference, query, karan::Scoring::dna(), karan::Mode::local());
        std::cout << "local    " << local.clipped_cigar(static_cast<int64_t>(query.size()))
                  << ", score " << local.score << "\n";
    } catch (const std::invalid_argument &error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
