// test_polytope_compact_special - Polytope::compact: parallel rows, contradictions, degenerate sets
//
// Property: a compacted polytope holds the same probes; contradicting rows give the empty set

// Authors:       Claude Sonnet 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/compact_.m
// PROPERTY: contSet/@polytope/compact_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of rows of A and Ae.
int64_t aux_rows(const Polytope &P) { return P.A().shape()[0] + P.Ae().shape()[0]; }

/// Whether a compacted polytope is the empty set (an empty vertex form).
bool aux_empty(const Polytope &C) { return C.is_v_rep() && C.V().size(-2) == 0; }

/// Whether the polytopes hold the same of 400 probes in the box [-3, 3]^n.
bool aux_same_probes(const Polytope &P, const Polytope &C, int n) {
    Rng rng(4);
    std::vector<double> probes(static_cast<std::size_t>(400 * n));
    rng.uniform(probes.data(), probes.size(), -3.0, 3.0);
    for (int k = 0; k < 400; ++k) {
        const Tensor p = Tensor::from_data(
            std::vector<double>(probes.begin() + k * n, probes.begin() + (k + 1) * n), {n});
        if (P.contains(p) != C.contains(p)) {
            return false;
        }
    }
    return true;
}

/// Two rows with the same direction keep the smaller offset; opposite rows that miss each other
/// are the empty set, those that touch pin the coordinate.
void two_rows_in_the_plane() {
    const Polytope parallel(Tensor({{1.0, 0.0}, {2.0, 0.0}}), vec({1.0, 6.0}));
    for (const char *method : {"all", "A"}) {
        const Polytope C = parallel.compact(method);
        check(aux_rows(C) == 1 && aux_same_probes(parallel, C, 2),
              std::string("two parallel rows: one row, the same set, ") + method);
    }
    const Polytope apart(Tensor({{1.0, 0.0}, {-1.0, 0.0}}), vec({0.0, -1.0}));
    check(aux_empty(apart.compact("all")), "opposite rows that miss each other: empty");
    const Polytope touch(Tensor({{1.0, 0.0}, {-1.0, 0.0}}), vec({1.0, -1.0}));
    check(!aux_empty(touch.compact("all")) && touch.compact("all").contains(vec({1.0, 0.5})),
          "opposite rows that touch: the line x = 1");
}

/// Several rows with the same direction in a polygon: the group keeps its smallest offset.
void parallel_groups() {
    const Polytope square(Tensor({{1.0, 0.0},
                                  {2.0, 0.0},
                                  {0.0, 1.0},
                                  {0.0, 3.0},
                                  {-1.0, 0.0},
                                  {0.0, -1.0},
                                  {0.0, -2.0}}),
                          vec({1.0, 8.0, 1.0, 6.0, 0.0, 0.0, 5.0}));
    for (const char *method : {"all", "A", "aligned"}) {
        const Polytope C = square.compact(method);
        check(aux_rows(C) < 7 && aux_same_probes(square, C, 2),
              std::string("parallel groups: fewer rows, the same set, ") + method);
    }
    check(aux_rows(square.compact("all")) == 4,
          "parallel groups: the four facets of the unit square");
}

/// Equalities of the same row agree or the set is empty, also next to inequalities.
void equalities_in_one_and_two_dimensions() {
    // x = 1 and 2 x = 2: the same equality
    const Polytope agree(Tensor({{1.0}, {-1.0}}), vec({3.0, 3.0}), Tensor({{1.0}, {2.0}}),
                         vec({1.0, 2.0}));
    check(!aux_empty(agree.compact("all")) && agree.compact("all").contains(vec({1.0})) &&
              !agree.compact("all").contains(vec({2.0})),
          "1D: equal equalities: the point 1");
    // x = 1 and x = 2: empty
    const Polytope clash(Tensor({{1.0}, {-1.0}}), vec({3.0, 3.0}), Tensor({{1.0}, {1.0}}),
                         vec({1.0, 2.0}));
    check(aux_empty(clash.compact("all")), "1D: x = 1 and x = 2: empty");
    // x = 5 outside of -1 <= x <= 3: empty; x = 0 inside: a point
    const Polytope outside(Tensor({{1.0}, {-1.0}}), vec({3.0, 1.0}), Tensor({{1.0}}), vec({5.0}));
    check(aux_empty(outside.compact("all")), "1D: the equality outside of the bounds: empty");
    const Polytope inside(Tensor({{1.0}, {-1.0}}), vec({3.0, 1.0}), Tensor({{1.0}}), vec({0.0}));
    check(!aux_empty(inside.compact("all")) && inside.compact("all").contains(vec({0.0})),
          "1D: the equality inside of the bounds: a point");
    // 2D: x + y = 1 and x + y = 2
    const Polytope plane_clash(Tensor::zeros({0, 2}), Tensor::zeros({0}),
                               Tensor({{1.0, 1.0}, {1.0, 1.0}}), vec({1.0, 2.0}));
    check(aux_empty(plane_clash.compact("all")), "2D: contradicting equalities: empty");
    // 2D: the line x = y inside of the unit box is a segment
    const Polytope diagonal(Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
                            vec({1.0, 0.0, 1.0, 0.0}), Tensor({{1.0, -1.0}}), vec({0.0}));
    const Polytope C = diagonal.compact("all");
    check(aux_same_probes(diagonal, C, 2) && C.contains(vec({0.5, 0.5})) &&
              !C.contains(vec({0.5, 0.0})),
          "2D: an equality in a box: the diagonal");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    two_rows_in_the_plane();
    parallel_groups();
    equalities_in_one_and_two_dimensions();
    return test::finish("polytope compact special");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
