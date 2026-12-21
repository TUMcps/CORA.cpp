// test_poly_zonotope_split_longest_gen_property - the halves cover the set along the longest factor
//
// On seeded random polynomial zonotopes, the generator of the largest sum of squares is found
// apart from the code, its factor of the largest exponent is the factor f that is halved, and
// the points of the halves are the points of the set: a point of the first half at the factor a
// is the point of the set at (a + 1) / 2 of f, one of the second half at (a - 1) / 2, the other
// factors and the independent ones unchanged. So every sampled point of the set lies in one of
// the halves, at the factor 2 a - 1 or 2 a + 1, and the halves keep the identifiers.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: contSet/@polyZonotope/splitLongestGen.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "poly_zonotope_testing.h" // IWYU pragma: keep
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The identifier that the longest generator names: the sum of squares of each generator, the
/// first of the largest, then the first factor of its largest exponent.
int64_t longest_factor(const PolyZonotope &P) {
    const int64_t n = P.dim();
    const std::vector<double> G = P.generators().data();
    size_t longest = 0;
    double best = -1;
    for (size_t j = 0; j < size_t(P.num_dependent()); ++j) {
        double sq = 0;
        for (size_t i = 0; i < size_t(n); ++i) {
            sq += G[j * size_t(n) + i] * G[j * size_t(n) + i];
        }
        if (sq > best) {
            best = sq;
            longest = j;
        }
    }
    const std::vector<int> &e = P.exponents()[longest];
    return P.ids()[size_t(std::max_element(e.begin(), e.end()) - e.begin())];
}

/// The halves at the points of the set: the two halves, the factor, and the maximal gap.
double gap_to_the_set(const PolyZonotope &P, const PolyZonotope &half, int64_t f, double shift,
                      Rng &rng, int samples) {
    double worst = 0;
    for (int s = 0; s < samples; ++s) {
        std::map<int64_t, double> alpha, own;
        for (const int64_t id : P.ids()) {
            alpha[id] = rng.uniform(-1.0, 1.0);
        }
        own = alpha;
        // the point of the half at a is the point of the set at (a + shift) / 2
        own[f] = (alpha[f] + shift) / 2;
        const std::vector<double> beta =
            rng.uniform(size_t(P.independent_generators().shape()[0]), -1.0, 1.0);
        const std::vector<double> x = test::point(half, alpha, beta), y = test::point(P, own, beta);
        for (size_t i = 0; i < x.size(); ++i) {
            worst = std::max(worst, std::abs(x[i] - y[i]));
        }
    }
    return worst;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    for (int rep = 0; rep < 12; ++rep) {
        // 1. a random set with a generator that is clearly the longest
        const int64_t n = 2 + rep % 3;
        const PolyZonotope P = test::random_poly(rng, n);
        const auto [L1, L2] = P.split_longest_gen();
        const int64_t f = longest_factor(P);
        // 2. the halves have the identifiers of the set
        check(L1.ids() == P.ids() && L2.ids() == P.ids(), "the halves keep the identifiers");
        // 3. the first half is the set where f lies in [0, 1], the second where it lies in [-1, 0]
        check(gap_to_the_set(P, L1, f, 1.0, rng, 40) < 1e-9, "the first half is f in [0, 1]");
        check(gap_to_the_set(P, L2, f, -1.0, rng, 40) < 1e-9, "the second half is f in [-1, 0]");
        // 4. the halves are the same as splitting along the factor found apart from the code
        const auto [E1, E2] = P.split_dep_factor(f);
        check(test::close(L1.generators(), E1.generators(), 0.0) &&
                  test::close(L2.center(), E2.center(), 0.0),
              "the factor of the longest generator is the one that is split");
    }
    return test::finish("poly_zonotope split_longest_gen property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
