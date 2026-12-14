// test_polytope_reduce - Polytope::reduce: an enclosure by random halfspaces
//
// Property: the result contains the set and has at most 2 order n rows

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polytope/reduce.m
// PROPERTY: contSet/@polytope/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/polytope/polytope.h"
#include "polytope_testing.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of rows and the enclosure of a polytope.
void reductions(const std::string &b) {
    Rng rng(4);
    const Polytope P = test::random_polytope(rng, 3, 8);
    for (int order = 1; order <= 2; ++order) {
        const Polytope R = P.reduce(order, "rand", &rng);
        check(R.A().shape()[0] <= 6 * order && R.dim() == 3, b + ": at most 2 order n rows");
        check(R.contains(test::sample_points(P, rng, 20), "exact", 1e-8).all(),
              b + ": it contains the set");
    }
    // the empty set stays empty
    check(Polytope::empty(2).reduce(1, "rand", &rng).representsa("emptySet"),
          b + ": the empty set");
    // through the generic entry, without a generator
    const ContSet &S = P;
    check(S.reduce(1).is<Polytope>(), b + ": the generic entry reduces a polytope");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(reductions);
    Rng rng(4);
    check(test::raises([&] { test::square_h().reduce(0, "rand", &rng); }, Error::wrong_value),
          "reduce: order >= 1");
    check(test::raises([&] { test::square_h().reduce(1, "girard", &rng); }, Error::wrong_value),
          "reduce: the method");
    ChecksScope off(false);
    check(test::square_h().reduce(1, "rand", &rng).dim() == 2,
          "reduce: the same with the checks off");
    return test::finish("polytope reduce");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
