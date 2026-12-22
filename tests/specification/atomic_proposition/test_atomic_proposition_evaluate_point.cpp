// test_atomic_proposition_evaluate_point - whether an atomic proposition holds at a state

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/atomicProposition.m:evaluatePoint

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/atomic_proposition.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using sets::Ellipsoid;
using sets::Polytope;

/// A matrix (r, c) of the rows.
Tensor mat(const std::vector<double> &d, int64_t r, int64_t c) {
    return Tensor::from_data(d, {r, c});
}

/// A vector of the entries.
Tensor vec(const std::vector<double> &d) {
    return Tensor::from_data(d, {static_cast<int64_t>(d.size())});
}

/// The dimensions of the state in the set, in a location of the proposition.
void run(const std::string &b) {
    const AtomicProposition ap(Polytope(mat({0, 1, 0}, 1, 3), vec({3})));
    check(ap.evaluate_point(vec({9, 2, 9})) && !ap.evaluate_point(vec({0, 4, 0})),
          b + ": the polytope");
    const AtomicProposition aq(Ellipsoid(vec({1, 2}), mat({13, 7, 7, 5}, 2, 2)),
                               std::vector<int64_t>{0, 2}, {2});
    check(aq.evaluate_point(vec({1, 100, 2}), 2) && !aq.evaluate_point(vec({1, 100, 2}), 1),
          b + ": the location");
    // a NaN in a dimension of the proposition has no answer
    const double nan = std::nan("");
    check(test::raises([&] { (void)aq.evaluate_point(vec({nan, 100, 2}), 2); },
                       Error::reach_set_explosion) &&
              aq.evaluate_point(vec({1, nan, 2}), 2),
          b + ": a state with NaN");
    // an invalid input is refused
    check(test::raises([&aq] { aq.evaluate_point(vec({1, 2})); }, Error::dimension_mismatch),
          b + ": too short a state");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(ap.evaluate_point(vec({9, 2, 9})), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_atomic_proposition_evaluate_point");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
