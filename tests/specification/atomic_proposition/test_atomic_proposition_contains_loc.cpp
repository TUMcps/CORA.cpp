// test_atomic_proposition_contains_loc - whether an atomic proposition can hold in a location

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/atomicProposition.m:containsLoc

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/atomic_proposition.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using sets::Ellipsoid;

/// A matrix (r, c) of the rows.
Tensor mat(const std::vector<double> &d, int64_t r, int64_t c) {
    return Tensor::from_data(d, {r, c});
}

/// A vector of the entries.
Tensor vec(const std::vector<double> &d) {
    return Tensor::from_data(d, {static_cast<int64_t>(d.size())});
}

/// No locations means all; otherwise the listed ones.
void run(const std::string &b) {
    const AtomicProposition all(Ellipsoid(mat({1}, 1, 1))),
        some(Ellipsoid(mat({1}, 1, 1)), std::nullopt, {1, 4});
    check(all.contains_loc(0) && all.contains_loc(7), b + ": all");
    check(some.evaluate_point(vec({0.5}), 4) && !some.evaluate_point(vec({0.5}), 3),
          b + ": decides evaluate_point");
    check(some.contains_loc(1) && some.contains_loc(4) && !some.contains_loc(0), b + ": some");
    // an invalid input is refused (the proposition)
    check(test::raises(
              [] {
                  AtomicProposition(Ellipsoid(mat({1}, 1, 1)), std::nullopt, {-2}).contains_loc(0);
              },
              Error::wrong_input_in_constructor),
          b + ": an invalid proposition");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(some.contains_loc(4), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_atomic_proposition_contains_loc");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
