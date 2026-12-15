// test_atomic_proposition_atomic_proposition - the construction of an atomic proposition

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/atomicProposition.m:atomicProposition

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
using sets::Polytope;

/// A matrix (r, c) of the rows.
Tensor mat(const std::vector<double> &d, int64_t r, int64_t c) {
    return Tensor::from_data(d, {r, c});
}

/// A vector of the entries.
Tensor vec(const std::vector<double> &d) {
    return Tensor::from_data(d, {static_cast<int64_t>(d.size())});
}

/// The dimensions default to all of the set; dimensions of the wrong number are refused.
void run(const std::string &b) {
    const AtomicProposition ap(Polytope(mat({0, 1, 0}, 1, 3), vec({3})));
    check(ap.dims() == std::vector<int64_t>{0, 1, 2} && ap.locs().empty() && ap.set()->dim() == 3,
          b + ": defaults");
    const AtomicProposition aq(Ellipsoid(mat({1, 0, 0, 1}, 2, 2)), std::vector<int64_t>{0, 2},
                               {1, 3});
    check(aq.dims() == std::vector<int64_t>{0, 2} && aq.locs() == std::vector<int64_t>{1, 3},
          b + ": given");
    // an invalid input is refused
    check(
        test::raises(
            [] { AtomicProposition(Ellipsoid(mat({1, 0, 0, 1}, 2, 2)), std::vector<int64_t>{0}); },
            Error::wrong_input_in_constructor),
        b + ": too few dimensions");
    check(test::raises(
              [] { AtomicProposition(Ellipsoid(mat({1, 0, 0, 1}, 2, 2)), std::nullopt, {-1}); },
              Error::wrong_input_in_constructor),
          b + ": a negative location");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(AtomicProposition(Ellipsoid(mat({1, 0, 0, 1}, 2, 2)), std::vector<int64_t>{0})
                      .dims()
                      .size() == 1,
              b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_atomic_proposition_atomic_proposition");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
