// test_polytope_is_full_dim_subspace - Polytope::is_full_dim_subspace: the span of a polytope

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/polytope/full_dim_tolerance

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Stated property: a segment spans one direction and a triangle the plane, at every scale; a
/// halfspace segment has the same span.
void spans_at_every_scale(const std::string &b) {
    for (const int k : {-10, 0, 10}) {
        const double s = std::ldexp(1.0, k);
        const Polytope segment(Tensor({{0.0, 0.0}, {1.0, 2.0}, {2.0, 4.0}}) * s);
        const auto [flat, X] = segment.is_full_dim_subspace();
        check(!flat && X.shape() == Shape{2, 1}, b + ": a segment spans a line");
        const Polytope triangle(Tensor({{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}}) * s);
        check(triangle.is_full_dim_subspace().first, b + ": a triangle spans the plane");
    }
    const Tensor A({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}});
    const Polytope flat(A, Tensor({1.0, 1.0, 0.0, 0.0}));
    const auto [full, X] = flat.is_full_dim_subspace();
    check(!full && X.shape() == Shape{2, 1}, b + ": a flat box spans a line");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(spans_at_every_scale);
    const Polytope S = Polytope(Tensor({{0.0, 0.0}, {1.0, 1.0}}));
    check(test::raises([&] { S.is_full_dim_subspace(-1.0); }, Error::wrong_value),
          "is_full_dim_subspace: a negative tolerance");
    ChecksScope off(false);
    check(S.is_full_dim_subspace().second.shape()[0] == 2,
          "is_full_dim_subspace: the same with the checks off");
    return test::finish("polytope is_full_dim_subspace");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
