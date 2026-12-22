// test_zonotope_is_full_dim_subspace - Zonotope::is_full_dim_subspace: the span of a zonotope

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/zonotope/full_dim_tolerance

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Stated property: a segment spans one direction and a square the plane, at every scale.
void spans_at_every_scale(const std::string &b) {
    for (const int k : {-30, 0, 30}) {
        const double s = std::ldexp(1.0, k);
        const Zonotope segment(Tensor::zeros({2}), Tensor({{1.0, 2.0}, {2.0, 4.0}}) * s);
        const auto [flat, X] = segment.is_full_dim_subspace();
        check(!flat && X.shape() == Shape{2, 1}, b + ": a segment spans a line");
        check(std::abs(X.data()[1] - 2.0 * X.data()[0]) <= 1e-12, b + ": its direction");
        const Zonotope square(Tensor::zeros({2}), Tensor::eye(2) * s);
        const auto [full, I] = square.is_full_dim_subspace();
        check(full && I.shape() == Shape{2, 2}, b + ": a square spans the plane");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(spans_at_every_scale);
    const Zonotope S = Zonotope(Tensor::zeros({2}), Tensor::eye(2));
    check(test::raises([&] { S.is_full_dim_subspace(-1.0); }, Error::wrong_value),
          "is_full_dim_subspace: a negative tolerance");
    ChecksScope off(false);
    check(S.is_full_dim_subspace().second.shape()[0] == 2,
          "is_full_dim_subspace: the same with the checks off");
    return test::finish("zonotope is_full_dim_subspace");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
