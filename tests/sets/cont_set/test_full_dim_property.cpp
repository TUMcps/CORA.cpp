// test_full_dim_property - full dimension and containment of shapes: proofs and tolerances

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/zonotope/full_dim_tolerance
// CORA.cpp: coracpp/polytope/full_dim_tolerance
// CORA.cpp: coracpp/ellipsoid/tolerance_predicates
// PROPERTY: coracpp/zonotope/full_dim_tolerance
// PROPERTY: coracpp/polytope/full_dim_tolerance
// PROPERTY: coracpp/ellipsoid/tolerance_predicates

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Regression: parallel generators, and two opposite points, are flat at every scale.
void flat_sets_stay_flat_at_every_scale(const std::string &b) {
    const Tensor G({{1.0 / 3.0, 2.0 / 3.0}, {2.0 / 3.0, 4.0 / 3.0}, {0.1, 0.2}});
    for (int k = -60; k <= 60; ++k) {
        const double s = std::ldexp(1.0, k);
        const Zonotope Z(Tensor::zeros({2}), G * s);
        check(!Z.is_full_dim(), b + ": parallel generators, scale 2^" + std::to_string(k));
        check(Z.is_full_dim_subspace().second.shape()[1] == 1, b + ": a line");
        const Tensor v = Tensor({{1.0 / 3.0, 2.0 / 3.0}}) * s;
        check(!Polytope(Tensor::concat({v, v.negative()}, 0)).is_full_dim(),
              b + ": a segment, scale 2^" + std::to_string(k));
    }
    const Tensor v = Tensor({{1e6 / 3.0, 2e6 / 3.0}});
    check(!Polytope(Tensor::concat({v, v.negative()}, 0)).is_full_dim(), b + ": a long segment");
}

/// Stated property: boxes and balls are full-dimensional at every scale, a set without one
/// direction is not, and an ellipsoid is bigger than a shrunk copy.
void full_sets_stay_full_at_every_scale(const std::string &b) {
    cora::Rng rng(7);
    for (const int k : {-30, -10, 0, 10, 30}) {
        const double s = std::ldexp(1.0, k);
        const int64_t n = 3;
        const Zonotope Z(Tensor::zeros({n}), Tensor::eye(n) * s);
        check(Z.is_full_dim(), b + ": a cube");
        check(!Zonotope(Tensor::zeros({n}), Tensor::eye(n).slice(0, 0, 2) * s).is_full_dim(),
              b + ": a square in space");
        const Tensor cube = Zonotope(Tensor::zeros({n}), Tensor::eye(n)).vertices();
        check(Polytope(cube * s).is_full_dim(), b + ": the vertices of a cube");
        const Ellipsoid E(Tensor::zeros({n}), Tensor::eye(n) * s * s);
        const Ellipsoid small(Tensor::zeros({n}), Tensor::eye(n) * (0.25 * s * s));
        check(E.is_full_dim(), b + ": a ball");
        check(E.is_bigger(small) && !small.is_bigger(E), b + ": the smaller ball");
        check(E.is_bigger(E), b + ": itself");
    }
}

/// Checked halfspaces: a box has an interior, a slab of width zero none.
void checked_halfspaces(const std::string &b) {
    const Tensor A({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}});
    check(Polytope(A, Tensor::ones({4})).is_full_dim(), b + ": the box");
    check(!Polytope(A, Tensor({1.0, -1.0, 1.0, 1.0})).is_full_dim(), b + ": a flat box");
    check(Polytope(A.slice(0, 0, 1), Tensor::ones({1})).is_full_dim(), b + ": a halfspace");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    for (const std::string check_setting : {"off", "on"}) {
        const LinProgCheckScope scope(check_setting);
        test::for_each_backend([&](const std::string &b) {
            flat_sets_stay_flat_at_every_scale(b + " " + check_setting);
            full_sets_stay_full_at_every_scale(b + " " + check_setting);
            checked_halfspaces(b + " " + check_setting);
        });
    }
    return test::finish("full dimension");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
