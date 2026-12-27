// test_zonotope_rand_point_matrix - random matrices of a matrix zonotope
//
// The shape of the points, every point in the set, the extreme ones at the corners.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matZonotope/randPoint.m
// PROPERTY: matrixSet/@matZonotope/randPoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The 2 x 3 matrix zonotope with center 0 and two generators.
Zonotope aux_zonotope() {
    return Zonotope::matrix(
        Tensor::zeros({2, 3}),
        Tensor::from_data({1, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 1}, Shape{2, 2, 3}));
}

/// Points of both types.
void aux_points() {
    Rng rng(3);
    const Zonotope Z = aux_zonotope();
    const Tensor p = Z.rand_point(20, "standard", rng);
    check(p.shape() == Shape{20, 2, 3}, "points of a matrix zonotope are matrices");
    bool inside = true;
    for (int64_t k = 0; k < 8; ++k) {
        inside = inside && Z.contains(p.slice(0, k, k + 1).squeeze(0), "exact", 1e-9).all();
    }
    check(inside, "the standard points are in the set");
    const Tensor e = Z.rand_point(8, "extreme", rng);
    check(e.abs().max().item() == 2.0, "extreme points at the corners");
    check(Z.rand_point(4, rng).shape() == Shape{4, 2, 3}, "without a type");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_points(); });
    return test::finish("zonotope rand_point_matrix");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
