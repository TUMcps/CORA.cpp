// test_poly_zonotope_contains_point_set - PolyZonotope contains_point_set: inside and far
//
// Random points of the set lie in the union of the split enclosures; a point far outside does
// not; wrong shapes and counts are refused.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/containsPointSet.m
// PROPERTY: contSet/@polyZonotope/containsPointSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "poly_zonotope_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(17);
        const PolyZonotope P = test::random_poly(rng, 2);
        const Tensor pts = test::sample(P, rng, 30);
        check(P.contains_point_set(pts), b + ": the points of the set");
        check(P.contains_point_set(pts, 0, 1), b + ": no split, order 1");
        check(!P.contains_point_set(Tensor::from_data({100.0, 100.0}, {1, 2})), b + ": far point");
        // only independent generators: the split halves them
        const PolyZonotope Z(test::vec({0.0, 0.0}), Tensor::zeros({0, 2}),
                             Tensor::from_data({1.0, 0.0, 0.0, 1.0}, {2, 2}), {}, {});
        check(Z.contains_point_set(Tensor::from_data({0.9, -0.9}, {1, 2}), 3), b + ": in the box");
        check(!Z.contains_point_set(Tensor::from_data({1.1, 0.0}, {1, 2}), 3), b + ": outside");
        check(test::raises([&] { P.contains_point_set(Tensor::zeros({1, 3})); },
                           Error::dimension_mismatch),
              b + ": wrong dimension");
        check(test::raises([&] { P.contains_point_set(pts, -1); }, Error::wrong_value),
              b + ": negative splits");
    });
    const PolyZonotope P = test::sample_poly();
    ChecksScope off(false);
    check(P.contains_point_set(P.center().expand_dims(0)), "contains_point_set: checks off");
    return test::finish("poly_zonotope contains_point_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
