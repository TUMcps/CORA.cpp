// test_zono_bundle_reduce_combined - ZonoBundle::reduce_combined: one parallelotope

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/reduceCombined.m
// PROPERTY: contSet/@zonoBundle/reduceCombined.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"
#include "zono_bundle_testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Two boxes: the longest generators give the axes, and the result is their intersection.
void combined_known(const std::string &b) {
    // two boxes, [-2, 2] x [-1, 1] and [0, 4] x [-1, 1]: the directions are the axes
    const Zonotope left(Tensor::from_data({0.0, 0.0}, {2}),
                        Tensor::from_data({2.0, 0.0, 0.0, 1.0}, {2, 2}));
    const Zonotope right = left + Tensor::from_data({2.0, 0.0}, {2});
    const Zonotope Z = ZonoBundle({left, right}).reduce_combined();
    check(close(Z.interval().inf(), {0, -1}, 1e-12) && close(Z.interval().sup(), {2, 1}, 1e-12),
          b + ": the intersection of two boxes");
}

/// Stated property: every point of the bundle is in the parallelotope, which has n generators.
void combined_property(const std::string &b) {
    Rng rng(67);
    Tensor common;
    const ZonoBundle bundle = test::random_zono_bundle(rng, 3, 2, 5, &common);
    const Zonotope Z = bundle.reduce_combined();
    const Tensor points = test::bundle_points(bundle, rng, 12, common);
    check(Z.nr_generators() == 3 && Z.contains(points, "exact", default_tol(DType::float64)).all(),
          b + ": a parallelotope that covers the bundle");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        combined_known(b);
        combined_property(b);
    });
    const ZonoBundle bundle = test::two_zonotopes();
    check(test::raises([&] { bundle.reduce_combined("girard"); }, Error::wrong_value),
          "reduce_combined: another method");
    // fewer generators than dimensions: the directions have no inverse, the axes serve
    const ZonoBundle segments(
        {Zonotope(Tensor::zeros({2}), Tensor::from_data({1.0, 1.0}, {1, 2}))});
    const Zonotope box = segments.reduce_combined();
    check(close(box.interval().inf(), {-1, -1}, 1e-12) &&
              close(box.interval().sup(), {1, 1}, 1e-12),
          "reduce_combined: a segment gives its box");
    ChecksScope off(false);
    check(bundle.reduce_combined().nr_generators() == 2,
          "reduce_combined: the same with the checks off");
    return test::finish("zono_bundle reduce_combined");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
