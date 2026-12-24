// test_zono_bundle_shrink - ZonoBundle::shrink: a parallelotope per member around the bundle

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/shrink.m
// PROPERTY: contSet/@zonoBundle/shrink.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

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

/// Two boxes: each new member is the box of their intersection.
void shrink_known(const std::string &b) {
    const Zonotope left(Tensor::from_data({0.0, 0.0}, {2}),
                        Tensor::from_data({2.0, 0.0, 0.0, 1.0}, {2, 2}));
    const Zonotope right = left + Tensor::from_data({2.0, 0.0}, {2});
    const ZonoBundle result = ZonoBundle({left, right}).shrink();
    check(result.parallel_sets() == 2 && close(result.interval().inf(), {0, -1}, 1e-12) &&
              close(result.interval().sup(), {2, 1}, 1e-12),
          b + ": the intersection of two boxes");
}

/// Stated property: every point of the bundle is in every new member, a parallelotope.
void shrink_property(const std::string &b) {
    Rng rng(68);
    Tensor common;
    const ZonoBundle bundle = test::random_zono_bundle(rng, 2, 3, 5, &common);
    const ZonoBundle result = bundle.shrink();
    const Tensor points = test::bundle_points(bundle, rng, 12, common);
    bool covered = result.parallel_sets() == 3;
    for (const Zonotope &Z : result.zonotopes()) {
        covered = covered && Z.nr_generators() == 2 &&
                  Z.contains(points, "exact", default_tol(DType::float64)).all();
    }
    check(covered, b + ": parallelotopes that cover the bundle");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        shrink_known(b);
        shrink_property(b);
    });
    const ZonoBundle bundle = test::two_zonotopes();
    ChecksScope off(false);
    check(bundle.shrink().parallel_sets() == 2, "shrink: the same with the checks off");
    return test::finish("zono_bundle shrink");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
