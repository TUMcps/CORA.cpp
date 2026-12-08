// test_zono_bundle_polytope - ZonoBundle::polytope: the halfspace form of a bundle

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/polytope.m
// PROPERTY: contSet/@zonoBundle/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "zono_bundle_testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The intersection of the two zonotopes: points of both members are in, points outside either
/// member are out.
void polytope_known(const std::string &b) {
    const Polytope P = test::two_zonotopes().polytope();
    check(P.contains(vec({0.0, 0.0})) && P.contains(vec({2.0, 0.0})) && P.contains(vec({1.0, 1.0})),
          b + ": points of both members");
    check(!P.contains(vec({2.5, 0.0})) && !P.contains(vec({-1.5, 0.0})) &&
              !P.contains(vec({0.0, 1.5})),
          b + ": points outside a member");
}

/// Stated property: the points of the bundle are in the polytope.
void polytope_property(const std::string &b) {
    Rng rng(67);
    Tensor common;
    const ZonoBundle zono_bundle = test::random_zono_bundle(rng, 3, 2, 4, &common);
    check(zono_bundle.polytope().contains(test::bundle_points(zono_bundle, rng, 12, common)).all(),
          b + ": the points are inside");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        polytope_known(b);
        polytope_property(b);
    });
    const Zonotope Z(vec({0.0}), Tensor({{1.0}}));
    check(
        test::raises([&] { ZonoBundle(std::vector<Zonotope>{Zonotope::stack({Z, Z})}).polytope(); },
                     Error::not_supported),
        "polytope: a batch");
    ChecksScope off(false);
    check(test::two_zonotopes().polytope().dim() == 2, "polytope: the same with the checks off");
    return test::finish("zono_bundle polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
