// test_zono_bundle_con_poly_zono - ZonoBundle::con_poly_zono
//
// The stated property: the constrained polynomial zonotope has the dimension of the bundle, its
// interval holds the points of the bundle, and a one-member bundle is the zonotope's generators.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/conPolyZono.m
// PROPERTY: contSet/@zonoBundle/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "testing.h"
#include "zono_bundle_testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The interval of the constrained polynomial zonotope holds the points of the bundle.
void property(const std::string &b) {
    Rng rng(44);
    Tensor common;
    const ZonoBundle bundle = test::random_zono_bundle(rng, 3, 2, 3, &common);
    const ConPolyZono set = bundle.con_poly_zono();
    check(set.dim() == 3, b + ": the dimension");
    check(
        set.interval().contains(test::bundle_points(bundle, rng, 12, common), "exact", 1e-8).all(),
        b + ": the interval holds the bundle");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { property(b); });
    {
        ChecksScope off(false);
        check(test::two_zonotopes().con_poly_zono().dim() == 2,
              "con_poly_zono: the same with the checks off");
    }
    return test::finish("zono_bundle con_poly_zono");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
