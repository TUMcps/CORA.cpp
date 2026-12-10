// test_zono_bundle_rand_point - ZonoBundle::rand_point: random points of a bundle

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/randPoint_.m
// PROPERTY: contSet/@zonoBundle/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "zono_bundle_testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Stated property: the points of either type are in every member.
void rand_point_property(const std::string &b) {
    Rng rng(69);
    for (int k = 0; k < 3; ++k) {
        const ZonoBundle zono_bundle = test::random_zono_bundle(rng, 3, 2, 4);
        for (const char *type : {"standard", "extreme"}) {
            const Tensor points = zono_bundle.rand_point(6, type, rng);
            check(points.shape() == Shape{6, 3} && zono_bundle.contains(points).all(),
                  b + ": " + type + " points are inside");
        }
        check(zono_bundle.contains(Set(zono_bundle)->rand_point(4, rng)).all(),
              b + ": through the interface");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(rand_point_property);
    Rng rng(1);
    const ZonoBundle zono_bundle = test::two_zonotopes();
    check(test::raises([&] { zono_bundle.rand_point(-1, "standard", rng); }, Error::wrong_value),
          "rand_point: a negative number");
    check(test::raises([&] { zono_bundle.rand_point(2, "uniform", rng); }, Error::wrong_value),
          "rand_point: another type");
    // without a generator the points are those of a fresh Rng(kSeed)
    Rng fresh(kSeed);
    check(close(zono_bundle.rand_point(3, "standard"), zono_bundle.rand_point(3, "standard", fresh),
                0),
          "rand_point: a fresh generator");
    ChecksScope off(false);
    check(zono_bundle.rand_point(2, "standard", rng).shape() == Shape{2, 2},
          "rand_point: the same with the checks off");
    return test::finish("zono_bundle rand_point");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
