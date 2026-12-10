// test_con_zonotope_rand_point - ConZonotope::rand_point: random points of a constrained zonotope

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Severin Prenitzer, Adrian Kulmburg
// CORA: contSet/@conZonotope/randPoint_.m
// PROPERTY: contSet/@conZonotope/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_zonotope_testing.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Stated property: the points of either type are in the set, with and without constraints.
void rand_point_property(const std::string &b) {
    Rng rng(75);
    for (int k = 0; k < 3; ++k) {
        const ConZonotope cz = test::random_con_zonotope(rng, 3, 5, k);
        for (const char *type : {"standard", "extreme"}) {
            const Tensor points = cz.rand_point(8, type, rng);
            check(points.shape() == Shape{8, 3} && cz.contains(points).all(),
                  b + ": " + type + " points are inside");
        }
        check(cz.contains(Set(cz)->rand_point(4, rng)).all(), b + ": through the interface");
    }
    check(ConZonotope::empty(2).rand_point(3, "standard", rng).shape() == Shape{0, 2},
          b + ": the empty set has no point");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(rand_point_property);
    Rng rng(1);
    check(
        test::raises([&] { test::hexagon().rand_point(-1, "standard", rng); }, Error::wrong_value),
        "rand_point: a negative number");
    check(test::raises([&] { test::hexagon().rand_point(2, "uniform", rng); }, Error::wrong_value),
          "rand_point: another type");
    // without a generator the points are those of a fresh Rng(kSeed)
    Rng fresh(kSeed);
    check(close(test::hexagon().rand_point(3, "standard"),
                test::hexagon().rand_point(3, "standard", fresh), 0),
          "rand_point: a fresh generator");
    ChecksScope off(false);
    check(test::hexagon().rand_point(2, "standard", rng).shape() == Shape{2, 2},
          "rand_point: the same with the checks off");
    return test::finish("con_zonotope rand_point");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
