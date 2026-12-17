// test_zono_bundle_convex_hull - ZonoBundle::convex_hull
//
// Hand cases: the hull of a bundle with itself is itself (same volume), with an empty bundle the
// other; the stated property on random bundles: the hull holds the points of both and its volume is
// at least each volume.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/convHull_.m
// PROPERTY: contSet/@zonoBundle/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "testing.h"
#include "zono_bundle_testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The hull of a bundle with itself and with the empty bundle.
void hand_cases(const std::string &b) {
    const ZonoBundle two = test::two_zonotopes();
    check(close(two.convex_hull(two).volume(), two.volume(), 1e-9), b + ": the hull with itself");
    check(close(two.convex_hull(ZonoBundle::empty(2)).volume(), two.volume(), 1e-9),
          b + ": the hull with the empty bundle");
}

/// The hull holds the points of both bundles.
void property(const std::string &b) {
    Rng rng(33);
    Tensor c1, c2;
    const ZonoBundle A = test::random_zono_bundle(rng, 2, 2, 3, &c1);
    const ZonoBundle B = test::random_zono_bundle(rng, 2, 2, 3, &c2);
    const ZonoBundle hull = A.convex_hull(B);
    check(hull.polytope().contains(test::bundle_points(A, rng, 10, c1), "exact", 1e-8).all() &&
              hull.polytope().contains(test::bundle_points(B, rng, 10, c2), "exact", 1e-8).all(),
          b + ": the hull holds both");
    check(hull.volume() >= A.volume() - 1e-9 && hull.volume() >= B.volume() - 1e-9,
          b + ": at least each volume");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        hand_cases(b);
        property(b);
    });
    check(test::raises([] { test::two_zonotopes().convex_hull(ZonoBundle::empty(3)); },
                       Error::dimension_mismatch),
          "convex_hull: dimensions");
    {
        ChecksScope off(false);
        check(close(test::two_zonotopes().convex_hull(test::two_zonotopes()).volume(),
                    test::two_zonotopes().volume(), 1e-9),
              "convex_hull: the same with the checks off");
    }
    return test::finish("zono_bundle convex_hull");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
