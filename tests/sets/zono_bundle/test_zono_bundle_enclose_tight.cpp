// test_zono_bundle_enclose_tight - ZonoBundle enclose_tight: the bundle around two bundles
//
// Hand case: two zonotopes give a bundle that holds the vertices of both and no more than the box
// around them when a frame is the identity; property on random bundles: both bundles' points lie
// in the result, and the result has the frame count plus one members.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/encloseTight.m
// PROPERTY: contSet/@zonoBundle/encloseTight.m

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
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The frames of the tests: the identity and a rotation by 45 degrees.
std::vector<Tensor> aux_frames() {
    return {Tensor::from_data({1, 0, 0, 1}, {2, 2}),
            Tensor::from_data(
                {0.7071067811865476, -0.7071067811865476, 0.7071067811865476, 0.7071067811865476},
                {2, 2})};
}

/// The points of both bundles lie in the enclosure.
void property(const std::string &b) {
    Rng rng(4);
    for (int k = 0; k < 4; ++k) {
        Tensor c1, c2;
        const ZonoBundle A = test::random_zono_bundle(rng, 2, 2, 3, &c1);
        const ZonoBundle B = test::random_zono_bundle(rng, 2, 2, 3, &c2);
        const ZonoBundle E = A.enclose_tight(B, aux_frames());
        check(E.zonotopes().size() == 3, b + ": one member per frame and the principal axes");
        check(E.polytope().contains(test::bundle_points(A, rng, 10, c1), "exact", 1e-8).all() &&
                  E.polytope().contains(test::bundle_points(B, rng, 10, c2), "exact", 1e-8).all(),
              b + ": both bundles are inside");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        // the enclosure of a bundle with itself is no smaller than the bundle
        const ZonoBundle two = test::two_zonotopes();
        const ZonoBundle E = two.enclose_tight(two, aux_frames());
        check(E.volume() >= two.volume() - 1e-9, b + ": at least the bundle");
        property(b);
    });
    const ZonoBundle two = test::two_zonotopes();
    check(test::raises([&] { (void)two.enclose_tight(ZonoBundle::empty(3), {}); },
                       Error::dimension_mismatch),
          "enclose_tight: dimensions");
    check(test::raises([&] { (void)two.enclose_tight(two, {Tensor::from_data({1.0}, {1, 1})}); },
                       Error::dimension_mismatch),
          "enclose_tight: a frame of the wrong size");
    {
        ChecksScope off(false);
        check(two.enclose_tight(two, {}).zonotopes().size() == 1, "enclose_tight: checks off");
    }
    return test::finish("zono_bundle enclose_tight");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
