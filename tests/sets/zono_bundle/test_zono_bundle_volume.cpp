// test_zono_bundle_volume - ZonoBundle::volume
//
// Hand cases: a bundle of two copies of [-1, 1]^2 has the volume 4, the two zonotopes of the
// testing header meet in a polytope of at most the volume of each member; the stated property on
// random bundles: the volume is the fraction of random points of the first member that lie in all
// members, times its volume.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/volume_.m
// PROPERTY: contSet/@zonoBundle/volume_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"
#include "zono_bundle_testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Two copies of a square, and the two zonotopes of the testing header.
void hand_cases(const std::string &b) {
    const Zonotope square(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    check(close(ZonoBundle({square, square}).volume(), 4.0), b + ": two squares make 4");
    const ZonoBundle two = test::two_zonotopes();
    const double v = two.volume();
    check(v > 0.0 && v <= 8.0 + 1e-9, b + ": at most the first member (area 8)");
}

/// The fraction of points of the first member that lie in all members, times its area.
void monte_carlo(const std::string &b) {
    Rng rng(21);
    const ZonoBundle two = test::two_zonotopes();
    int inside = 0;
    const int N = 20000;
    const Tensor points = two.zonotopes().front().rand_point(N, rng);
    for (int i = 0; i < N; ++i) {
        inside += test::in_every_member(two, points.slice(-2, i, i + 1)) ? 1 : 0;
    }
    check(std::abs(8.0 * inside / N - two.volume()) < 0.2, b + ": the sampled volume agrees");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        hand_cases(b);
        monte_carlo(b);
    });
    {
        ChecksScope off(false);
        check(close(test::two_zonotopes().volume(), test::two_zonotopes().volume()),
              "volume: the same with the checks off");
    }
    return test::finish("zono_bundle volume");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
