// test_zono_bundle_contains - ZonoBundle::contains: points, a zonotope, an interval or a bundle

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@zonoBundle/contains_.m
// PROPERTY: contSet/@zonoBundle/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "testing.h"
#include "zono_bundle_testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The squares [-1, 1]^2 and [0, 2]^2 meet in [0, 1]^2.
ZonoBundle squares() {
    const Tensor I2({{1.0, 0.0}, {0.0, 1.0}});
    return ZonoBundle({Zonotope(vec({0.0, 0.0}), I2), Zonotope(vec({1.0, 1.0}), I2)});
}

/// Points: inside, in one member only and outside, by both exact methods ("approx" is "exact").
void points(const std::string &b) {
    const ZonoBundle bundle = squares();
    for (const std::string method : {"exact", "exact:zonotope", "approx"}) {
        check(bundle.contains(vec({0.5, 0.5}), method), b + ": inside, " + method);
        check(!bundle.contains(vec({-0.5, -0.5}), method), b + ": in one member only, " + method);
        check(!bundle.contains(vec({5.0, 0.0}), method), b + ": outside, " + method);
    }
    const Tensor two_points = Tensor({{0.5, 0.5}, {0.25, 0.75}});
    check(bundle.contains(two_points).all(), b + ": all rows must be inside");
    check(!bundle.contains(Tensor({{0.5, 0.5}, {5.0, 5.0}})).all(), b + ": one row outside");
    const Tensor mixed = Tensor({{0.5, 0.5}, {5.0, 5.0}, {-0.5, -0.5}, {0.25, 0.75}});
    for (const char *method : {"exact", "exact:zonotope", "exact:polytope"}) {
        check(test::close(bundle.contains(mixed, method).tensor(), {1.0, 0.0, 0.0, 1.0}),
              b + ": a flag per point, " + method);
    }
    check(bundle.contains(vec({1.0 + 1e-15, 0.5})),
          b + ": a point on the border, up to the tolerance");
    check(!bundle.contains(vec({1.001, 0.5}), "exact", 1e-6), b + ": beyond the tolerance");
}

/// A zonotope or an interval is inside if every member holds it; a bundle if each facet of each
/// member holds it.
void aux_sets(const std::string &b) {
    const ZonoBundle bundle = squares();
    const Zonotope small(vec({0.5, 0.5}), Tensor({{0.25, 0.0}, {0.0, 0.25}})),
        shifted(vec({0.0, 0.0}), Tensor({{0.5, 0.0}, {0.0, 0.5}}));
    check(bundle.contains(small), b + ": a small zonotope");
    check(!bundle.contains(shifted), b + ": a zonotope that leaves the second member");
    check(bundle.contains(Interval(vec({0.25, 0.25}), vec({0.75, 0.75}))),
          b + ": an interval inside");
    check(!bundle.contains(Interval(vec({-0.25, 0.25}), vec({0.75, 0.75}))),
          b + ": an interval outside");
    check(bundle.contains(Interval::empty(2)), b + ": the empty interval");
    const ZonoBundle inner = bundle.intersect(small);
    check(bundle.contains(inner) && !inner.contains(bundle) && bundle.contains(bundle),
          b + ": bundles");
    check(contains(Set(bundle), Set(small)) && !contains(Set(bundle), Set(shifted)),
          b + ": through the registry");
    check(bundle.contains(ZonoBundle::empty(2)), b + ": the empty bundle is inside");
    check(!ZonoBundle::empty(2).contains(bundle), b + ": the empty bundle holds nothing");
}

/// Stated property: sampled points of the bundle are inside, and a bundle holds the intersection
/// with anything.
void sampled_points(const std::string &b) {
    Rng rng(31);
    Tensor x0, y0;
    const ZonoBundle bundle = test::random_zono_bundle(rng, 3, 3, 4, &x0);
    const Tensor points = test::bundle_points(bundle, rng, 10, x0);
    check(bundle.contains(points, "exact", default_tol(DType::float64)).all() &&
              bundle.contains(points, "exact:zonotope", default_tol(DType::float64)).all() &&
              bundle.contains(points, "exact:polytope", default_tol(DType::float64)).all(),
          b + ": sampled points");
    const Zonotope other = test::random_zono_bundle(rng, 3, 1, 4, &y0).zonotopes()[0];
    check(bundle.contains(bundle.intersect(other)) &&
              bundle.contains(bundle.intersect(other), "exact:polytope", 1e-9),
          b + ": the intersection with a zonotope");
    // the polytope of the bundle agrees with the members on a far point and a member itself
    const Tensor far = x0 * 0.0 + 100.0;
    check(!bundle.contains(far, "exact:polytope") &&
              bundle.contains(bundle.zonotopes()[0], "exact:polytope") ==
                  bundle.contains(bundle.zonotopes()[0]),
          b + ": exact:polytope as exact");
}

/// Unknown methods, a batch and points of another size are refused; the same call
/// with the checks off.
void checks_and_their_switch() {
    const ZonoBundle bundle = squares();
    const Zonotope Z(vec({0.5, 0.5}), Tensor({{0.25, 0.0}}));
    check(test::raises([&] { bundle.contains(Z, "approx"); }, Error::not_supported),
          "contains: approx for a set");
    check(
        test::raises([&] { bundle.contains(vec({0.5, 0.5}), "sampling"); }, Error::no_specific_alg),
        "contains: an unknown method");
    check(test::raises([&] { bundle.contains(vec({0.5})); }, Error::dimension_mismatch),
          "contains: points of another dimension");
    check(
        test::raises([&] { bundle.contains(Zonotope::stack({Z, Z})); }, Error::dimension_mismatch),
        "contains: a batch operand");
    check(
        test::raises([&] { bundle.contains(vec({0.5, 0.5}), "exact", -1.0); }, Error::wrong_value),
        "contains: tol < 0");
    ChecksScope off(false);
    // the same with the checks off
    check(bundle.contains(vec({0.5, 0.5})), "contains: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        points(b);
        aux_sets(b);
        sampled_points(b);
    });
    checks_and_their_switch();
    return test::finish("zono_bundle contains");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
