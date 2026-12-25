// test_zono_bundle_is_intersecting - ZonoBundle::is_intersecting: whether it meets a set or points

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "sets/zono_bundle/private/priv.h"
#include "testing.h"

#include <cmath>
#include <limits>
#include <string>
#include <vector>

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

/// The exact test decides: sets that meet the intersection, sets that meet one member only, and
/// sets that touch it.
void exact_test(const std::string &b) {
    const ZonoBundle bundle = squares();
    const Tensor I2({{0.5, 0.0}, {0.0, 0.5}});
    const Zonotope inside(vec({0.5, 0.5}), I2), in_one(vec({-0.75, -0.75}), I2),
        touching(vec({1.5, 0.5}), I2), apart(vec({5.0, 5.0}), I2);
    check(bundle.is_intersecting(inside), b + ": a zonotope inside");
    check(!bundle.is_intersecting(in_one), b + ": a zonotope that meets one member only");
    check(bundle.is_intersecting(touching), b + ": a zonotope that touches the border");
    check(!bundle.is_intersecting(apart), b + ": a far zonotope");
    check(bundle.is_intersecting(Interval(vec({0.9, 0.9}), vec({3.0, 3.0}))), b + ": an interval");
    check(!bundle.is_intersecting(Interval(vec({-2.0, -2.0}), vec({-0.5, -0.5}))),
          b + ": an interval in the first member only");
    check(!bundle.is_intersecting(Interval::empty(2)), b + ": the empty interval meets nothing");
    // a bundle, and points
    check(bundle.is_intersecting(ZonoBundle({inside, inside})), b + ": a bundle");
    check(!bundle.is_intersecting(ZonoBundle(std::vector<Zonotope>{in_one})),
          b + ": a bundle that misses");
    check(bundle.is_intersecting(vec({0.5, 0.5})).all() &&
              !bundle.is_intersecting(vec({-0.5, -0.5})).all(),
          b + ": a point");
    check(test::close(bundle.is_intersecting(Tensor({{0.5, 0.5}, {-0.5, -0.5}})).tensor(),
                      {1.0, 0.0}, 0.0),
          b + ": a flag per point");
    check(!ZonoBundle::empty(2).is_intersecting(bundle), b + ": the empty bundle meets nothing");
    // the empty bundle and the registry
    check(is_intersecting(Set(bundle), Set(inside)) && is_intersecting(Set(inside), Set(bundle)),
          b + ": through the registry, in both orders");
}

/// The approximate test compares the intervals: it says true for sets that are apart but whose
/// intervals overlap, and false when the intervals are apart.
void approximate_test(const std::string &b) {
    const Tensor I2({{5.0, 0.0}, {0.0, 5.0}});
    const Zonotope diagonal(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}));
    const ZonoBundle bundle({diagonal, Zonotope(vec({0.0, 0.0}), I2)});
    const Zonotope off_diagonal(vec({0.9, -0.9}), Tensor({{0.01, 0.0}}));
    check(!bundle.is_intersecting(off_diagonal), b + ": exact: they are apart");
    check(bundle.is_intersecting(off_diagonal, "approx"), b + ": approx: the intervals overlap");
    check(!bundle.is_intersecting(Zonotope(vec({9.0, 9.0}), Tensor({{1.0, 1.0}})), "approx"),
          b + ": approx: the intervals are apart");
    check(bundle.is_intersecting(Interval(vec({1.0001, 0.0}), vec({2.0, 1.0})), "approx", 0.01),
          b + ": approx: the interval enlarged by tol");
    check(!bundle.is_intersecting(Interval(vec({1.0001, 0.0}), vec({2.0, 1.0})), "approx", 0.0),
          b + ": approx: not without it");
    check(bundle.is_intersecting(ZonoBundle(std::vector<Zonotope>{off_diagonal}), "approx"),
          b + ": approx: a bundle");
}

/// The proof that the members have no common point: a number that is not finite, in any member,
/// proves nothing, though the finite members alone are apart; so do members that touch. A single
/// member, one without generators and three of which each two meet are decided too.
void proved_disjoint() {
    const double inf = std::numeric_limits<double>::infinity();
    const Tensor I2({{0.5, 0.0}, {0.0, 0.5}});
    const Zonotope here(vec({0.0, 0.0}), I2), far(vec({5.0, 5.0}), I2);
    const auto proved = [](const std::vector<Zonotope> &Z) {
        return priv_bundle_proved_disjoint(ZonoBundle(Z));
    };
    check(proved({here, far}) && !proved({here, here}) && !proved({here}), "proof: two boxes");
    check(!proved({here, Zonotope(vec({1.0, 0.0}), I2)}), "proof: members that touch");
    for (const double bad : {inf, -inf, std::nan("")}) {
        const Zonotope center(vec({0.0, bad}), I2),
            generator(vec({0.0, 0.0}), Tensor({{0.5, 0.0}, {bad, 0.5}}));
        for (const Zonotope &Z : {center, generator}) {
            check(!proved({Z, here, far}) && !proved({here, far, Z}) && !proved({Z}),
                  "proof: a member that is not finite");
        }
    }
    // points, and the sides of a triangle: each two meet, the three do not
    const Tensor none = Tensor::zeros({0, 2});
    check(proved({here, Zonotope(vec({0.75, 0.0}), none)}) &&
              !proved({here, Zonotope(vec({0.25, 0.0}), none)}),
          "proof: a member without generators");
    const Zonotope bottom(vec({0.0, 0.0}), Tensor({{1.0, 0.0}})),
        left(vec({-0.5, 0.5}), Tensor({{0.5, 0.5}})), right(vec({0.5, 0.5}), Tensor({{0.5, -0.5}}));
    check(proved({bottom, left, right}) && !proved({bottom, left}) && !proved({left, right}) &&
              !proved({bottom, right}),
          "proof: three members of which each two meet");
}

/// A type that is neither, a batch and sets of another size are refused; the same call with the
/// checks off.
void checks_and_their_switch() {
    const ZonoBundle bundle = squares();
    const Zonotope Z(vec({0.5, 0.5}), Tensor({{0.25, 0.0}}));
    check(test::raises([&] { bundle.is_intersecting(Z, "fast"); }, Error::wrong_value),
          "is_intersecting: type");
    check(test::raises([&] { bundle.is_intersecting(Zonotope(vec({0.5}), Tensor({{1.0}}))); },
                       Error::dimension_mismatch),
          "is_intersecting: another dimension");
    check(test::raises([&] { bundle.is_intersecting(Zonotope::stack({Z, Z})); },
                       Error::dimension_mismatch),
          "is_intersecting: a batch operand");
    check(test::raises([&] { bundle.is_intersecting(Z, "exact", -1.0); }, Error::wrong_value),
          "is_intersecting: tol < 0");
    ChecksScope off(false);
    check(bundle.is_intersecting(Z), "is_intersecting: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        exact_test(b);
        approximate_test(b);
    });
    proved_disjoint();
    checks_and_their_switch();
    return test::finish("zono_bundle is_intersecting");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
