// test_ellipsoid_is_intersecting - Ellipsoid is_intersecting: meeting points and ellipsoids

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/isIntersecting_.m
// PROPERTY: contSet/@ellipsoid/isIntersecting_.m
// CORA: contSet/@ellipsoid/private/priv_isIntersectingMixed.m
// PROPERTY: contSet/@ellipsoid/private/priv_isIntersectingMixed.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h" // IWYU pragma: keep
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/registry.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "ellipsoid_testing.h" // IWYU pragma: keep
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Points are met if all lie in the ellipsoid; two ellipsoids where one is a point; the rest
/// refused.
void intersecting_known(const std::string &b) {
    const Ellipsoid E(vec({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    check(E.is_intersecting(vec({1.0, 2.0})) && !E.is_intersecting(vec({5.0, 5.0})),
          b + ": points");
    const Ellipsoid point(vec({1.0, 3.0}), Tensor::zeros({2, 2}));
    check(E.is_intersecting(point) && point.is_intersecting(E),
          b + ": a point on the boundary, either way");
    check(!E.is_intersecting(Ellipsoid(vec({9.0, 9.0}), Tensor::zeros({2, 2}))),
          b + ": a point outside");
    check(!E.is_intersecting(Ellipsoid::empty(2)) && !Ellipsoid::empty(2).is_intersecting(E),
          b + ": empty");
    check(E.is_intersecting(E) && E.is_intersecting(Ellipsoid(vec({1.0, 0.5}), Tensor::eye(2))) &&
              !E.is_intersecting(Ellipsoid(vec({9.0, 0.0}), Tensor::eye(2))),
          b + ": two proper ones: the distance decides");
    check(is_intersecting(E, point) && is_intersecting(point, E), b + ": registry");
}


/// CORA's example: an ellipsoid and a zonotope, the registry's answer in either order; the exact
/// method has no algorithm.
void zonotope_known(const std::string &b) {
    const Ellipsoid E(vec({1.0, 2.0}), Tensor({{5.0, 7.0}, {7.0, 13.0}}));
    const Zonotope Z1(vec({1.5, 1.5}), Tensor({{0.5, 0.0}, {0.0, 0.5}}));
    const Zonotope Z2(vec({30.0, 0.0}), Tensor({{0.5, 0.0}, {0.0, 0.5}}));
    check(E.is_intersecting(Z1) && !E.is_intersecting(Z2), b + ": zonotope");
    check(E.is_intersecting(Z1, "approx") == is_intersecting(E, Z1) && is_intersecting(Z1, E) &&
              !is_intersecting(Z2, E),
          b + ": the registry, either order");
    check(test::raises([&] { E.is_intersecting(Z1, "exact"); }, Error::no_exact_alg),
          b + ": no exact test");
    check(test::raises([&] { E.is_intersecting(Z1, "other"); }, Error::wrong_value),
          b + ": the method");
    // the empty ellipsoid and a point ellipsoid
    check(!Ellipsoid::empty(2).is_intersecting(Z1) &&
              !E.is_intersecting(Zonotope(vec({50.0, 0.0}), Tensor::zeros({1, 2}))),
          b + ": empty, a far point");
    const Ellipsoid point(vec({1.5, 1.5}), Tensor::zeros({2, 2}));
    check(point.is_intersecting(Z1) && !point.is_intersecting(Z2), b + ": a point ellipsoid");
    check(test::raises(
              [&] { E.is_intersecting(Zonotope(Tensor::zeros({3}), Tensor::zeros({1, 3}))); },
              Error::dimension_mismatch),
          b + ": dimension");
}

/// The other sets: the same test through their quadratic maps, and the registry.
void other_sets_known(const std::string &b) {
    const Ellipsoid E(vec({1.0, 2.0}), Tensor({{5.0, 7.0}, {7.0, 13.0}}));
    const Interval near(vec({1.0, 1.0}), vec({2.0, 2.0})), far(vec({30.0, 0.0}), vec({31.0, 1.0}));
    check(E.is_intersecting(near) && !E.is_intersecting(far) && is_intersecting(near, E) &&
              !is_intersecting(E, far),
          b + ": interval");
    const Zonotope Zn(vec({1.5, 1.5}), Tensor({{0.5, 0.0}, {0.0, 0.5}})),
        Zf(vec({30.0, 0.0}), Tensor({{0.5, 0.0}, {0.0, 0.5}}));
    check(E.is_intersecting(ConZonotope(Zn)) && !E.is_intersecting(ConZonotope(Zf)) &&
              is_intersecting(E, ConZonotope(Zn)),
          b + ": constrained zonotope");
    check(E.is_intersecting(ZonoBundle(std::vector<Zonotope>{Zn})) &&
              !E.is_intersecting(ZonoBundle(std::vector<Zonotope>{Zf})) &&
              is_intersecting(E, ZonoBundle(std::vector<Zonotope>{Zn})),
          b + ": zonotope bundle");
    check(E.is_intersecting(PolyZonotope(Zn)) && !E.is_intersecting(PolyZonotope(Zf)) &&
              is_intersecting(E, PolyZonotope(Zn)),
          b + ": polynomial zonotope");
    // without constraints: as the zonotope
    check(E.is_intersecting(ConPolyZono(Zn)) && !E.is_intersecting(ConPolyZono(Zf)) &&
              is_intersecting(E, ConPolyZono(Zn)) && is_intersecting(ConPolyZono(Zn), E),
          b + ": constrained polynomial zonotope");
    // empty sets, a point ellipsoid
    const Ellipsoid point(vec({1.5, 1.5}), Tensor::zeros({2, 2}));
    check(!E.is_intersecting(Interval::empty(2)) && !E.is_intersecting(ConZonotope::empty(2)) &&
              !E.is_intersecting(ZonoBundle::empty(2)),
          b + ": empty sets");
    check(point.is_intersecting(near) && !point.is_intersecting(far) &&
              point.is_intersecting(ConZonotope(Zn)) &&
              point.is_intersecting(ZonoBundle(std::vector<Zonotope>{Zn})) &&
              point.is_intersecting(PolyZonotope(Zn)) && !point.is_intersecting(PolyZonotope(Zf)) &&
              point.is_intersecting(ConPolyZono(Zn)) && !point.is_intersecting(ConPolyZono(Zf)),
          b + ": a point ellipsoid");
}

/// A random zonotope of the dimension n around the center c.
Zonotope random_zonotope(Rng &rng, int64_t n, const Tensor &c) {
    return Zonotope::generate_random(rng, n, c);
}

/// PROPERTY: a sampled point of the zonotope that lies in the ellipsoid makes the answer true;
/// a zonotope around a point of the ellipsoid meets it, whatever the dimension and a degenerate
/// ellipsoid, for every set kind. The answer is never "false" where the sets meet.
void zonotope_sampling(const std::string &b) {
    Rng rng(20261216);
    int64_t met = 0, sampled = 0;
    for (const int64_t n : {2, 3, 5, 10}) {
        for (const bool degenerate : {false, true}) {
            for (int run = 0; run < 3; ++run) {
                const Ellipsoid E = Ellipsoid::generate_random(rng, n, std::nullopt, degenerate);
                // a zonotope around a point of E: they meet
                const Tensor s = E.rand_point(1, "standard", rng).reshape({n});
                const Zonotope Z = random_zonotope(rng, n, s);
                bool all_true = E.is_intersecting(Z) && E.is_intersecting(Z.interval()) &&
                                E.is_intersecting(ConZonotope(Z)) &&
                                E.is_intersecting(ZonoBundle(std::vector<Zonotope>{Z})) &&
                                E.is_intersecting(PolyZonotope(Z)) &&
                                E.is_intersecting(ConPolyZono(Z)) && is_intersecting(Z, E);
                check(all_true, b + ": around a point of E, n = " + std::to_string(n));
                met += all_true ? 1 : 0;
                // a zonotope anywhere: sampled points in E force the answer true
                const Zonotope Y = random_zonotope(rng, n, E.q() + s * 0.5);
                const Tensor pts = Y.rand_point(200, "standard", rng);
                if (E.contains(pts, "exact").any()) {
                    ++sampled;
                    check(E.is_intersecting(Y),
                          b + ": a sampled point lies in E, n = " + std::to_string(n));
                }
            }
        }
    }
    check(met > 0 && sampled > 0, b + ": the sampled cases occur");
}

/// PROPERTY: sets far apart, along a separating hyperplane, do not meet; for a diagonal shape
/// matrix and an axis-aligned box the interval test is exact: it agrees with the clamped distance.
void zonotope_separated(const std::string &b) {
    Rng rng(1216);
    for (const int64_t n : {2, 4, 8}) {
        const Ellipsoid E = Ellipsoid::generate_random(rng, n);
        // the direction a, and the zonotope moved 1000 beyond the support of E along it
        const Tensor a = test::normal_matrix(rng, n, 1).squeeze(-1);
        const double h =
            (a.multiply(E.q()).sum().item()) +
            std::sqrt(E.Q().matmul(a.expand_dims(-1)).squeeze(-1).multiply(a).sum().item());
        const Zonotope Z = random_zonotope(rng, n, Tensor::zeros({n}));
        const double lo = -Z.support_function(a * -1.0).item();
        const Zonotope far = Z.plus(a * ((h + 1000.0 - lo) / a.multiply(a).sum().item()));
        check(!E.is_intersecting(far) && !is_intersecting(far, E),
              b + ": separated by a hyperplane, n = " + std::to_string(n));
    }
    // diagonal Q, a box: exact
    for (int run = 0; run < 20; ++run) {
        std::vector<double> d(3), c(3), r(3);
        rng.uniform(d.data(), d.size(), 0.0, 1.0);
        rng.normal(c.data(), c.size(), 3.0);
        rng.uniform(r.data(), r.size(), 0.0, 1.0);
        double form = 0.0;
        std::vector<double> q(3, 0.0), Qd(9, 0.0), Gd(9, 0.0);
        for (std::size_t i = 0; i < 3; ++i) {
            d[i] += 0.5;
            Qd[4 * i] = d[i];
            Gd[4 * i] = r[i];
            // the clamped distance of the box center to the origin of the ellipsoid
            const double gap = std::max(0.0, std::abs(c[i]) - r[i]);
            form += gap * gap / d[i];
        }
        const Ellipsoid E(Tensor::from_data(q, {3}), Tensor::from_data(Qd, {3, 3}));
        const Zonotope Z(Tensor::from_data(c, {3}), Tensor::from_data(Gd, {3, 3}));
        if (std::abs(form - 1.0) > 1e-9) {
            check(E.is_intersecting(Z) == (form <= 1.0), b + ": a box, exact for a diagonal shape");
        }
    }
}

/// A wrong dimension is refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const Ellipsoid E(vec({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    check(test::raises([&] { E.is_intersecting(Ellipsoid(Tensor::eye(3))); },
                       Error::dimension_mismatch),
          "is_intersecting: dimension");
    check(test::raises([&] { E.is_intersecting(vec({1.0})); }, Error::dimension_mismatch),
          "is_intersecting: points");
    const Zonotope Z3(Tensor::zeros({3}), Tensor::zeros({1, 3}));
    check(
        test::raises([&] { E.is_intersecting(Interval(Tensor::zeros({3}), Tensor::zeros({3}))); },
                     Error::dimension_mismatch) &&
            test::raises([&] { E.is_intersecting(ConZonotope(Z3)); }, Error::dimension_mismatch) &&
            test::raises([&] { E.is_intersecting(ZonoBundle(std::vector<Zonotope>{Z3})); },
                         Error::dimension_mismatch) &&
            test::raises([&] { E.is_intersecting(PolyZonotope(Z3)); }, Error::dimension_mismatch),
        "is_intersecting: dimension of the other sets");
    check(test::raises([&] { E.is_intersecting(vec({1.0, 2.0}), -1.0); }, Error::wrong_value),
          "is_intersecting: tol");
    ChecksScope off(false);
    check(E.is_intersecting(vec({1.0, 2.0})), "is_intersecting: works with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        intersecting_known(b);
        zonotope_known(b);
        other_sets_known(b);
        zonotope_sampling(b);
        zonotope_separated(b);
    });
    checks_and_their_switch();
    return test::finish("ellipsoid is_intersecting");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
