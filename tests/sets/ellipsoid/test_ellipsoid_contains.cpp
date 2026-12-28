// test_ellipsoid_contains - Ellipsoid::contains: points, zonotopes, intervals, trivial ellipsoids

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Niklas Kochdumper, Adrian Kulmburg, Mark Wetzlinger
// CORA: contSet/@ellipsoid/contains_.m
// CORA: contSet/@ellipsoid/private/priv_containsPoint.m
// CORA: contSet/@ellipsoid/private/priv_venumZonotope.m
// PROPERTY: contSet/@ellipsoid/contains_.m
// PROPERTY: contSet/@ellipsoid/private/priv_containsPoint.m
// PROPERTY: contSet/@ellipsoid/private/priv_venumZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "ellipsoid_testing.h"
#include "testing.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed with E = {(1, 2) + (x, y) : x^2/4 + y^2 <= 1}.
void contains_known(const std::string &b) {
    const Ellipsoid E(vec({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    check(E.contains(vec({3.0, 2.0})).all() && E.contains(vec({1.0, 2.0})).all(),
          b + ": the boundary and the center");
    check(!E.contains(vec({3.0, 3.0})).all(), b + ": a point outside");
    check(E.contains(Tensor({{1.0, 2.0}, {2.0, 2.0}})).all() &&
              !E.contains(Tensor({{1.0, 2.0}, {9.0, 2.0}})).all(),
          b + ": all points must be inside");
    check(E.contains(vec({3.0000001, 2.0}), "exact", 1e-6).all(),
          b + ": the tolerance admits a hair");
    check(!E.contains(vec({3.0000001, 2.0}), "exact", 0.0).all(), b + ": no tolerance, no hair");
    // zonotopes and intervals
    const Zonotope inside(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 0.5}}));
    const Zonotope sticks_out(vec({1.0, 2.0}), Tensor({{2.5, 0.0}, {0.0, 0.0}}));
    check(E.contains(inside) && !E.contains(sticks_out), b + ": zonotopes");
    const Interval box(vec({0.0, 1.5}), vec({2.0, 2.5})), wide(vec({-4.0, 0.0}), vec({6.0, 4.0}));
    check(E.contains(box) && !E.contains(wide),
          b + ": intervals (the corners of [0, 2] x [1.5, 2.5] are in)");
    const double inf = std::numeric_limits<double>::infinity();
    check(!E.contains(Interval(vec({0.0, 0.0}), vec({inf, 1.0}))), b + ": an unbounded interval");
    check(E.contains(Interval::empty(2)), b + ": the empty interval");
    check(E.contains(Zonotope(vec({1.0, 2.0}), Tensor::zeros({0, 2}))),
          b + ": a zonotope that is a point");
    // ellipsoids that are points, empty, or contained trivially
    const Ellipsoid point(vec({1.0, 2.0}), Tensor::zeros({2, 2}));
    check(point.contains(vec({1.0, 2.0})).all() && !point.contains(vec({1.0, 2.1})).all(),
          b + ": E a point");
    check(point.contains(Ellipsoid(vec({1.0, 2.0}), Tensor::zeros({2, 2}))) && !point.contains(E) &&
              point.contains(Ellipsoid::empty(2)),
          b + ": a point contains the same point and the empty set");
    check(!Ellipsoid::empty(2).contains(vec({0.0, 0.0})).all() &&
              Ellipsoid::empty(2).contains(Ellipsoid::empty(2)),
          b + ": the empty ellipsoid contains nothing but the empty set");
    check(E.contains(point) && E.contains(Ellipsoid::empty(2)) &&
              !E.contains(Ellipsoid(vec({9.0, 9.0}), Tensor::zeros({2, 2}))),
          b + ": E contains a point, the empty set, not a far point");
    // a degenerate E contains points of its segment only
    const Ellipsoid segment(Tensor({{1.0, 0.0}, {0.0, 0.0}}));
    check(segment.contains(vec({0.5, 0.0})).all() && !segment.contains(vec({0.5, 0.1})).all(),
          b + ": a segment");
}

/// Stated property: the search over the generators agrees with all 2^m vertices, also in 3D where
/// CORA enumerates; the points sampled in the set are inside exactly when its vertices are.
void contains_property(const std::string &b) {
    cora::Rng rng(37);
    for (int k = 0; k < 12; ++k) {
        const Ellipsoid E = test::random_ellipsoid(rng, 3, k % 4 == 3 ? 2 : -1);
        const double scale = 0.15 + 0.1 * k;
        const Zonotope Z(E.q() + test::normal_matrix(rng, 3, 1, 0.1).squeeze(-1),
                         test::normal_matrix(rng, 3, 4, scale * 0.3).matrix_transpose());
        bool all = true;
        for (int mask = 0; mask < 16; ++mask) {
            Tensor v = Z.center();
            for (int j = 0; j < 4; ++j) {
                v = v +
                    Z.generators().slice(0, j, j + 1).squeeze(0) * ((mask >> j) & 1 ? 1.0 : -1.0);
            }
            all = all && E.contains(v).all();
        }
        check(E.contains(Z) == all, b + ": the search agrees with the vertices");
        // the interval enclosure of half the generators: its corners decide as well
        const Interval I(Z.center() - Z.generators().abs().sum(0) * 0.5,
                         Z.center() + Z.generators().abs().sum(0) * 0.5);
        bool corners = true;
        for (int mask = 0; mask < 8; ++mask) {
            std::vector<double> sel;
            // the corners of the interval are contained
            sel.reserve(3);
            for (int j = 0; j < 3; ++j) {
                sel.push_back(((mask >> j) & 1) ? 1.0 : 0.0);
            }
            const Tensor w = Tensor::like(I.inf(), sel, {3});
            const Tensor corner = I.inf() + (I.sup() - I.inf()).multiply(w);
            corners = corners && E.contains(corner).all();
        }
        check(E.contains(I) == corners, b + ": an interval agrees with its corners");
    }
}

/// "approx" never says yes where the search says no, and says yes for a zonotope scaled down by
/// sqrt(pi / 2); a flat ellipsoid holds no zonotope that leaves its hull.
void approx_is_sufficient(const std::string &b) {
    cora::Rng rng(31);
    for (int k = 0; k < 20; ++k) {
        const int64_t n = 2 + k % 3;
        const Ellipsoid E = Ellipsoid::generate_random(rng, n);
        const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, 4);
        // Z around the center of E, scaled so that it touches the boundary
        const Tensor &G = Z.generators();
        const Zonotope image(E.q().zeros_like(), G.matmul(E.generators().pinv()));
        const Tensor fit = G * (1.0 / image.norm(Tensor::Norm::two, "exact").item());
        for (const double scale : {0.79, 0.9, 0.99, 1.01, 1.5}) {
            const Zonotope S(E.q(), fit * scale);
            const bool approx = E.contains(S, "approx");
            check(!approx || E.contains(S), b + ": approx implies exact");
            check(approx || scale > 0.8, b + ": approx up to the factor sqrt(pi / 2)");
        }
    }
    const Ellipsoid flat(Tensor({{4.0, 0.0}, {0.0, 0.0}}));
    check(flat.contains(Zonotope(vec({0.5, 0.0}), Tensor({{1.0, 0.0}, {0.4, 0.0}})), "approx") &&
              !flat.contains(Zonotope(vec({0.5, 0.0}), Tensor({{1.0, 0.1}})), "approx"),
          b + ": a flat ellipsoid");
    check(flat.contains(Interval(vec({-1.0, 0.0}), vec({1.0, 0.0})), "approx"),
          b + ": an interval");
}

/// The method, the dimension, a batch and an ellipsoid that needs the SDP are refused; with the
/// checks off the answer is the same.
void checks_and_their_switch() {
    const Ellipsoid E(Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));
    check(test::raises([&] { E.contains(vec({0.0, 0.0}), "sloppy"); }, Error::wrong_value),
          "contains: an unknown method");
    check(E.contains(vec({0.0, 0.0}), "approx").all(),
          "contains: points are exact whatever the method");
    check(test::raises([&] { E.contains(vec({0.0})); }, Error::dimension_mismatch),
          "contains: the points have the dimension of E");
    check(E.contains(Tensor::zeros({2, 2, 2})).all(), "contains: a batch of points (..., n)");
    check(test::raises([&] { E.contains(Zonotope(vec({0.0}), Tensor({{1.0}}))); },
                       Error::dimension_mismatch),
          "contains: the zonotope has the dimension of E");
    check(test::raises([&] { Ellipsoid(Tensor::zeros({2, 2, 2})).contains(vec({0.0, 0.0})); },
                       Error::not_supported),
          "contains: a batch is not supported");
    // an ellipsoid in an ellipsoid: the secular equation decides
    check(E.contains(Ellipsoid(Tensor({{0.25, 0.0}, {0.0, 0.25}}))),
          "contains: an ellipsoid in an ellipsoid");
    check(test::raises([&] { E.contains(vec({0.0, 0.0}), "exact", -1.0); }, Error::wrong_value),
          "contains: the tolerance is nonnegative");
    const bool on = E.contains(Z);
    ChecksScope off(false);
    check(E.contains(Z) == on, "contains: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        contains_known(b);
        contains_property(b);
        approx_is_sufficient(b);
    });
    checks_and_their_switch();
    return test::finish("ellipsoid contains");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
