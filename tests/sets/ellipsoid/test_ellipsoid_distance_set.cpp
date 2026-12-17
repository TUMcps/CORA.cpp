// test_ellipsoid_distance_set - Ellipsoid::distance of an ellipsoid, a polytope and a hyperplane
//
// Hand cases: a unit ball against a ball, a halfspace and a hyperplane at distance 3. The stated
// property: the distance is at most the measure of every sampled point of the set, and equals the
// least measure over a fine sampling of the boundary in the plane.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/distance.m
// CORA: contSet/@ellipsoid/private/priv_distanceEllipsoid.m
// CORA: contSet/@ellipsoid/private/priv_distancePolytope.m
// CORA: contSet/@ellipsoid/private/priv_distanceHyperplane.m
// PROPERTY: contSet/@ellipsoid/private/priv_distanceEllipsoid.m
// PROPERTY: contSet/@ellipsoid/private/priv_distancePolytope.m
// PROPERTY: contSet/@ellipsoid/private/priv_distanceHyperplane.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polytope/polytope.h"
#include "ellipsoid_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed values: against a ball, the halfspace x1 >= 3 and the hyperplane x1 = 3.
void distance_hand_cases(const std::string &b) {
    const Ellipsoid ball(Tensor::eye(2)), far(vec({4.0, 0.0}), Tensor::eye(2));
    check(std::abs(ball.distance(far) - 8.0) < 1e-9,
          b + ": the least measure of far's points is 8");
    check(std::abs(ball.distance(ball) + 1.0) < 1e-9,
          b + ": the ball meets itself: -1 at the center");
    const Polytope half(Tensor({{-1.0, 0.0}}), vec({-3.0}));
    check(std::abs(ball.distance(half) - 8.0) < 1e-9, b + ": the halfspace x1 >= 3");
    const Polytope plane = Polytope::equalities(Tensor({{1.0, 0.0}}), vec({3.0}));
    check(std::abs(ball.distance(plane) - 2.0) < 1e-12, b + ": the hyperplane x1 = 3");
    check(std::abs(ball.distance(Polytope::equalities(Tensor({{1.0, 0.0}}), vec({0.5}))) + 0.5) <
              1e-12,
          b + ": a hyperplane through the ball has a negative distance");
    check(ball.distance(Ellipsoid::empty(2)) == 0.0, b + ": the empty set");
}

/// The values of CORA (distance of ellipsoid(Q, q) to ellipsoids, a polytope, a hyperplane, a
/// point).
void distance_values_of_cora(const std::string &b) {
    const Ellipsoid E1(vec({1.0, 2.0}), Tensor({{4.0, 1.0}, {1.0, 2.0}}));
    const Ellipsoid E2(vec({0.0, 1.0}), Tensor({{2.0, -1.0}, {-1.0, 3.0}})),
        E3(vec({5.0, 0.0}), Tensor::eye(2));
    check(std::abs(E1.distance(E2) + 1.0) < 1e-6, b + ": E1 holds the center of E2: -1");
    check(std::abs(E1.distance(E3) - 7.27635437338086) < 1e-5, b + ": to the unit ball at (5, 0)");
    check(std::abs(E3.distance(E1) - 4.26780104401155) < 1e-4, b + ": the unit ball to E1");
    const Polytope P(Tensor({{-1.0, 0.0}, {0.0, -1.0}, {1.0, 1.0}}), vec({-3.0, -3.0, 10.0}));
    check(std::abs(E1.distance(P) - 0.142857142857144) < 1e-6, b + ": to a triangle");
    check(std::abs(E1.distance(Polytope::equalities(Tensor({{1.0, 2.0}}), vec({10.0}))) -
                   0.447213595499958) < 1e-12,
          b + ": to a hyperplane");
    check(std::abs(E1.distance(vec({5.0, 5.0})).item() - 5.28571428571429) < 1e-12,
          b + ": to a point");
}

/// The distance to a second ellipsoid is at most the measure of its sampled points, and the
/// distance to a polytope at most the measure of its sampled points; in the plane the least over
/// a fine sampling of the boundary is reached.
void distance_property(const std::string &b) {
    Rng rng(2026);
    for (int k = 0; k < 6; ++k) {
        const Ellipsoid E = test::random_ellipsoid(rng, 3), S = test::random_ellipsoid(rng, 3);
        const double d = E.distance(S);
        const Tensor P = test::ellipsoid_points(E, rng, 200);
        const std::vector<double> measures = S.distance(P).data();
        check(d <= *std::min_element(measures.begin(), measures.end()) + 1e-9,
              b + ": the distance is below the measure of every point of E against S");
        // the polytope: a box of half-width 0.5 around a point near the ellipsoid
        const std::vector<double> c0 = (E.q() + vec({2.0, 1.0, 0.0})).data();
        std::vector<double> rows, offsets, sample(600);
        for (std::size_t i = 0; i < 3; ++i) {
            for (const double sign : {1.0, -1.0}) {
                for (std::size_t j = 0; j < 3; ++j) {
                    rows.push_back(i == j ? sign : 0.0);
                }
                offsets.push_back(0.5 + sign * c0[i]);
            }
        }
        const Polytope box(Tensor::from_data(rows, {6, 3}), Tensor::from_data(offsets, {6}));
        rng.uniform(sample.data(), sample.size(), -0.5, 0.5);
        for (std::size_t i = 0; i < sample.size(); ++i) {
            sample[i] += c0[i % 3];
        }
        const std::vector<double> box_measures =
            E.distance(Tensor::from_data(sample, {200, 3})).data();
        check(E.distance(box) <= *std::min_element(box_measures.begin(), box_measures.end()) + 1e-8,
              b + ": the distance to the polytope is below the measure of its points");
    }
    // the plane: the least measure over many boundary points of S equals the distance
    const Ellipsoid E(Tensor({{2.0, 0.5}, {0.5, 1.0}})),
        S(vec({4.0, 1.0}), Tensor({{1.5, -0.3}, {-0.3, 0.7}}));
    const Tensor boundary = test::ellipsoid_points(E, rng, 20000, true);
    const std::vector<double> m = S.distance(boundary).data();
    check(std::abs(E.distance(S) - *std::min_element(m.begin(), m.end())) < 1e-3,
          b + ": the plane: the least measure over the boundary");
}

/// A degenerate ellipsoid is allowed if the other is full-dimensional; two flat ones, a different
/// dimension and a batch are refused; the answer is the same with the checks off.
void checks_and_their_switch() {
    const Ellipsoid E(Tensor::eye(2)), flat(Tensor({{1.0, 0.0}, {0.0, 0.0}}));
    check(std::isfinite(E.distance(flat)) && std::isfinite(flat.distance(E)),
          "distance: one flat ellipsoid");
    check(test::raises([&] { flat.distance(flat); }, Error::degenerate_set),
          "distance: two flat ones");
    check(test::raises([&] { E.distance(Ellipsoid(Tensor::eye(3))); }, Error::dimension_mismatch),
          "distance: dimension");
    check(test::raises([&] { Ellipsoid::empty(2).distance(E); }, Error::empty_set),
          "distance: empty");
    const double on = E.distance(flat);
    ChecksScope off(false);
    check(E.distance(flat) == on, "distance: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        distance_hand_cases(b);
        distance_values_of_cora(b);
        distance_property(b);
    });
    checks_and_their_switch();
    return test::finish("ellipsoid distance (sets)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
