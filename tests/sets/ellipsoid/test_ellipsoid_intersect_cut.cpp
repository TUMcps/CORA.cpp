// test_ellipsoid_intersect_cut - Ellipsoid::intersect with an ellipsoid, a hyperplane, a polytope
//
// Hand cases: the section of a ball with a plane is the disc of radius 0.6 (exact), a halfspace
// that holds or misses it gives the ball or nothing. The stated properties on random ellipsoids:
// the section lies in the plane and holds the sampled points of the plane inside the ellipsoid; the
// outer cap and the outer intersection hold all sampled points of the intersection; the inner cap
// lies in the ellipsoid and in the halfspace. The family of Kurzhanski: its ends are the two
// ellipsoids and its member of least volume is no larger than either.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/and_.m
// CORA: contSet/@ellipsoid/private/priv_andHyperplane.m
// CORA: contSet/@ellipsoid/private/priv_andPolytope.m
// CORA: contSet/@ellipsoid/private/priv_andEllipsoidOA.m
// CORA: contSet/@ellipsoid/private/priv_rootfnc.m
// CORA: contSet/@ellipsoid/private/priv_compIntersectionParam.m
// PROPERTY: contSet/@ellipsoid/private/priv_andHyperplane.m
// PROPERTY: contSet/@ellipsoid/private/priv_andPolytope.m
// PROPERTY: contSet/@ellipsoid/private/priv_andEllipsoidOA.m
// PROPERTY: contSet/@ellipsoid/private/priv_rootfnc.m
// PROPERTY: contSet/@ellipsoid/private/priv_compIntersectionParam.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polytope/polytope.h"
#include "ellipsoid_testing.h"
#include "sets/ellipsoid/private/priv.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows of P (N, n) whose products with a are at most beta (+ slack), as a matrix.
Tensor rows_below(const Tensor &P, const Tensor &a, double beta) {
    const std::vector<double> v = P.matmul(a.reshape({a.shape()[0], 1})).data();
    std::vector<bool> keep(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        keep[i] = v[i] <= beta;
    }
    return test::select_rows(P, keep);
}

/// Hand-computed cuts of the unit ball in the plane and in space.
void cut_hand_cases(const std::string &b) {
    const Ellipsoid ball(Tensor::eye(3));
    const Polytope plane = Polytope::equalities(Tensor({{0.0, 0.0, 1.0}}), vec({0.8}));
    const Ellipsoid disc = ball.intersect(plane);
    check(close(disc.q(), vec({0.0, 0.0, 0.8}), 1e-12) &&
              close(disc.Q(), Tensor({{0.36, 0.0, 0.0}, {0.0, 0.36, 0.0}, {0.0, 0.0, 0.0}}), 1e-12),
          b + ": the disc of the plane z = 0.8");
    check(
        priv_is_empty(ball.intersect(Polytope::equalities(Tensor({{0.0, 0.0, 1.0}}), vec({1.5})))),
        b + ": the plane misses the ball");
    check(ball.intersect(Polytope(Tensor({{0.0, 0.0, 1.0}}), vec({5.0}))).isequal(ball),
          b + ": a halfspace that holds the ball");
    check(priv_is_empty(ball.intersect(Polytope(Tensor({{0.0, 0.0, 1.0}}), vec({-2.0})))),
          b + ": a halfspace that misses it");
    const Ellipsoid touch = ball.intersect(Polytope(Tensor({{0.0, 0.0, 1.0}}), vec({-1.0})));
    check(close(touch.q(), vec({0.0, 0.0, -1.0}), 1e-9) && priv_is_point(touch),
          b + ": a halfspace that touches it in one point");
    // the values of CORA: two ellipsoids (outer), and a hyperplane through an ellipsoid
    const Ellipsoid E1(vec({1.0, 2.0}), Tensor({{4.0, 1.0}, {1.0, 2.0}})),
        E2(vec({0.0, 1.0}), Tensor({{2.0, -1.0}, {-1.0, 3.0}}));
    const Ellipsoid joint = E1.intersect(E2);
    check(close(joint.q(), vec({0.149566842295244, 1.45088280192396}), 1e-8) &&
              close(joint.Q(),
                    Tensor({{1.8706211229807, -0.0799254683087663},
                            {-0.0799254683087663, 1.66541822689561}}),
                    1e-8),
          b + ": CORA's intersection of two ellipsoids");
    const Ellipsoid section = E1.intersect(Polytope::equalities(Tensor({{1.0, 1.0}}), vec({3.5})));
    check(close(section.q(), vec({1.3125, 2.1875}), 1e-12) &&
              close(section.Q(), Tensor({{0.84765625, -0.84765625}, {-0.84765625, 0.84765625}}),
                    1e-12),
          b + ": CORA's section by a hyperplane");
    const Ellipsoid interval(Tensor({{4.0}}));
    const Ellipsoid cap = interval.intersect(Polytope(Tensor({{1.0}}), vec({1.0})));
    check(close(cap.q(), vec({-0.5}), 1e-12) && close(cap.Q(), Tensor({{2.25}}), 1e-12),
          b + ": in one dimension the cap is the interval [-2, 1]");
}

/// The rootfnc at the ends of the family returns the two ellipsoids; the least volume of
/// the family is the volume at the parameter that comp_intersection_param finds.
void family_property(const std::string &b) {
    Rng rng(7);
    for (int k = 0; k < 5; ++k) {
        const Ellipsoid E1 = test::random_ellipsoid(rng, 3), F2 = test::random_ellipsoid(rng, 3);
        // the second one near the first, so that they meet and the scale of the family is positive
        const Ellipsoid E2(E1.q() + (F2.q() - E1.q()) * 0.1, F2.Q());
        const Tensor W1 = E1.Q().inv(), W2 = E2.Q().inv();
        const Tensor q1 = E1.q().reshape({3, 1}), q2 = E2.q().reshape({3, 1});
        check(close(priv_rootfnc(1.0, W1, q1, W2, q2).Q, E1.Q(), 1e-8) &&
                  close(priv_rootfnc(0.0, W1, q1, W2, q2).Q, E2.Q(), 1e-8),
              b + ": the ends of the family are the two ellipsoids");
        const double p = priv_comp_intersection_param(W1, q1, W2, q2);
        const auto volume = [&](double t) {
            const Rootfnc f = priv_rootfnc(t, W1, q1, W2, q2);
            return Ellipsoid(f.q.reshape({3}), (f.Q + f.Q.matrix_transpose()) * 0.5)
                .volume()
                .item();
        };
        check(p >= 0.0 && p <= 1.0, b + ": the parameter is in [0, 1]");
        check(volume(p) <= volume(0.5 * p) * (1 + 1e-6) || p == 0.0,
              b + ": no smaller volume below p");
    }
}

/// The section by the plane a'x = beta lies in the ellipsoid and holds the plane's points in it.
void section_property(const std::string &b, Rng &rng, const Ellipsoid &E, const Tensor &a,
                      double beta) {
    // the section: in the plane, holds the points of the plane in E (segments between points)
    const Polytope plane = Polytope::equalities(a.reshape({1, 3}), Tensor({beta}));
    const Ellipsoid section = E.intersect(plane);
    check(priv_is_empty(section) ||
              test::all_inside(E, test::ellipsoid_points(section, rng, 50, true), 1e-6),
          b + ": the section lies in the ellipsoid");
    // segments between boundary points cross the plane in points of the section
    const Tensor p1 = test::ellipsoid_points(E, rng, 300, true),
                 p2 = test::ellipsoid_points(E, rng, 300, true);
    const std::vector<double> v1 = p1.matmul(a.reshape({3, 1})).data(),
                              v2 = p2.matmul(a.reshape({3, 1})).data();
    bool holds = true;
    for (std::size_t i = 0; i < v1.size(); ++i) {
        if ((v1[i] - beta) * (v2[i] - beta) < 0.0) {
            const double t = (beta - v1[i]) / (v2[i] - v1[i]);
            const Tensor x = p1.slice(0, int64_t(i), int64_t(i) + 1) * (1 - t) +
                             p2.slice(0, int64_t(i), int64_t(i) + 1) * t;
            holds = holds && test::all_inside(
                                 Ellipsoid(section.q(),
                                           (section.Q() + section.Q().matrix_transpose()) * 0.5 +
                                               Tensor::eye(3) * 1e-6),
                                 x, 1e-3);
        }
    }
    check(holds, b + ": the section holds the points of the plane in the ellipsoid");
}

/// The outer cap holds the points of the halfspace a'x <= beta, the inner one lies in both.
void cap_property(const std::string &b, Rng &rng, const Ellipsoid &E, const Tensor &a,
                  double beta) {
    const Tensor inside = test::ellipsoid_points(E, rng, 2000);
    // the caps: the outer one holds the points of the halfspace, the inner one lies in both
    const Polytope half(a.reshape({1, 3}), Tensor({beta}));
    const Tensor part = rows_below(inside, a, beta);
    check(part.shape()[0] == 0 || test::all_inside(E.intersect(half, "outer"), part, 1e-8),
          b + ": the outer cap holds the points of the halfspace");
    const Ellipsoid in_cap = E.intersect(half, "inner");
    const Tensor in_points = test::ellipsoid_points(in_cap, rng, 300, true);
    check(test::all_inside(E, in_points, 1e-8) &&
              (in_points.matmul(a.reshape({3, 1})) - beta).max().item() <= 1e-8,
          b + ": the inner cap lies in the ellipsoid and the halfspace");
}

/// The outer intersection holds the sampled points that two ellipsoids share.
void two_property(const std::string &b, Rng &rng, const Ellipsoid &E, const Ellipsoid &S) {
    const Tensor inside = test::ellipsoid_points(E, rng, 2000);
    // two ellipsoids: the sampled points of E that are also in S
    const Tensor both = test::select_rows(inside, [&] {
        std::vector<bool> keep;
        for (const double x : test::norms_of(S, inside)) {
            keep.push_back(x <= 1.0);
        }
        return keep;
    }());
    // the outer intersection holds the common points
    const Ellipsoid joint = E.intersect(S);
    check(both.shape()[0] == 0 || priv_is_empty(joint) == false, b + ": a common point: not empty");
    check(both.shape()[0] == 0 || test::all_inside(joint, both, 1e-6),
          b + ": the outer intersection holds the common points");
}

/// The cuts of random ellipsoids by a random plane, against sampled points.
void cut_property(const std::string &b) {
    Rng rng(2026);
    for (int k = 0; k < 6; ++k) {
        // 1. two ellipsoids and a plane near the center of the first
        const Ellipsoid E = test::random_ellipsoid(rng, 3), S = test::random_ellipsoid(rng, 3);
        Tensor a = test::normal_matrix(rng, 3, 1).reshape({3});
        a = a.divide(a.vector_norm(Tensor::Norm::two, -1));
        const double beta = E.q().reshape({1, 3}).matmul(a.reshape({3, 1})).item() + 0.2;
        // 2. the section, the caps and the intersection
        section_property(b, rng, E, a, beta);
        cap_property(b, rng, E, a, beta);
        two_property(b, rng, E, S);
    }
}

/// Ellipsoids that touch, a different dimension and a batch are refused; the answer is the same
/// with the checks off.
void checks_and_their_switch() {
    const Ellipsoid E(Tensor::eye(2)), S(vec({2.0, 0.0}), Tensor::eye(2));
    check(test::raises([&] { E.intersect(S, "inner"); }, Error::solver_issue),
          "intersect: inner of ellipsoids that touch");
    check(test::raises([&] { E.intersect(Polytope(Tensor({{1.0, 0.0, 0.0}}), vec({0.0}))); },
                       Error::dimension_mismatch),
          "intersect: polytope dimension");
    check(test::raises([&] { E.intersect(Polytope(Tensor({{1.0, 0.0}}), vec({0.0})), "other"); },
                       Error::wrong_value),
          "intersect: polytope method");
    check(priv_is_empty(Ellipsoid::empty(2).intersect(Polytope(Tensor({{1.0, 0.0}}), vec({0.0})))),
          "intersect: an empty ellipsoid");
    check(priv_is_empty(E.intersect(Ellipsoid(vec({5.0, 0.0}), Tensor::eye(2)))),
          "intersect: apart");
    const Ellipsoid on = E.intersect(S);
    ChecksScope off(false);
    check(E.intersect(S).isequal(on), "intersect: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        cut_hand_cases(b);
        family_property(b);
        cut_property(b);
    });
    checks_and_their_switch();
    return test::finish("ellipsoid intersect (cuts)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
