// test_ellipsoid_volume_programs_property - ellipsoids of extreme volume against random competitors
//
// Random ellipsoids, flat ones among them, points and polytopes. The ellipsoid around a union, a
// cloud or a zonotope holds sampled points of the sets, and no random ellipsoid scaled to just hold
// them (by the secular equation of contains, not by the solver) is smaller; the one inside an
// intersection or a polytope lies in every set, and no random ellipsoid scaled to just fit is
// larger. The competitors are perturbations of the result, near and far.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/private/priv_orEllipsoidOA.m
// CORA: contSet/@ellipsoid/private/priv_andEllipsoidIA.m
// CORA.cpp: coracpp/ellipsoid/volume_programs
// PROPERTY: coracpp/ellipsoid/volume_programs
// PROPERTY: contSet/@ellipsoid/or.m
// PROPERTY: contSet/@ellipsoid/enclose.m
// PROPERTY: contSet/@ellipsoid/convHull_.m
// PROPERTY: contSet/@ellipsoid/and_.m
// PROPERTY: contSet/@ellipsoid/enclosePoints.m
// PROPERTY: contSet/@ellipsoid/private/priv_orEllipsoidOA.m
// PROPERTY: contSet/@ellipsoid/private/priv_andEllipsoidIA.m
// PROPERTY: contSet/@polytope/ellipsoid.m
// PROPERTY: contSet/@capsule/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polytope/polytope.h"
#include "ellipsoid_testing.h"
#include "sets/ellipsoid/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random full-dimensional ellipsoid near E: center and shape moved by the share `far`.
Ellipsoid near(Rng &rng, const Ellipsoid &E, double far) {
    const int64_t n = E.dim();
    const Tensor M = Tensor::eye(n) + test::normal_matrix(rng, n, n, far);
    const Tensor G = E.generators().matmul(M);
    const Tensor q = E.q() + test::normal_matrix(rng, 1, n, far).matmul(E.generators()).squeeze(0);
    const Tensor Q = G.matrix_transpose().matmul(G);
    return {q, (Q + Q.matrix_transpose()) * 0.5};
}

/// E scaled about its center by the squared factor.
Ellipsoid scaled(const Ellipsoid &E, double squared) { return {E.q(), E.Q() * squared}; }

/// Checks that no competitor is better: `fit` scales one so that it is just feasible.
void best(Rng &rng, const Ellipsoid &E, const std::function<Ellipsoid(const Ellipsoid &)> &fit,
          bool least, const std::string &what) {
    const double volume = E.volume().item();
    bool holds = true;
    for (int k = 0; k < 60; ++k) {
        const double other = fit(near(rng, E, k % 2 == 0 ? 0.02 : 0.3)).volume().item();
        holds = holds && (least ? other >= volume * (1.0 - 1e-6) : other <= volume * (1.0 + 1e-6));
    }
    check(holds, what + ": no competitor is better");
}

/// Unions: E holds every ellipsoid of the list, and is the least.
void unions(const std::string &b) {
    Rng rng(31);
    for (const int64_t n : {2, 3, 5}) {
        const Ellipsoid A = test::random_ellipsoid(rng, n);
        const std::vector<Ellipsoid> rest = {test::random_ellipsoid(rng, n),
                                             test::random_ellipsoid(rng, n, 1),
                                             test::random_ellipsoid(rng, n, 0)};
        const Ellipsoid E = A.unite(rest);
        std::vector<Ellipsoid> all = {A};
        all.insert(all.end(), rest.begin(), rest.end());
        for (const Ellipsoid &S : all) {
            check(test::all_inside(E, test::ellipsoid_points(S, rng, 40, true), 1e-9),
                  b + ": the union holds every ellipsoid");
        }
        const auto fit = [&](const Ellipsoid &C) {
            double reach = 0.0;
            for (const Ellipsoid &S : all) {
                reach = std::max(reach, priv_contains_ellipsoid_scaling(C, S));
            }
            return scaled(C, reach);
        };
        best(rng, E, fit, true, b + ": union, n " + std::to_string(n));
        // two of them, by the names of the hull
        check(A.enclose(rest[0]).contains(rest[0], "exact", 1e-9) &&
                  A.convex_hull(rest[0]).contains(A, "exact", 1e-9),
              b + ": enclose and convex_hull");
    }
}

/// The greatest squared factor at which C, scaled about its center, lies in S: by bisection on the
/// scaling of the containment.
double fits(const Ellipsoid &C, const Ellipsoid &S) {
    double low = 0.0, high = 1e3;
    for (int k = 0; k < 60; ++k) {
        const double middle = 0.5 * (low + high);
        (priv_contains_ellipsoid_scaling(S, scaled(C, middle)) <= 1.0 ? low : high) = middle;
    }
    return low;
}

/// Intersections: E lies in every ellipsoid of the list, and is the greatest; flat ones, which make
/// E flat, against their points only.
void intersections(const std::string &b) {
    Rng rng(32);
    for (const int64_t n : {2, 3, 5}) {
        const Ellipsoid A = test::random_ellipsoid(rng, n);
        std::vector<Ellipsoid> all = {A};
        for (int k = 0; k < 2; ++k) {
            const Ellipsoid S = test::random_ellipsoid(rng, n);
            all.emplace_back(A.q() + (S.q() - A.q()) * 0.2, S.Q());
        }
        const Ellipsoid E = A.intersect({all[1], all[2]}, "inner");
        for (const Ellipsoid &S : all) {
            check(test::all_inside(S, test::ellipsoid_points(E, rng, 40, true), 1e-9),
                  b + ": the inner ellipsoid lies in every one");
        }
        const auto fit = [&](const Ellipsoid &C) {
            double factor = 1e3;
            for (const Ellipsoid &S : all) {
                factor = std::min(factor, fits(C, S));
            }
            return scaled(C, factor);
        };
        best(rng, E, fit, false, b + ": intersection, n " + std::to_string(n));
        // a flat ellipsoid through the center of A, also two of them
        const Ellipsoid flat(A.q(), test::random_ellipsoid(rng, n, n - 1).Q());
        const Ellipsoid F = A.intersect({all[1], flat}, "inner");
        const Tensor points = test::ellipsoid_points(F, rng, 40, true);
        check(!F.is_empty() && test::all_inside(A, points, 1e-7) &&
                  test::all_inside(flat, points, 1e-7),
              b + ": with a flat ellipsoid");
        if (n > 2) {
            const Ellipsoid other(A.q(), test::random_ellipsoid(rng, n, n - 1).Q());
            const Tensor line =
                test::ellipsoid_points(flat.intersect(other, "inner"), rng, 40, true);
            check(test::all_inside(other, line, 1e-7) && test::all_inside(flat, line, 1e-7),
                  b + ": two flat ellipsoids");
        }
    }
}

/// Clouds and polytopes: the ellipsoid of least volume around the points and of greatest volume in
/// the polytope of the points.
void clouds(const std::string &b) {
    Rng rng(33);
    for (const int64_t n : {2, 3, 4}) {
        const Tensor P = test::normal_matrix(rng, 3 * n, n);
        const Ellipsoid E = Ellipsoid::enclose_points(P, "min-vol");
        check(test::all_inside(E, P, 1e-9), b + ": every point is inside");
        const auto around = [&](const Ellipsoid &C) {
            const std::vector<double> norms = test::norms_of(C, P);
            const double reach = *std::max_element(norms.begin(), norms.end());
            return scaled(C, reach * reach);
        };
        best(rng, E, around, true, b + ": cloud, n " + std::to_string(n));
        // inside the hull: the support function of E against every facet
        const Polytope hull(P);
        const Ellipsoid inner = hull.ellipsoid("inner");
        const Polytope::Constraints c = hull.constraints();
        const auto within = [&](const Ellipsoid &C) {
            const Tensor spread = c.A.matmul(C.Q()).multiply(c.A).sum(-1).sqrt();
            const Tensor room = c.b - c.A.matmul(C.q().expand_dims(-1)).squeeze(-1);
            const double factor = std::max(0.0, room.divide(spread).min().item());
            return scaled(C, factor * factor);
        };
        check(within(inner).volume().item() >= inner.volume().item() * (1.0 - 1e-9),
              b + ": it lies in every halfspace");
        best(rng, inner, within, false, b + ": polytope, n " + std::to_string(n));
    }
}

/// Capsules: around the balls at the ends, and inside.
void capsules(const std::string &b) {
    Rng rng(34);
    for (int64_t n = 2; n <= 4; ++n) {
        const Capsule C = Capsule::generate_random(rng, n);
        check(C.ellipsoid("outer").contains(C.rand_point(60, "extreme", rng), "exact", 1e-8).all(),
              b + ": the outer ellipsoid holds the capsule");
        check(C.contains(C.ellipsoid("inner").rand_point(60, "extreme", rng), "exact", 1e-8).all(),
              b + ": the inner ellipsoid lies in the capsule");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        unions(b);
        intersections(b);
        clouds(b);
        capsules(b);
    });
    return test::finish("ellipsoid volume programs property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
