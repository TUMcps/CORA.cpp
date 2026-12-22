// test_location_guard_sets_property - the sets of a location against sampled points
//
// On seeded random zonotopes, bundles, polytope guards and level-set guards: taking a set apart and
// putting it together returns its zonotopes, the meeting test never misses a sampled point of the
// set that lies in the region (and a "no" means no sampled point does), the region's point test is
// the host evaluation of its constraints, an empty region holds no sampled point, and the basis and
// the hyperplane of a guard are orthonormal and hold the points of the hyperplane. Regions and
// guards of several parallel rows are read row by row.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// PROPERTY: coracpp/location/guard_sets

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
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
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The polytope { x | A x <= b } in R^2 with three rows: x <= 0.5, y <= 0.7 and x + y >= -1.
Polytope triangle() {
    return Polytope(Tensor::from_data({1, 0, 0, 1, -1, -1}, {3, 2}),
                    Tensor::from_data({0.5, 0.7, 1.0}, {3}));
}

bool in_triangle(const std::vector<double> &p, double slack) {
    return p[0] <= 0.5 + slack && p[1] <= 0.7 + slack && p[0] + p[1] >= -1.0 - slack;
}

/// The level set x^2 + y^2 - 1 <= 0 and the host test of it.
LevelSet disc() {
    const Expr x = Expr::var(0), y = Expr::var(1);
    return LevelSet(x * x + y * y - 1.0, 2, CompOp::le);
}

/// The sampled points of a set as rows of host numbers.
std::vector<std::vector<double>> sample(const Zonotope &S, Rng &rng, int count) {
    const Tensor p = S.rand_point(count, "standard", rng);
    const std::vector<double> all = p.data();
    std::vector<std::vector<double>> out;
    out.reserve(size_t(count));
    for (size_t s = 0; s < size_t(count); ++s) {
        out.push_back({all[2 * s], all[2 * s + 1]});
    }
    return out;
}

/// The zonotope of a random draw, moved to a random place of the plane.
Zonotope place(Rng &rng, double spread) {
    const Zonotope Z = Zonotope::generate_random(rng, 2, std::nullopt, 3);
    return Zonotope(Tensor::from_data(rng.uniform(2, -spread, spread), {2}), Z.generators() * 0.5);
}

/// Taking apart and putting together.
void apart_and_together(Rng &rng) {
    const Zonotope A = place(rng, 1.0), B = place(rng, 1.0);
    const std::vector<Zonotope> one = priv_zonotopes(Set(A));
    check(one.size() == 1 && test::close(one[0].center(), A.center(), 0.0),
          "a zonotope is its own part");
    const std::vector<Zonotope> two = priv_zonotopes(Set(ZonoBundle({A, B})));
    check(two.size() == 2 && test::close(two[1].center(), B.center(), 0.0),
          "a bundle has its zonotopes");
    check(priv_bundle({A}).is<Zonotope>() && priv_bundle({A, B}).is<ZonoBundle>(),
          "one part is the set itself, two are a bundle");
    check(priv_bundle(two).as<ZonoBundle>().zonotopes().size() == 2, "the bundle of the parts");
}

/// The meeting test and the point test against the host evaluation.
void meeting_and_points(Rng &rng) {
    const Region tri = triangle(), circ = disc();
    int yes = 0, no = 0;
    for (int rep = 0; rep < 50; ++rep) {
        const Zonotope Z = place(rng, 2.0);
        const Set S(Z);
        const std::vector<std::vector<double>> points = sample(Z, rng, 40);
        bool in_tri = false, in_disc = false;
        for (const std::vector<double> &p : points) {
            in_tri = in_tri || in_triangle(p, 0.0);
            in_disc = in_disc || p[0] * p[0] + p[1] * p[1] <= 1.0;
        }
        const bool meets_tri = priv_meets(tri, S), meets_disc = priv_meets(circ, S);
        check(meets_tri || !in_tri, "meets: a sampled point in the polytope means yes");
        check(meets_disc || !in_disc, "meets: a sampled point in the disc means yes");
        (meets_tri ? yes : no)++;
        // the point test is the host's, at a random point
        const Tensor q = Tensor::from_data(rng.uniform(2, -1.5, 1.5), {2});
        const std::vector<double> h = q.data();
        check(priv_region_contains(tri, q) == in_triangle(h, 1e-12) ||
                  std::abs(h[0] - 0.5) < 1e-6 || std::abs(h[1] - 0.7) < 1e-6 ||
                  std::abs(h[0] + h[1] + 1.0) < 1e-6,
              "region contains: the polytope's host test");
        check(priv_region_contains(circ, q) == (h[0] * h[0] + h[1] * h[1] <= 1.0 + 1e-6) ||
                  std::abs(h[0] * h[0] + h[1] * h[1] - 1.0) < 1e-6,
              "region contains: the level set's host test");
    }
    check(yes > 3 && no > 3, "meets: both answers occur");
    // a zonotope with a point in the polytope meets it
    for (int rep = 0; rep < 20; ++rep) {
        const Zonotope A = place(rng, 0.3),
                       B(A.center() + Tensor::from_data(rng.uniform(2, -0.1, 0.1), {2}),
                         A.generators());
        const Set bundle(ZonoBundle({A, B}));
        const std::vector<std::vector<double>> points = sample(A, rng, 30);
        bool in = false;
        for (const std::vector<double> &p : points) {
            in = in || in_triangle(p, 0.0);
        }
        check(!in || priv_meets(Region(triangle()), Set(A)),
              "meets: a zonotope with a point inside");
    }
}

/// An empty region holds no sampled point; a nonempty one is not declared empty.
void emptiness(Rng &rng) {
    const Polytope empty(Tensor::from_data({1, 0, -1, 0}, {2, 2}),
                         Tensor::from_data({-1.0, -1.0}, {2})); // x <= -1, x >= 1
    check(priv_region_empty(Region(empty)), "an infeasible polytope is empty");
    check(!priv_region_empty(Region(triangle())), "a triangle is not empty");
    const Expr x = Expr::var(0), y = Expr::var(1);
    const LevelSet none(exp(x) + exp(y) + 1.0, 2, CompOp::le), some = disc();
    check(priv_region_empty(Region(none)), "exp(x) + exp(y) + 1 <= 0 is empty");
    check(!priv_region_empty(Region(some)), "the disc is not empty");
    for (int rep = 0; rep < 20; ++rep) {
        const Tensor q = Tensor::from_data(rng.uniform(2, -3.0, 3.0), {2});
        check(!priv_region_contains(Region(empty), q) && !priv_region_contains(Region(none), q),
              "an empty region holds no point");
    }
}

/// The basis of a direction and the hyperplane of a guard.
void bases_and_hyperplanes(Rng &rng) {
    for (int rep = 0; rep < 10; ++rep) {
        const int64_t n = 2 + rep % 4;
        const Tensor a = Tensor::from_data(rng.normal(size_t(n), 1.0), {n});
        const Tensor B = priv_basis_of(a);
        check(test::close(B.matrix_transpose().matmul(B), Tensor::eye(n), 1e-9),
              "the basis is orthonormal");
        const std::vector<double> col = B.slice(-1, 0, 1).squeeze(-1).data(), av = a.data();
        double norm = 0;
        for (const double v : av) {
            norm += v * v;
        }
        double first = 0;
        for (size_t i = 0; i < av.size(); ++i) {
            first = std::max(first, std::abs(col[i] - av[i] / std::sqrt(norm)));
        }
        check(first < 1e-12, "the first column of the basis is a / |a|");
    }
    // the hyperplane a x = b of a guard: the unit normal and the offset hold the points of it
    for (int rep = 0; rep < 8; ++rep) {
        const std::vector<double> a = rng.normal(2, 1.0);
        const double b = rng.uniform(-1.0, 1.0);
        const Polytope guard(Tensor::zeros({0, 2}), Tensor::zeros({0}),
                             Tensor::from_data(a, {1, 2}), Tensor::from_data({b}, {1}));
        const auto [normal, offset] = priv_hyperplane(guard);
        const std::vector<double> nv = normal.data();
        check(std::abs(nv[0] * nv[0] + nv[1] * nv[1] - 1.0) < 1e-12, "the normal is a unit vector");
        // a point of the hyperplane: x = b a / |a|^2 + t perp
        const double aa = a[0] * a[0] + a[1] * a[1], t = rng.uniform(-2.0, 2.0);
        const std::vector<double> x = {b * a[0] / aa - t * a[1], b * a[1] / aa + t * a[0]};
        check(std::abs(nv[0] * x[0] + nv[1] * x[1] - offset) < 1e-10,
              "the points of the hyperplane have the offset");
    }
}

/// A region x1 <= 2 written with a second, looser row of another length is met by the sets inside:
/// an invariant like it ended the reach at the first step.
void parallel_rows() {
    const Polytope region(Tensor({{10.0, 0.0}, {1.0, 0.0}}), Tensor({20.0, 5.0}));
    const Zonotope in(Tensor({1.25, 0.0}), Tensor({{0.25, 0.0}, {0.0, 0.1}}));
    check(priv_meets(region, Set(in)) && priv_meets(region, Set(ZonoBundle({in, in}))) &&
              priv_meets(region, Set(PolyZonotope(in))),
          "a region of parallel rows meets the sets inside");
    check(!priv_meets(region, Set(in + Tensor({2.0, 0.0}))),
          "a region of parallel rows misses a set beyond the nearer one");
}

/// A guard given by two opposite inequalities has no equality to read a normal from (that crashed):
/// a slab that the constrained zonotopes cut, refused by the method that needs a hyperplane.
void opposite_rows() {
    const LinearSys clock(Tensor::zeros({2, 2}), Tensor::zeros({2, 1}));
    const Tensor c({1.0, 0.0});
    for (const double width : {0.0, 1e-12, 0.05}) {
        const Polytope guard(Tensor({{1.0, 0.0}, {-1.0, 0.0}}), Tensor({0.5 + width, -0.5}));
        const HybridAutomaton HA(
            "slab", {Location("a", Polytope(Tensor({{1.0, 0.0}}), Tensor({0.5 + width})),
                              {Transition(guard, LinearReset(Tensor::eye(2)), 1)}, clock, c),
                     Location("b", Polytope(Tensor({{1.0, 0.0}}), Tensor({1e9})), {}, clock, c)});
        const HybridReachProblem problem{
            .initial_set = Zonotope(Tensor({0.0, 0.0}), Tensor({{0.01, 0.0}, {0.0, 0.1}})),
            .t_final = 1.0};
        alg::HybridStandard a{.time_step = {0.1}};
        for (const alg::Enclose e : {alg::Enclose::box, alg::Enclose::pca, alg::Enclose::flow}) {
            a.guard_intersect = alg::NondetGuard{{e}};
            check(HA.reach(problem, a).branches.size() >= 2, "a slab guard is crossed");
        }
        a.guard_intersect = alg::ZonoGirard{};
        check(test::raises([&] { HA.reach(problem, a); }, Error::wrong_value),
              "ZonoGirard refuses a guard without an equality");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    parallel_rows();
    opposite_rows();
    Rng rng(29);
    apart_and_together(rng);
    meeting_and_points(rng);
    emptiness(rng);
    bases_and_hyperplanes(rng);
    return test::finish("location guard sets property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
