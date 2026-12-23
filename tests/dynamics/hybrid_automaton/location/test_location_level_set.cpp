// test_location_level_set - a location with level sets: the invariant, potInt and checkFlow
//
// A particle moves right at speed 1 (x' = (1 + u, 0)); the invariant is the unit disc, a guard is
// the unit circle. The reach stops when the sets have left the disc, the circle is hit by the
// sets that cross it, a set moving inward is dropped by the flow check, and a set that reaches the
// guard is enclosed around the circle (guardIntersect_levelSet), and a guard of inequalities is
// refused by the intersection, not by the tightening of the interval.

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@location/potInt.m
// CORA: hybridDynamics/@location/checkFlow.m
// CORA: hybridDynamics/@location/reach.m
// CORA: hybridDynamics/@location/guardIntersect.m
// CORA: hybridDynamics/@location/guardIntersect_levelSet.m
// PROPERTY: hybridDynamics/@location/guardIntersect_levelSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_region.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x^2 + y^2 - 1.
Expr circle() {
    const Expr x = Expr::var(0), y = Expr::var(1);
    return x * x + y * y - 1.0;
}

/// The particle: the unit disc as the invariant and the circle as a guard (or none), with an
/// input u in the speed.
Location particle(bool with_guard, int64_t target = 0) {
    const NonlinearSys sys(
        [](const std::vector<Expr> &, const std::vector<Expr> &u) {
            return std::vector<Expr>{1.0 + u[0], Expr(0.0)};
        },
        2, 1);
    std::vector<Transition> trans;
    if (with_guard) {
        trans.emplace_back(LevelSet(circle(), 2, CompOp::eq), LinearReset(Tensor::eye(2)), target);
    }
    return Location("fly", LevelSet(circle(), 2, CompOp::le), trans, sys);
}

Zonotope box_at(double x, double y) {
    return Zonotope(vec({x, y}), Tensor({{0.05, 0.0}, {0.0, 0.05}}));
}

/// The invariant stops the reach when the sets are out of the disc.
void the_invariant_ends_the_reach(const std::string &b) {
    HybridAutomaton HA("disc", {particle(false)});
    HybridReachProblem p;
    p.initial_set = box_at(-0.5, 0.0);
    p.t_final = 3.0;
    alg::HybridStandard a;
    a.time_step = {0.1};
    const HybridReachSet R = HA.reach(p, a);
    // the box leaves the disc at x = 1 + 0.05 after 1.55 s, so about 16 steps of 30
    const std::size_t steps = R.branches.at(0).time_interval.size();
    check(R.verified && steps >= 15 && steps <= 19,
          b + ": the reach ends at the disc: " + std::to_string(steps));
}

/// The region helpers and the pot_int of a level set guard.
void the_circle_is_hit_by_the_crossing_sets(const std::string &b) {
    const Location loc = particle(true);
    ReachSet<Set> R;
    // the sets at x = -0.5, 0.97 (crossing: it spans 0.92..1.02) and 1.5
    for (const double x : {-0.5, 0.97, 1.5}) {
        R.time_interval.emplace_back(box_at(x, 0.0));
    }
    const GuardHits hits = priv_pot_int(loc, R, {});
    check(hits.transitions.size() == 1 && hits.sets.at(0) == 1, b + ": only the crossing set");
    check(priv_region_contains(loc.invariant(), test::vec({0.0, 0.0})) &&
              !priv_region_contains(loc.invariant(), test::vec({2.0, 0.0})),
          b + ": the invariant contains the center and not a far point");
    check(!priv_region_empty(loc.invariant()), b + ": the disc is not empty");
    check(priv_region_empty(LevelSet::empty(2)), b + ": the empty level set is");
}

/// The flow check keeps a set that may leave through the circle and drops one that moves in or
/// does not meet it.
void the_flow_decides(const std::string &b) {
    const Location loc = particle(true);
    const LevelSet guard(circle(), 2, CompOp::eq);
    const Zonotope U(vec({0.0}), Tensor({{0.1}}));
    // (1, 0) flows out, (-1, 0) flows in, (0.5, 0) is off the circle
    const std::vector<Set> sets{box_at(1.0, 0.0), box_at(-1.0, 0.0), box_at(0.5, 0.0)};
    const std::vector<Set> kept = priv_check_flow(loc, guard, sets, U);
    check(kept.size() == 1 && kept.front()->center().data()[0] > 0,
          b + ": the set moving in and the set inside are dropped");
    // at the top the center flow is tangential but the box has points that move out: the set stays
    check(priv_check_flow(loc, guard, {box_at(0.0, 1.0)}, U).size() == 1,
          b + ": a set that may move out stays");
}

/// The location with the invariant x <= 1, y <= 0, the flow (x' , 0) and no transitions.
Location corner(const std::function<Expr(const std::vector<Expr> &)> &speed) {
    const NonlinearSys sys(
        [speed](const std::vector<Expr> &x) { return std::vector<Expr>{speed(x), Expr(0.0)}; }, 2);
    return Location("corner", Polytope(Tensor({{1.0, 0.0}, {0.0, 1.0}}), vec({1.0, 0.0})), {}, sys);
}

/// A hyperplane guard of a nonlinear flow. The guard is turned by a row of the invariant, not by
/// the center of a set, and a set is left out only where the flow is certified inward.
void the_test_on_a_hyperplane(const std::string &b) {
    const Tensor none = Tensor::zeros({0, 2});
    const Polytope guard(none, Tensor::zeros({0}), Tensor({{1.0, 0.0}}), vec({1.0}));
    const Zonotope U(vec({0.0}), Tensor::zeros({0, 1}));
    // the center (0.9, 0.1) violates y <= 0: the runs from y < 0 still jump at x = 1
    const Set box = Zonotope(vec({0.9, 0.1}), Tensor({{0.1, 0.0}, {0.0, 0.2}}));
    const Location right = corner([](const std::vector<Expr> &) { return Expr(1.0); });
    check(priv_check_flow(right, guard, {box}, U).size() == 1,
          b + ": a set whose center is outside of the invariant is kept");
    const Location left = corner([](const std::vector<Expr> &) { return Expr(-1.0); });
    check(priv_check_flow(left, guard, {box}, U).empty(), b + ": a set moving in is dropped");
    // x' = y <= 0: the run with y = 0 stays on the guard, where the growth is 0
    const Location touching = corner([](const std::vector<Expr> &x) { return x[1]; });
    const Set grazing = Zonotope(vec({1.0, -0.1}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));
    check(priv_check_flow(touching, guard, {grazing}, U).size() == 1,
          b + ": a run tangential to the guard is kept");
}

/// A set that reaches a level set guard is enclosed by a thin set around the circle at x = 1.
void the_enclosure_is_around_the_circle(const std::string &b) {
    const Location fly = particle(true, 1);
    const NonlinearSys sys(
        [](const std::vector<Expr> &, const std::vector<Expr> &u) {
            return std::vector<Expr>{1.0 + u[0], Expr(0.0)};
        },
        2, 1);
    HybridAutomaton HA("disc", {fly, Location("beyond", LevelSet::inf(2), {}, sys)});
    HybridReachProblem p;
    p.initial_set = box_at(-0.5, 0.0);
    p.t_final = 3.0;
    alg::HybridStandard a;
    a.time_step = {0.1};
    const HybridReachSet R = HA.reach(p, a);
    check(R.branches.size() == 2, b + ": the guard is crossed once");
    // the first set after the jump is on the circle, near x = 1, within the start set's interval
    const Interval first = R.branches.at(1).time_point.front()->interval();
    check(first.inf().data()[0] > 0.9 && first.sup().data()[0] < 1.1,
          b + ": the jump set is around x = 1");
}

/// Property: every point of the circle that lies in a random set (a box or a zonotope around a
/// point near the circle) lies in the enclosure of the crossing, and a set that does not meet the
/// circle has no enclosure; the points are those of 2000 angles.
void the_enclosure_holds_the_points_on_the_circle(const std::string &b) {
    Rng rng(41);
    const LevelSet guard(circle(), 2, CompOp::eq);
    int met = 0;
    for (int rep = 0; rep < 30; ++rep) {
        const double angle = rng.uniform(0.0, 6.28), radius = rng.uniform(0.6, 1.4);
        const std::vector<double> g = rng.uniform(4, -0.3, 0.3);
        const Zonotope Z(vec({radius * std::cos(angle), radius * std::sin(angle)}),
                         Tensor({{g[0], g[1]}, {g[2], g[3]}}));
        const std::optional<Set> hit = priv_guard_intersect_level_set({Set(Z)}, guard);
        int inside = 0;
        bool held = true;
        for (int s = 0; s < 2000; ++s) {
            const double a = 6.2831853 * s / 2000.0;
            const Tensor p = vec({std::cos(a), std::sin(a)});
            if (Z.contains(p, "exact", 0.0).all()) {
                ++inside;
                held = held && hit.has_value() && (*hit)->interval().contains(p, 1e-9);
            }
        }
        check(held, b + ": the enclosure holds the circle points of the set");
        // a set with a point on the circle has an enclosure
        check(inside == 0 || hit.has_value(), b + ": a set that meets the circle has an enclosure");
        met += inside > 0;
    }
    check(met > 5 && met < 30, b + ": some sets meet the circle and some do not");
}

/// A guard of inequalities cannot tighten the interval of a set (equalities only): that refusal is
/// caught and the interval stays as it is, so the error is the intersection's own.
void an_inequality_guard_is_refused_by_the_intersection(const std::string &b) {
    const LevelSet disc(circle(), 2, CompOp::le);
    check(test::raises([&] { priv_guard_intersect_level_set({box_at(0.5, 0.0)}, disc); },
                       Error::not_supported, "LevelSet.intersect: "),
          b + ": the intersection refuses an inequality, not the tightening");
}

/// A segment that passes a disk which its box reaches: the split zonotope misses it.
void the_split_zonotope_misses_the_disk() {
    const Expr disk = pow(Expr::var(0), 2) + pow(Expr::var(1), 2) - 0.81;
    const Region G = LevelSet(disk, 2, CompOp::le);
    const PolyZonotope S(Zonotope(vec({1.0, 1.0}), Tensor({{0.5, -0.5}})));
    check(!priv_region_misses(G, S), "split: the box of the segment reaches the disk");
    check(priv_region_misses(G, S, 1), "split: its halves do not");
}

/// The constructors take level sets and check their dimension.
void construction() {
    const LinearReset id(Tensor::eye(2));
    check(test::raises([&] { Transition(LevelSet(Expr::var(0), 1, CompOp::eq), id, 0); },
                       Error::wrong_input_in_constructor),
          "transition: a guard of another dimension");
    const NonlinearSys sys([](const std::vector<Expr> &x) { return std::vector<Expr>{x[0]}; }, 1);
    check(test::raises([&] { Location("l", LevelSet(circle(), 2, CompOp::le), {}, sys); },
                       Error::wrong_input_in_constructor),
          "location: an invariant of another dimension");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_split_zonotope_misses_the_disk();
    test::for_each_backend([](const std::string &b) {
        the_invariant_ends_the_reach(b);
        the_circle_is_hit_by_the_crossing_sets(b);
        the_flow_decides(b);
        the_test_on_a_hyperplane(b);
        the_enclosure_is_around_the_circle(b);
        the_enclosure_holds_the_points_on_the_circle(b);
        an_inequality_guard_is_refused_by_the_intersection(b);
    });
    construction();
    ChecksScope off(false);
    check(particle(true).transitions().size() == 1, "location: valid with the checks off");
    return test::finish("location level set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
