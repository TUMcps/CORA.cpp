// test_location_pin_crossing - a guard crossed at a step, read at the time point there
//
// The two counterexamples to the time-triggered case of CORA's potInt: a guard that is crossed
// twice within the step, the second time exactly at its end, and a guard crossed so slowly that a
// set within 1e-10 of it is far from the crossing in time. Clocks keep the time-point set, with a
// time that is off by rounding only, for linear, parametric and nonlinear flows, with an input set
// and after an uncertain jump.
//
// Property: for random linear flows and guards through the state at a step, every crossing of the
// exact run is in a start set of the next location at its time

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// PROPERTY: hybridDynamics/@location/potInt.m
// PROPERTY: coracpp/location/pin_crossing

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using cora::tensor::Expr;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The hyperplane normal'x = d.
Polytope aux_plane(const std::vector<double> &normal, double d) {
    const auto n = int64_t(normal.size());
    return Polytope(Tensor::zeros({0, n}), Tensor::zeros({0}), Tensor::from_data(normal, {1, n}),
                    vec({d}));
}

/// The halfspace normal'x <= b.
Polytope aux_half(const std::vector<double> &normal, double b) {
    return Polytope(Tensor::from_data(normal, {1, int64_t(normal.size())}), vec({b}));
}

/// The automaton that flows in the first location until the guard, and rests in the second.
HybridAutomaton aux_two(const Flow &flow, const Tensor &c, const Polytope &invariant,
                        const Polytope &guard) {
    const int64_t n = c.numel();
    const Transition jump(guard, LinearReset(Tensor::eye(n)), 1);
    const Location first = std::visit(
        [&](const auto &sys) {
            if constexpr (std::is_same_v<std::decay_t<decltype(sys)>, LinearSys>) {
                return Location("a", invariant, {jump}, sys, c);
            } else {
                return Location("a", invariant, {jump}, sys);
            }
        },
        flow);
    const LinearSys rest(Tensor::zeros({n, n}), Tensor::zeros({n, 1}));
    return HybridAutomaton("two", {first, Location("b", Polytope::inf(n), {}, rest)});
}

/// The options: the step size, the flow and the swap.
alg::HybridStandard aux_alg(double dt, bool swap = true) {
    alg::HybridStandard a;
    a.time_step = {dt};
    a.time_point_swap = swap;
    return a;
}


// The counterexamples -----------------------------------------------------------------------------

/// x1' = x2, x2' = x3, x3' = 0 from (1, -3, 4): x1 = 2 (t - 1/2)(t - 1) leaves x1 >= 0 at t = 1/2
/// with x2 = -1, and is on the guard again at the step t = 1, with x2 = 1.
void a_guard_crossed_twice_in_a_step() {
    const LinearSys flow(Tensor({{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0}}),
                         Tensor::zeros({3, 1}));
    const HybridAutomaton HA = aux_two(flow, vec({0.0, 0.0, 0.0}), aux_half({-1.0, 0.0, 0.0}, 0.0),
                                       aux_plane({1, 0, 0}, 0));
    const HybridReachProblem p{
        .initial_set = Zonotope(vec({1.0, -3.0, 4.0}), Tensor::zeros({0, 3})), .t_final = 3.0};
    const Specification unsafe = Specification::unsafe_set(aux_half({0.0, 1.0, 0.0}, -0.5));
    check(!HA.reach(p, aux_alg(1.0), {{unsafe, {1}}}).verified,
          "crossed twice: the first crossing is not lost");
}

/// x1' = -2.4e-10, x2' = 1 from (1.5e-10, 0): the guard x1 = 0 is crossed at t = 0.625, and the
/// state at the step t = 1 is within 1e-10 of it.
void a_guard_crossed_slowly() {
    const HybridAutomaton HA =
        aux_two(LinearSys(Tensor::zeros({2, 2}), Tensor::zeros({2, 1})), vec({-2.4e-10, 1.0}),
                aux_half({-1.0, 0.0}, 0.0), aux_plane({1, 0}, 0));
    const HybridReachProblem p{.initial_set = Zonotope(vec({1.5e-10, 0.0}), Tensor({{0.0, 1e-3}})),
                               .t_final = 3.0};
    const Specification unsafe = Specification::unsafe_set(aux_half({0.0, 1.0}, 0.7));
    check(!HA.reach(p, aux_alg(1.0), {{unsafe, {1}}}).verified,
          "crossed slowly: the state at the crossing is not lost");
}


// Clocks ------------------------------------------------------------------------------------------

/// x1' = -x1, x2' = rate, with x1 in [0.9, 1.1]: the clock x2 is on the guard x2 = T at the step
/// t = T up to rounding. The jump keeps the time-point set, much closer than the steps around.
void aux_check_clock(const std::string &name, const Flow &flow, const Tensor &c, double dt,
                     double T) {
    const HybridAutomaton HA = aux_two(flow, c, aux_half({0.0, 1.0}, T), aux_plane({0, 1}, T));
    const HybridReachProblem p{.initial_set = Zonotope(vec({1.0, 0.0}), Tensor({{0.1, 0.0}})),
                               .t_final = 1.5 * T};
    const HybridReachSet R = HA.reach(p, aux_alg(dt));
    check(R.branches.size() == 2, name + ": one jump");
    const TimeRange t = R.branches.at(1).time_point_times[0];
    const Interval I = R.branches[1].time_point[0]->interval();
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    check(t[0] <= T && t[1] >= T && t[1] - t[0] < 1e-9, name + ": at t = T up to rounding");
    // the steps on eigen have no bound of their rounding errors
    check(lo[0] <= 0.9 * std::exp(-T) + 1e-14 && hi[0] >= 1.1 * std::exp(-T) - 1e-14 &&
              lo[0] > 0.9 * std::exp(-T) - 1e-3 && hi[0] < 1.1 * std::exp(-T) + 1e-3,
          name + ": the time-point set stands for the crossing");
    // without the option the crossing is that of the steps
    const HybridReachSet all = HA.reach(p, aux_alg(dt, false));
    const TimeRange wide = all.branches.at(1).time_point_times[0];
    check(wide[1] - wide[0] > 0.5 * dt, name + ": the steps around without the option");
}

/// The clocks of the three classes of flow; three steps of 0.1 end past 0.3 by rounding.
void clocks_keep_the_time_point() {
    const Tensor A({{-1.0, 0.0}, {0.0, 0.0}});
    for (const auto &[dt, T] : {std::pair{0.25, 1.0}, {0.1, 0.3}}) {
        const std::string step = ", steps of " + std::to_string(dt);
        aux_check_clock("linear" + step, LinearSys(A, Tensor::zeros({2, 1})), vec({0.0, 1.0}), dt,
                        T);
        aux_check_clock("parametric" + step,
                        LinParamSys(Zonotope::matrix(A, Tensor::zeros({1, 2, 2})),
                                    Tensor::zeros({2, 1}), vec({0.0, 1.0})),
                        vec({0.0, 1.0}), dt, T);
        aux_check_clock(
            "nonlinear" + step,
            NonlinearSys(
                [](const std::vector<Expr> &x) { return std::vector<Expr>{-x[0], Expr(1.0)}; }, 2),
            vec({0.0, 1.0}), dt, T);
    }
}

/// An input set that moves the state as well as the clock runs: it belongs to the speed of the
/// flow, and the jump stays at the time point as the clock itself has no input.
void an_input_set_belongs_to_the_flow() {
    const LinearSys flow(Tensor::zeros({2, 2}), Tensor({{1.0}, {0.0}}));
    const HybridAutomaton HA =
        aux_two(flow, vec({0.0, 1.0}), aux_half({0.0, 1.0}, 1.0), aux_plane({0, 1}, 1));
    const HybridReachProblem p{.initial_set = Zonotope(vec({0.0, 0.0}), Tensor::zeros({0, 2})),
                               .t_final = 1.5,
                               .input_set = {Zonotope(vec({0.0}), Tensor({{1.0}}))}};
    const HybridReachSet R = HA.reach(p, aux_alg(0.25));
    const Interval I = R.branches.at(1).time_point[0]->interval();
    check(I.inf().data()[0] <= -1.0 && I.sup().data()[0] >= 1.0 && I.sup().data()[0] < 1.01,
          "an input set: the states x1(1) in [-1, 1]");
}

/// A location entered at the times [0.4, 0.6] widens the time of a crossing at a step of its own
/// clock, x2 = 0.5 after a stay of 0.5.
void an_uncertain_start_widens_the_time() {
    const LinearSys flow(Tensor::zeros({2, 2}), Tensor::zeros({2, 1}));
    const LinearReset zero(Tensor({{1.0, 0.0}, {0.0, 0.0}}));
    const Location a("a", aux_half({1.0, 0.0}, 0.5), {Transition(aux_plane({1, 0}, 0.5), zero, 1)},
                     flow, vec({1.0, 0.0})),
        b("b", aux_half({0.0, 1.0}, 0.5),
          {Transition(aux_plane({0, 1}, 0.5), LinearReset(Tensor::eye(2)), 2)}, flow,
          vec({0.0, 1.0})),
        c("c", Polytope::inf(2), {}, flow, vec({0.0, 0.0}));
    const HybridAutomaton HA("three", {a, b, c});
    // one enclosure of the first crossing, and a bundle of two
    for (const std::vector<alg::Enclose> &enclose :
         {std::vector{alg::Enclose::box}, {alg::Enclose::box, alg::Enclose::pca}}) {
        alg::HybridStandard options = aux_alg(0.25);
        options.guard_intersect = alg::ZonoGirard{enclose};
        const HybridReachSet R = HA.reach(
            {.initial_set = Zonotope(vec({0.0, 0.0}), Tensor({{0.1, 0.0}})), .t_final = 2.0},
            options);
        bool found = false, bundles = false;
        for (const ReachSet<Set> &branch : R.branches) {
            const TimeRange t = branch.time_point_times.front();
            found = found || (branch.location == 2 && t[0] <= 0.9 && t[1] >= 1.1);
            bundles = bundles || branch.time_point.front().is<ZonoBundle>();
        }
        check(found, "an uncertain start: the jump between 0.9 and 1.1");
        check(bundles == (enclose.size() > 1), "an uncertain start: bundles of two enclosures");
    }
}


// Property ----------------------------------------------------------------------------------------

/// The state of x' = A x + c at the time t from x0.
Tensor aux_state(const Tensor &A, const Tensor &c, const Tensor &x0, double t) {
    const Tensor top = Tensor::concat({A, c.expand_dims(-1)}, -1);
    const Tensor M = Tensor::concat({top, Tensor::zeros({1, 3})}, -2) * t;
    const Tensor x =
        M.expm().matmul(Tensor::concat({x0.expand_dims(-1), Tensor::ones({1, 1})}, -2));
    return x.slice(-2, 0, 2).squeeze(-1);
}

/// Random flows in the plane and a guard through the state at the first step: every sign change of
/// the exact run on a fine grid is in a start set of the second location at its time.
void random_crossings_are_covered() {
    Rng rng(23);
    int crossings = 0, missed = 0;
    for (int trial = 0; trial < 60; ++trial) {
        const Tensor A = Tensor::from_data(rng.uniform(4, -3.0, 3.0), {2, 2}),
                     c = vec(rng.uniform(2, -2.0, 2.0)), x0 = vec(rng.uniform(2, -1.0, 1.0));
        const double dt = 0.5;
        const std::vector<double> n = rng.uniform(2, -1.0, 1.0),
                                  at = aux_state(A, c, x0, dt).data();
        const double gamma = n[0] * at[0] + n[1] * at[1];
        const HybridAutomaton HA =
            aux_two(LinearSys(A, Tensor::zeros({2, 1})), c, Polytope::inf(2), aux_plane(n, gamma));
        const HybridReachSet R = HA.reach(
            {.initial_set = Zonotope(x0, Tensor::zeros({0, 2})), .t_final = 2 * dt}, aux_alg(dt));
        // the side of the guard that the exact run is on
        const auto side = [&](double t) {
            const std::vector<double> x = aux_state(A, c, x0, t).data();
            return n[0] * x[0] + n[1] * x[1] - gamma;
        };
        const int steps = 200;
        for (int k = 0; k < steps; ++k) {
            double lo = 2 * dt * k / steps, hi = 2 * dt * (k + 1) / steps;
            if (side(lo) * side(hi) > 0 || std::abs(side(lo)) + std::abs(side(hi)) < 1e-12) {
                continue;
            }
            // the time of the crossing by bisection
            for (int i = 0; i < 60; ++i) {
                const double mid = 0.5 * (lo + hi);
                (side(lo) * side(mid) <= 0 ? hi : lo) = mid;
            }
            ++crossings;
            const Zonotope x(aux_state(A, c, x0, lo), Tensor::zeros({0, 2}));
            bool covered = false;
            for (const ReachSet<Set> &b : R.branches) {
                const TimeRange &t = b.time_point_times.front();
                covered = covered || (b.location == 1 && t[0] - 1e-9 <= lo && lo <= t[1] + 1e-9 &&
                                      cora::sets::contains(*b.time_point.front(), x, 1e-7));
            }
            missed += covered ? 0 : 1;
        }
    }
    check(crossings >= 60 && missed == 0, "random flows: " + std::to_string(missed) + " of " +
                                              std::to_string(crossings) + " crossings missed");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    a_guard_crossed_twice_in_a_step();
    a_guard_crossed_slowly();
    clocks_keep_the_time_point();
    an_input_set_belongs_to_the_flow();
    an_uncertain_start_widens_the_time();
    random_crossings_are_covered();
    return test::finish("location pin crossing");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
