// test_hybrid_automaton_horizon - HybridAutomaton::reach covers the horizon and reads the windows
//
// A clock x1' = 1 from 0, so x1 = t. The step size does not divide the horizon, or a jump enters
// the next location between two steps: the last step is shorter and ends at t_final, for every flow
// (closed form, float steps, parametric, nonlinear on zonotopes and polynomial zonotopes, one's
// own), so that a violation at the end is found. A specification holds outside its time window and
// is checked inside it.
//
// Property: exact states of random runs through a jump lie in the sets of their times, for random
// step sizes

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@location/reach.m
// PROPERTY: hybridDynamics/@location/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/expr.h"
#include "cora/global/options.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using cora::tensor::Expr;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The class of the flow of the clock and the algorithm that runs it.
enum class Clock { closed_form, parametric, nonlinear, polynomial, own };

/// A flow of one's own that takes the steps of alg::Standard.
struct OwnFlow {
    double time_step = 0; ///< the step size, that of the location

    static constexpr const char *name = "own_standard";
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &OwnFlow::time_step, alg::options::time_step));
    }
    alg::Steps<> start(const LinearSys &sys, const ReachProblem<> &problem) const {
        return alg::Standard{.time_step = time_step}.start(sys, problem);
    }
};

/// The halfspace a'x <= b.
Polytope aux_half(const std::vector<double> &a, double b) {
    return Polytope(Tensor::from_data(a, {1, 2}), vec({b}));
}

/// The hyperplane x1 = b.
Polytope aux_plane(double b) {
    return Polytope(Tensor::zeros({0, 2}), Tensor::zeros({0}), Tensor({{1.0, 0.0}}), vec({b}));
}

/// The location x1' = 1, x2' = -x2 with the invariant and the jumps.
Location aux_location(Clock kind, const Polytope &invariant, const std::vector<Transition> &jumps) {
    const Tensor A({{0.0, 0.0}, {0.0, -1.0}});
    if (kind == Clock::nonlinear || kind == Clock::polynomial) {
        const NonlinearSys sys(
            [](const std::vector<Expr> &x) { return std::vector<Expr>{Expr(1.0), -x[1]}; }, 2);
        return Location("clock", invariant, jumps, sys);
    }
    if (kind == Clock::parametric) {
        const Zonotope set = Zonotope::matrix(A, Tensor({{0.0, 0.0}, {0.0, 0.01}}).expand_dims(0));
        return Location("clock", invariant, jumps,
                        LinParamSys(set, Tensor::zeros({2, 1}), vec({1.0, 0.0})));
    }
    return Location("clock", invariant, jumps, LinearSys(A, Tensor::zeros({2, 1})),
                    vec({1.0, 0.0}));
}

/// The options with the step sizes and the flow algorithm of the kind.
alg::HybridStandard aux_alg(Clock kind, const std::vector<double> &dt) {
    alg::HybridStandard a;
    a.time_step = dt;
    a.guard_intersect = alg::ZonoGirard{};
    if (kind == Clock::polynomial) {
        a.flow = {alg::Polynomialization{.taylor_terms = 6, .zonotope_order = 20}};
    } else if (kind == Clock::own) {
        a.flow = {OwnFlow{}};
    }
    return a;
}

/// The problem from x1 in [-0.01, 0.01], x2 in [0.9, 1.1] up to t_final.
HybridReachProblem aux_problem(Clock kind, double t_final) {
    const Zonotope X0(vec({0.0, 1.0}), Tensor({{0.01, 0.0}, {0.0, 0.1}}));
    HybridReachProblem p;
    p.t_final = t_final;
    if (kind == Clock::polynomial) {
        p.initial_poly_set = PolyZonotope(X0);
    } else {
        p.initial_set = X0;
    }
    return p;
}

/// The unsafe set x1 >= b.
Specification aux_beyond(double b) { return Specification::unsafe_set(aux_half({-1.0, 0.0}, -b)); }

/// The automaton of the clock alone.
HybridAutomaton aux_clock(Clock kind) {
    return HybridAutomaton("clock", {aux_location(kind, aux_half({1.0, 0.0}, 1e9), {})});
}

constexpr std::pair<Clock, const char *> kClocks[] = {{Clock::closed_form, "closed form"},
                                                      {Clock::parametric, "parametric"},
                                                      {Clock::nonlinear, "nonlinear"},
                                                      {Clock::polynomial, "polynomial"},
                                                      {Clock::own, "own flow"}};


// The horizon -------------------------------------------------------------------------------------

/// t_final = 1 with steps of 0.3: three of them and one of 0.1; the clock is seen past 0.95 and not
/// past 1.02, so the last step is not a whole one either. A step longer than the horizon is cut.
void the_last_step_ends_at_the_horizon(Clock kind, const std::string &name) {
    const HybridAutomaton HA = aux_clock(kind);
    const HybridReachProblem p = aux_problem(kind, 1.0);
    const HybridReachSet late = HA.reach(p, aux_alg(kind, {0.3}), {{aux_beyond(0.95)}});
    check(!late.verified, name + ": a violation in the rest of the horizon is found");
    const HybridReachSet R = HA.reach(p, aux_alg(kind, {0.3}), {{aux_beyond(1.02)}});
    const ReachSet<Set> &b = R.branches.front();
    check(R.verified && b.completed && b.time_interval.size() == 4 &&
              b.time_interval_times.back()[1] == 1.0 && b.time_point_times.back()[1] == 1.0 &&
              close(b.time_interval_times.back()[0], 0.9, 1e-12),
          name + ": three steps and a shorter one");
    // the last sets: x1 = 1 +- 0.01 and x2 = e^-1 [0.9, 1.1] at the end
    const Interval end = b.time_point.back()->interval();
    check(close(end.inf().data()[0], 0.99, 1e-6) && close(end.sup().data()[0], 1.01, 1e-6) &&
              end.inf().data()[1] <= 0.9 * std::exp(-1.0) + 1e-9 &&
              end.sup().data()[1] >= 1.1 * std::exp(-1.0) - 1e-9,
          name + ": the set at t_final");
    const HybridReachSet one =
        HA.reach(aux_problem(kind, 0.4), aux_alg(kind, {2.5}), {{aux_beyond(0.35)}});
    check(!one.verified && one.branches.front().time_interval.size() == 1 &&
              one.branches.front().time_interval_times[0][1] == 0.4,
          name + ": a step longer than the horizon ends at it");
}

/// The clock switches at x1 = 0.5 to a location with another step size, entered off its grid; every
/// stay there ends at t_final and holds x1 = 1 then.
void a_branch_after_a_jump_reaches_the_horizon(Clock kind, const std::string &name) {
    const Location first =
        aux_location(kind, aux_half({1.0, 0.0}, 0.5),
                     {Transition(aux_plane(0.5), LinearReset(Tensor::eye(2)), 1)});
    const HybridAutomaton HA("two", {first, aux_location(kind, aux_half({1.0, 0.0}, 1e9), {})});
    const HybridReachProblem p = aux_problem(kind, 1.0);
    const alg::HybridStandard a = aux_alg(kind, {0.13, 0.3});
    const HybridReachSet late = HA.reach(p, a, {{aux_beyond(1.005), {1}}});
    check(!late.verified, name + ": the end of a stay after a jump is checked");
    const HybridReachSet R = HA.reach(p, a);
    bool all = R.branches.size() >= 2;
    for (std::size_t i = 1; i < R.branches.size(); ++i) {
        // the times are widened by the uncertain jump; the earliest run ends at t_final
        const ReachSet<Set> &b = R.branches[i];
        const double widen = b.time_point_times.front()[1] - b.time_point_times.front()[0];
        all = all && close(b.time_interval_times.back()[1], 1.0 + widen, 1e-12);
    }
    check(all, name + ": every stay after the jump ends at t_final");
}

/// Exact runs through the jump at random step sizes: the state at a random time up to t_final lies
/// in a set of that time.
void random_runs_are_covered() {
    Rng rng(17);
    const Location first =
        aux_location(Clock::closed_form, aux_half({1.0, 0.0}, 0.5),
                     {Transition(aux_plane(0.5), LinearReset(Tensor::eye(2)), 1)});
    const HybridAutomaton HA(
        "two", {first, aux_location(Clock::closed_form, aux_half({1.0, 0.0}, 1e9), {})});
    int missed = 0;
    for (int trial = 0; trial < 20; ++trial) {
        const std::vector<double> dt = rng.uniform(2, 0.02, 0.6);
        const HybridReachSet R =
            HA.reach(aux_problem(Clock::closed_form, 1.0), aux_alg(Clock::closed_form, dt));
        for (int k = 0; k < 10; ++k) {
            const std::vector<double> u = rng.uniform(3, 0.0, 1.0);
            // the last time first, then random ones
            const double t = k == 0 ? 1.0 : u[0], x1 = 0.02 * u[1] - 0.01 + t,
                         x2 = (0.9 + 0.2 * u[2]) * std::exp(-t);
            const Zonotope x(vec({x1, x2}), Tensor::zeros({0, 2}));
            bool covered = false;
            for (const ReachSet<Set> &b : R.branches) {
                for (std::size_t j = 0; j < b.time_interval.size() && !covered; ++j) {
                    covered = b.time_interval_times[j][0] <= t &&
                              t <= b.time_interval_times[j][1] &&
                              cora::sets::contains(*b.time_interval[j], x, 1e-9);
                }
            }
            missed += covered ? 0 : 1;
        }
    }
    check(missed == 0, "random runs: every state up to t_final is in a set of its time");
}

/// A jump exactly at t_final leaves the start set of the next location, which is checked.
void a_jump_at_the_horizon_is_checked() {
    const LinearReset up(Tensor::eye(2), std::nullopt, vec({0.0, 10.0}));
    const Location first = aux_location(Clock::closed_form, aux_half({1.0, 0.0}, 1.0),
                                        {Transition(aux_plane(1.0), up, 1)});
    const HybridAutomaton HA(
        "end", {first, aux_location(Clock::closed_form, aux_half({1.0, 0.0}, 1e9), {})});
    HybridReachProblem p;
    // a point clock: the time-point set at t = 1 lies on the guard
    p.initial_set = Zonotope(vec({0.0, 1.0}), Tensor({{0.0, 0.1}}));
    p.t_final = 1.0;
    const Specification high = Specification::unsafe_set(aux_half({0.0, -1.0}, -5.0));
    const HybridReachSet R = HA.reach(p, aux_alg(Clock::closed_form, {0.25}), {{high}});
    // the proven reach gives the next location one window of length 0, CORA's none
    bool window = R.branches.size() == 2 &&
                  R.branches[1].time_interval.size() == std::size_t(R.proven ? 1 : 0);
    if (window && R.proven) {
        const TimeRange &t = R.branches[1].time_interval_times[0];
        window = t[0] == 1.0 && t[1] == 1.0;
    }
    check(window && !R.verified, "a jump at t_final: the set after it is checked");
}

/// A parallel automaton runs the same stays: its last step ends at t_final too.
void a_parallel_automaton() {
    const HybridAutomaton H = aux_clock(Clock::closed_form);
    const ParallelHybridAutomaton P("one", {H}, {{InputBind{-1, 0}}});
    const ParallelReachProblem problem{.initial_set =
                                           aux_problem(Clock::closed_form, 1.0).initial_set,
                                       .start_locations = {0},
                                       .t_final = 1.0};
    const HybridReachSet R =
        P.reach(problem, aux_alg(Clock::closed_form, {0.3}), {{aux_beyond(0.95)}});
    check(!R.verified && R.branches.front().time_interval_times.back()[1] == 1.0,
          "parallel: a violation in the rest of the horizon is found");
}


// The time windows --------------------------------------------------------------------------------

/// The unsafe set x1 >= 0.5 is reached at t = 0.49: a window before it holds, one after it does
/// not; an instant at a step is checked on the time-point set there, inside a step on the step. The
/// proven run of the closed form checks the sets over both steps that hold the instant.
void specifications_hold_outside_their_window(Clock kind, const std::string &name) {
    const HybridAutomaton HA = aux_clock(kind);
    const HybridReachProblem p = aux_problem(kind, 1.0);
    const alg::HybridStandard a = aux_alg(kind, {0.25});
    const auto verified = [&](double b, double t0, double t1) {
        return HA.reach(p, a, {{aux_beyond(b).with_time(t0, t1)}}).verified;
    };
    check(verified(0.6, 0.0, 0.4), name + ": a window before the violation");
    check(!verified(0.6, 0.0, 0.7) && !verified(0.6, 0.9, 1.0) && !verified(0.95, 1.0, 1.0),
          name + ": a window that meets the violation");
    check(verified(0.6, 0.5, 0.5) == (kind != Clock::closed_form) && verified(0.8, 0.5, 0.5) &&
              !verified(0.6, 0.55, 0.55) && !verified(0.4, 0.5, 0.5),
          name + ": the window of one instant");
    // the behavior after the horizon is not known
    check(!verified(5.0, 2.0, 3.0) && verified(5.0, 0.5, 3.0),
          name + ": a window outside the horizon is not verified");
}

/// After a jump at an uncertain time the sets hold over widened times: the window of one instant is
/// checked on the steps, not on a time-point set that not all runs share.
void a_window_after_an_uncertain_jump() {
    const Location first =
        aux_location(Clock::closed_form, aux_half({1.0, 0.0}, 0.5),
                     {Transition(aux_plane(0.5), LinearReset(Tensor::eye(2)), 1)});
    const HybridAutomaton HA(
        "two", {first, aux_location(Clock::closed_form, aux_half({1.0, 0.0}, 1e9), {})});
    // from x1 in [-0.2, 0.2] the guard is met at t in [0.3, 0.7]; at t = 1 x1 is up to 1.2
    HybridReachProblem p;
    p.initial_set = Zonotope(vec({0.0, 1.0}), Tensor({{0.2, 0.0}, {0.0, 0.1}}));
    p.t_final = 1.5;
    const alg::HybridStandard a = aux_alg(Clock::closed_form, {0.1});
    for (const double t : {0.8, 0.9, 1.0, 1.1}) {
        const HybridReachSet R = HA.reach(p, a, {{aux_beyond(t + 0.19).with_time(t, t), {1}}});
        check(!R.verified, "an uncertain jump: the latest state at t = " + std::to_string(t));
    }
    check(HA.reach(p, a, {{aux_beyond(1.0).with_time(0.0, 0.3), {1}}}).verified,
          "an uncertain jump: a window before the violation");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    for (const auto &[kind, name] : kClocks) {
        the_last_step_ends_at_the_horizon(kind, name);
        a_branch_after_a_jump_reaches_the_horizon(kind, name);
        specifications_hold_outside_their_window(kind, name);
    }
    random_runs_are_covered();
    a_jump_at_the_horizon_is_checked();
    a_parallel_automaton();
    a_window_after_an_uncertain_jump();
    return test::finish("hybrid automaton horizon");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
