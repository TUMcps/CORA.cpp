// test_hybrid_automaton_reach_sound - the hybrid reach with proven steps and jumps
//
// HybridAutomaton::reach takes CORALean's proven algorithm on every backend, for a linear and for a
// nonlinear flow, wherever its theorems cover the problem. The
// states of the exact runs of the bouncing ball (all guard intersections and boxes of a cut, both
// flows) and of simulated runs of the room heating with inputs lie in the sets of their times. The
// specifications are checked at an instant and over a step; a final location is not entered; a
// clock jumps at its step. What the theorems do not cover is refused or takes the other steps, and
// sets that are not finite end in an error.

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// PROPERTY: coracpp/hybridAutomaton/reach_sound
// PROPERTY: coracpp/linearSys/lyapunov_weight

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/algorithms/flow.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/message.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/hybrid_automaton/private/priv_sound_reach.h"
#include "hybrid_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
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
// The models --------------------------------------------------------------------------------------

/// The ball of hybrid_testing.h as a nonlinear flow.
HybridAutomaton aux_nonlinear_ball() {
    const HybridAutomaton HA = test::hybrid::ball();
    const Location &loc = HA.locations().front();
    const NonlinearSys sys(
        [](const std::vector<Expr> &x) { return std::vector<Expr>{x[1], Expr(-test::hybrid::kG)}; },
        2);
    return HybridAutomaton("ball", {Location("fall", loc.invariant(), loc.transitions(), sys)});
}

/// The ball from the heights [1, 1.2] at rest.
HybridReachProblem aux_drop(double t_final = 1.5) {
    return {.initial_set = Zonotope(vec({1.1, 0.0}), Tensor({{0.1, 0.0}})), .t_final = t_final};
}

/// The options of the ball: both flows, a step of 0.05.
alg::HybridStandard aux_options(alg::GuardIntersect method = alg::ZonoGirard{},
                                bool nonlinear = false) {
    alg::HybridStandard a;
    a.time_step = {0.05};
    a.flow = {alg::Standard{.zonotope_order = 20}};
    if (nonlinear) {
        a.flow = {alg::Linearization{.taylor_terms = 6,
                                     .zonotope_order = 20,
                                     .tensor_order = 2,
                                     .linear_step = alg::LinearStep::closed_form,
                                     .error_bound = alg::ErrorBound::loop}};
    }
    a.guard_intersect = std::move(method);
    return a;
}

/// A clock x2 with a decaying x1 that is left at x2 = 1.
HybridAutomaton aux_clock(int64_t target = 1) {
    const LinearSys flow(Tensor({{-1.0, 0.0}, {0.0, 0.0}}), Tensor::zeros({2, 1}));
    const Polytope at_one(Tensor::zeros({0, 2}), Tensor::zeros({0}), Tensor({{0.0, 1.0}}),
                          vec({1.0}));
    const Transition ring(at_one, LinearReset(Tensor::eye(2)), target);
    return HybridAutomaton("clock", {Location("run", Polytope(Tensor({{0.0, 1.0}}), vec({1.0})),
                                              {ring}, flow, vec({0.0, 1.0})),
                                     Location("on", Polytope::inf(2), {}, flow, vec({0.0, 1.0}))});
}

/// The initial set of the clock: x1 in [0.9, 1.1].
HybridReachProblem aux_clock_start(double t_final = 1.5) {
    return {.initial_set = Zonotope(vec({1.0, 0.0}), Tensor({{0.1, 0.0}})), .t_final = t_final};
}


// The runs in the sets ----------------------------------------------------------------------------

/// Whether the point lies in every member of the set, up to 1e-9 of the check.
bool aux_inside(const Set &S, const Tensor &p) {
    const std::vector<Zonotope> members = S.is<ZonoBundle>()
                                              ? S.as<ZonoBundle>().zonotopes()
                                              : std::vector<Zonotope>{S.as<Zonotope>()};
    bool inside = true;
    for (const Zonotope &Z : members) {
        // the check runs on the backend of the point
        const Zonotope here(Tensor::like(p, Z.center().data(), Z.center().shape()),
                            Tensor::like(p, Z.generators().data(), Z.generators().shape()));
        inside = inside && contains(here, Zonotope(p, p.zeros_like({0, p.numel()})), 1e-9);
    }
    return inside;
}

/// Whether a set of the location (-1: any) at the time holds the point.
bool aux_covered(const HybridReachSet &R, double t, const Tensor &p, int64_t location = -1) {
    for (const ReachSet<Set> &b : R.branches) {
        for (std::size_t k = 0; k < b.time_interval.size(); ++k) {
            const TimeRange &range = b.time_interval_times[k];
            if ((location < 0 || b.location == location) && range[0] <= t && t <= range[1] &&
                aux_inside(b.time_interval[k], p)) {
                return true;
            }
        }
    }
    return false;
}

/// The exact runs of the ball from random heights are in the sets of the reach on lean.
void ball(const std::string &name, const alg::GuardIntersect &method, bool nonlinear) {
    HybridReachSet R;
    {
        const BackendScope lean("lean");
        const HybridAutomaton HA = nonlinear ? aux_nonlinear_ball() : test::hybrid::ball();
        const alg::HybridStandard a = aux_options(method, nonlinear);
        check(priv_takes_sound(HA.locations(), aux_drop(), a), name + ": the proven steps");
        R = HA.reach(aux_drop(), a);
    }
    check(R.branches.size() >= 3 && R.branches[0].time_interval.front().is<Zonotope>(),
          name + ": two bounces");
    Rng rng(5);
    const double dt = 0.03;
    const int64_t K = 50;
    int missed = 0;
    for (const double h : rng.uniform(8, 1.0, 1.2)) {
        const std::vector<double> x = test::hybrid::ball_run(h, 0.0, dt, K);
        for (int64_t k = 0; k < K; ++k) {
            const Tensor p = vec({x[std::size_t(2 * k)], x[std::size_t(2 * k + 1)]});
            missed += aux_covered(R, double(k) * dt, p) ? 0 : 1;
        }
    }
    check(missed == 0, name + ": " + std::to_string(missed) + " exact states missed");
}

/// The ball with every guard intersection, bundles and boxes of the cut, then as a nonlinear flow.
void balls_are_covered() {
    using alg::Enclose;
    const std::vector<Enclose> two{Enclose::box, Enclose::pca};
    ball("zonoGirard", alg::ZonoGirard{{Enclose::box}}, false);
    ball("zonoGirard, two bases", alg::ZonoGirard{two}, false);
    ball("nondetGuard", alg::NondetGuard{two, alg::CutBox::fm, 3}, false);
    ball("conZonotope", alg::ConZonotopeGuard{two, 5, alg::CutBox::cert, 3}, false);
    ball("conZonotope, both", alg::ConZonotopeGuard{two, 5, alg::CutBox::both, 3}, false);
    ball("nonlinear", alg::ZonoGirard{{Enclose::pca}}, true);
    ball("nonlinear, a bundle", alg::NondetGuard{two, alg::CutBox::both, 3}, true);
}

/// The heated rooms with an uncertain outside temperature: simulated runs with switches, each in
/// the sets of its time and location.
void rooms_are_covered() {
    const auto problem = [] {
        HybridReachProblem p{.initial_set = Zonotope(vec({20.5, 20.5}), Tensor::eye(2) * 0.05),
                             .t_final = 1.0};
        p.input_set = {Zonotope(vec({4.0}), Tensor({{0.05}}))};
        return p;
    };
    // the flow check of an automaton off once
    for (const bool check_flow : {true, false}) {
        HybridReachSet R;
        {
            const BackendScope lean("lean");
            alg::HybridStandard a = aux_options(alg::ZonoGirard{{alg::Enclose::pca}});
            a.time_step = {0.02};
            a.check_flow = check_flow;
            R = test::hybrid::room_heating().reach(problem(), a);
        }
        Rng rng(8);
        const Trajectory s = test::hybrid::room_heating().simulate_random(problem(), 12, rng, 0.03);
        const std::vector<double> x = s.x()->data(), loc = s.locations()->data();
        const std::size_t K = s.t().size();
        int missed = 0, switched = 0;
        for (std::size_t i = 0; i < loc.size(); ++i) {
            const Tensor p = vec({x[2 * i], x[2 * i + 1]});
            missed += loc[i] >= 0 && !aux_covered(R, s.t()[i % K], p, int64_t(loc[i])) ? 1 : 0;
            switched += loc[i] > 0 ? 1 : 0;
        }
        check(switched > 0 && missed == 0, "rooms: " + std::to_string(missed) + " of " +
                                               std::to_string(loc.size()) +
                                               " simulated states missed");
    }
}


// The degenerate cut ------------------------------------------------------------------------------

/// The van der Pol oscillators of the CORALean fixtures 14992 (two, coupled by x5) and 14993 (one),
/// left at the plane n'x = d into a location with the invariant n'x <= d. In the principal axes the
/// cut is a point along the normal, whose two ends cross by an ulp at nearest: no lost branch.
void degenerate_cut_keeps_the_crossing() {
    const BackendScope lean("lean");
    const auto plane = [](const std::vector<double> &n, double d) {
        const Tensor A = vec(n).expand_dims(0);
        const Tensor none = Tensor::zeros({0, int64_t(n.size())});
        return Polytope(none, Tensor::zeros({0}), A, vec({d}));
    };
    const auto below = [](const std::vector<double> &n, double d) {
        return Polytope(vec(n).expand_dims(0), vec({d}));
    };
    alg::HybridStandard a = aux_options(alg::ZonoGirard{{alg::Enclose::pca}}, true);
    a.time_step = {0.02};
    a.flow = {alg::Linearization{.taylor_terms = 3,
                                 .zonotope_order = 10,
                                 .tensor_order = 2,
                                 .linear_step = alg::LinearStep::closed_form,
                                 .error_bound = alg::ErrorBound::loop}};
    // 14993: one oscillator, the velocity halved and shifted by the jump
    const NonlinearSys pol(
        [](const std::vector<Expr> &x) {
            return std::vector<Expr>{x[1], (1.0 - pow(x[0], 2)) * x[1] - x[0]};
        },
        2);
    const HybridAutomaton one("vanDerPol",
                              {Location("before", below({-0.98, -0.73}, -0.55),
                                        {Transition(plane({0.98, 0.73}, 0.55),
                                                    LinearReset(Tensor({{1.0, 0.0}, {0.0, -0.5}}),
                                                                std::nullopt, vec({0.0, 0.25})),
                                                    1)},
                                        pol),
                               Location("after", below({1.0, 0.0}, 9.0), {}, pol)});
    const HybridReachSet R =
        one.reach({.initial_set = Zonotope(vec({1.5, -1.2}), Tensor::eye(2) * 0.010000000000000009),
                   .t_final = 0.08},
                  a);
    check(R.branches.size() == 2, "degenerate cut: the crossing of one oscillator");
    // 14992: two coupled oscillators, two planes one after the other
    const NonlinearSys two(
        [](const std::vector<Expr> &x) {
            return std::vector<Expr>{
                x[1], (1.0 - pow(x[0], 2)) * x[1] + x[4] * (x[2] - x[0]) - x[0], x[3],
                (1.0 - pow(x[2], 2)) * x[3] - x[4] * (x[2] - x[0]) - x[2], Expr(0.0)};
        },
        5);
    // the planes, one after the other
    const std::vector<double> n{0.9808, 0.7286, 0.9808, 0.7286, 0.0};
    const std::vector<double> m{-0.9808, -0.7286, -0.9808, -0.7286, 0.0};
    const LinearReset I(Tensor::eye(5));
    const HybridAutomaton coupled(
        "coupled",
        {Location("first", below(m, -0.9811), {Transition(plane(m, -0.9811), I, 1)}, two),
         Location("second", below(n, 0.9811), {Transition(plane(n, 0.9811), I, 2)}, two),
         Location("third", below({1.0, 0.0, 0.0, 0.0, 0.0}, 1000.0), {}, two)});
    // the start box of the fixture
    Tensor G = vec({0.010000000000000009, 0.010000000000000009, 0.010000000000000009,
                    0.010000000000000009, 0.050000000000000044})
                   .expand_dims(-1)
                   .diag();
    const HybridReachSet C = coupled.reach(
        {.initial_set = Zonotope(vec({1.5, -1.2, 1.5, -1.2, 1.05}), G), .t_final = 0.14}, a);
    std::cout << "  degenerate cut: " << R.branches.size() << " and " << C.branches.size()
              << " branches\n";
    check(C.branches.size() == 3, "degenerate cut: both crossings of the coupled oscillators");
}


// Level sets and polynomial steps -----------------------------------------------------------------

/// Whether the zonotope of a set of some branch at the time t holds the point.
bool aux_poly_covered(const HybridReachSet &R, double t, const Tensor &p) {
    for (const ReachSet<Set> &b : R.branches) {
        for (std::size_t k = 0; k < b.time_interval.size(); ++k) {
            const TimeRange &range = b.time_interval_times[k];
            if (range[0] <= t && t <= range[1] &&
                aux_inside(Set(b.time_interval[k].as<PolyZonotope>().zonotope()), p)) {
                return true;
            }
        }
    }
    return false;
}

/// The Lotka-Volterra system outside and inside of a ring (level sets, the same flow and the
/// identity reset): the solutions of the flow are in the sets of their time, with both steps.
void level_sets_are_covered() {
    const NonlinearSys sys(
        [](const std::vector<Expr> &x) {
            return std::vector<Expr>{3.0 * x[0] - 3.0 * x[0] * x[1], x[0] * x[1] - x[1]};
        },
        2);
    const Expr ring = pow(Expr::var(0) - 1.0, 2) + pow(Expr::var(1) - 1.0, 2) - 0.025921;
    const LinearReset I(Tensor::eye(2));
    const HybridAutomaton HA("ring",
                             {Location("outside", LevelSet(-ring, 2, CompOp::le),
                                       {Transition(LevelSet(-ring, 2, CompOp::eq), I, 1)}, sys),
                              Location("inside", LevelSet(ring, 2, CompOp::le), {}, sys)});
    // the two steps
    const std::vector<alg::FlowAlgorithm> steps{
        alg::Linearization{.taylor_terms = 3,
                           .zonotope_order = 20,
                           .tensor_order = 3,
                           .error_order = 5,
                           .intermediate_order = 20},
        alg::Polynomialization{.taylor_terms = 3, .zonotope_order = 20}};
    for (const alg::FlowAlgorithm &flow : steps) {
        const alg::HybridStandard a{.time_step = {0.02}, .flow = {flow}};
        const Zonotope X0(vec({1.05, 1.155}), Tensor({{0.005, 0.0}}));
        const HybridReachSet R =
            HA.reach({.initial_poly_set = PolyZonotope(X0), .t_final = 0.1}, a);
        check(R.branches.size() == 2, "ring: a jump");
        // float32 data: the proven steps do not read it, the other ones run
        const Zonotope single(X0.center().to(DType::float32), X0.generators().to(DType::float32));
        const LinearReset J(Tensor::eye(2).to(DType::float32));
        const HybridAutomaton coarse(
            "ring32", {Location("outside", LevelSet(-ring, 2, CompOp::le),
                                {Transition(LevelSet(-ring, 2, CompOp::eq), J, 1)}, sys),
                       Location("inside", LevelSet(ring, 2, CompOp::le), {}, sys)});
        std::vector<std::string> told;
        const WarningHandler previous =
            set_warning_handler([&](const Message &m) { told.push_back(m.text); });
        const HybridReachSet other =
            coarse.reach({.initial_poly_set = PolyZonotope(single), .t_final = 0.04}, a);
        set_warning_handler(previous);
        check(!other.branches.empty(), "ring: float32 data runs without the proven steps");
        check(R.proven && !other.proven, "ring: only the float64 run is proven");
        // once per process: the first of the two flows
        check(&flow != &steps.front() || !told.empty(), "ring: the fallback warns");
        // the solutions of the flow from the ends and the middle of the start set, RK4 at 1e-4
        int missed = 0;
        for (const double x0 : {1.045, 1.05, 1.055}) {
            double x = x0, y = 1.155;
            const auto f = [](double u, double v) {
                return std::pair{3.0 * u - 3.0 * u * v, u * v - v};
            };
            for (int k = 1; k <= 1000; ++k) {
                const double h = 1e-4;
                const auto [a1, b1] = f(x, y);
                const auto [a2, b2] = f(x + 0.5 * h * a1, y + 0.5 * h * b1);
                const auto [a3, b3] = f(x + 0.5 * h * a2, y + 0.5 * h * b2);
                const auto [a4, b4] = f(x + h * a3, y + h * b3);
                x += h / 6 * (a1 + 2 * a2 + 2 * a3 + a4);
                y += h / 6 * (b1 + 2 * b2 + 2 * b3 + b4);
                if (k % 50 == 0) {
                    missed += aux_poly_covered(R, double(k) * h, vec({x, y})) ? 0 : 1;
                }
            }
        }
        check(missed == 0, "ring: " + std::to_string(missed) + " simulated states missed");
    }
}


// The clock ---------------------------------------------------------------------------------------

/// The clock jumps at its step; a last step is shorter; a final location is not entered; a jump at
/// the horizon leaves the start set alone.
void clock_jumps_at_its_step() {
    const BackendScope lean("lean");
    const HybridReachSet R = aux_clock().reach(aux_clock_start(1.45), aux_options());
    check(R.branches.size() == 2, "clock: one jump");
    const TimeRange t = R.branches.at(1).time_point_times.front();
    check(t[0] <= 1.0 && 1.0 <= t[1] && t[1] - t[0] < 1e-9, "clock: at its step");
    const std::vector<double> hi = R.branches[1].time_point.front()->interval().sup().data();
    check(hi[0] >= 1.1 * std::exp(-1.0) && hi[0] < 1.1 * std::exp(-1.0) + 1e-6,
          "clock: the set at the time point");
    check(R.branches[1].time_interval_times.back()[1] >= 1.45, "clock: up to the horizon");
    // the target is final
    HybridReachProblem p = aux_clock_start();
    p.final_locations = {1};
    check(aux_clock().reach(p, aux_options()).branches.size() == 1, "clock: a final location");
    // an uncertain start later than the horizon: no window after it
    const HybridAutomaton HA = aux_clock();
    const HybridReachProblem now = aux_clock_start(1.0);
    const alg::HybridStandard a = aux_options();
    SoundHybridReach run(HA.locations(), now, a);
    check(run.visit(1, run.initial_set(), {1.0, 1.1}, {}).result.R.time_interval.size() == 1 &&
              run.visit(1, run.initial_set(), {1.1, 1.2}, {}).result.R.time_interval.empty(),
          "clock: a stay from the horizon on");
}

/// A stay that starts on the guard it came through, with the flow inward, does not go back: a state
/// from x1 = 0 up to x1 = 1 and on, with the guards x1 = 0 and x1 = 1 of the location between.
void no_jump_back_through_the_same_guard() {
    const BackendScope lean("lean");
    const LinearSys flow(Tensor::zeros({2, 2}), Tensor::zeros({2, 1}));
    const auto plane = [](double d) {
        return Polytope(Tensor::zeros({0, 2}), Tensor::zeros({0}), Tensor({{1.0, 0.0}}), vec({d}));
    };
    const LinearReset I(Tensor::eye(2));
    const Tensor c = vec({1.0, 0.0});
    const HybridAutomaton HA(
        "three", {Location("low", Polytope(Tensor({{1.0, 0.0}}), vec({0.0})),
                           {Transition(plane(0), I, 1)}, flow, c),
                  Location("mid", Polytope(Tensor({{1.0, 0.0}, {-1.0, 0.0}}), vec({1.0, 0.0})),
                           {Transition(plane(0), I, 0), Transition(plane(1), I, 2)}, flow, c),
                  Location("high", Polytope(Tensor({{-1.0, 0.0}}), vec({-1.0})),
                           {Transition(plane(1), I, 1)}, flow, c)});
    // an interval of start states, which the time of a crossing is not pinned for, and a point
    for (const double r : {0.1, 0.0}) {
        const HybridReachSet R = HA.reach(
            {.initial_set = Zonotope(vec({-0.5, 0.0}), Tensor({{r, 0.0}})), .t_final = 2.0},
            aux_options());
        check(R.branches.size() == 3 && R.branches[2].location == 2, "one way: two jumps");
    }
}

/// A specification for an instant and one over time are checked on the sets over the steps that
/// hold their times; the analysis ends at a violation, without the jumps.
void specifications() {
    const BackendScope lean("lean");
    const auto below = [](double b, const std::optional<TimeSpan> &time) {
        const Specification s = Specification::safe_set(Polytope(Tensor({{0.0, 1.0}}), vec({b})));
        return time ? s.with_time(time->first, time->second) : s;
    };
    const auto holds = [&](const Specification &s) {
        return aux_clock(0).reach(aux_clock_start(0.95), aux_options(), {{s, {}}});
    };
    // the clock is 0.5 at t = 0.5 and up to 0.55 in the step after it
    check(holds(below(0.56, TimeSpan{0.5, 0.5})).verified, "spec: at the instant");
    check(!holds(below(0.51, TimeSpan{0.5, 0.5})).verified,
          "spec: violated on the step after the instant");
    check(!holds(below(0.51, TimeSpan{0.5, 0.52})).verified, "spec: over a time");
    const HybridReachSet R = holds(below(0.51, std::nullopt));
    check(!R.verified && R.branches.size() == 1 && R.branches[0].time_interval.size() == 11,
          "spec: the analysis ends at the violation");
}


// The choice --------------------------------------------------------------------------------------

/// The refusal of the problem and the options contains the text.
void aux_refused(const std::string &text, const HybridAutomaton &HA, const HybridReachProblem &p,
                 const alg::HybridStandard &a) {
    const std::string why = priv_sound_refusal(HA.locations(), p, a);
    check(why.find(text) != std::string::npos, "refusal '" + text + "', got '" + why + "'");
}

/// What the theorems do not cover, one reason each.
void refusals() {
    const HybridAutomaton HA = aux_clock();
    const HybridReachProblem p = aux_clock_start();
    const alg::HybridStandard a = aux_options();
    check(priv_sound_refusal(HA.locations(), p, a).empty(), "refusal: none for the clock");
    // the problem and the options
    HybridReachProblem poly = p;
    poly.initial_set.reset();
    poly.initial_poly_set = PolyZonotope(*p.initial_set);
    aux_refused("polynomial zonotope", HA, poly, a);
    aux_refused("basis flow", HA, p, aux_options(alg::ZonoGirard{{alg::Enclose::flow}}));
    alg::HybridStandard b = a;
    b.time_point_swap = false;
    aux_refused("time_point_swap", HA, p, b);
    b = a;
    b.flow = {alg::Linearization{.taylor_terms = 4, .zonotope_order = 10}};
    aux_refused("error_bound loop", aux_nonlinear_ball(), aux_drop(), b);
    // the automaton: its regions, resets and flows
    const Location &on = HA.locations()[1];
    const LevelSet ring(Expr::var(0) - 1.0, 2, CompOp::eq);
    const auto one = [&](const Region &invariant, const std::vector<Transition> &trans) {
        return HybridAutomaton("one",
                               {Location("a", invariant, trans, std::get<LinearSys>(on.flow()))});
    };
    const LinearReset I(Tensor::eye(2));
    const Polytope all = Polytope::inf(2);
    aux_refused("an invariant is a level set", one(ring, {}), p, a);
    aux_refused("a guard is a level set", one(all, {Transition(ring, I, 0)}), p, a);
    aux_refused("instant", one(all, {Transition(all, I, 0)}), p, a);
    const Polytope half(Tensor({{0.0, 1.0}}), vec({1.0}));
    aux_refused("a reset is not",
                one(all, {Transition(half, LinearReset(Tensor::eye(2), Tensor::eye(2)), 0)}), p, a);
    aux_refused("different classes",
                HybridAutomaton("two", {on, aux_nonlinear_ball().locations().front()}), p, a);
    // a real power has no theorem but the square root
    const auto flow = [&](double power) {
        const NonlinearSys f(
            [power](const std::vector<Expr> &x) {
                return std::vector<Expr>{Expr(1.0), pow(x[0] + 3.0, power)};
            },
            2);
        return HybridAutomaton("power", {Location("a", all, {}, f)});
    };
    const alg::HybridStandard c = aux_options(alg::ZonoGirard{}, true);
    aux_refused("an operation of a flow", flow(1.5), p, c);
    check(priv_sound_refusal(flow(0.5).locations(), p, c).empty(), "refusal: none for a root");
}

/// The proven reach runs on every backend wherever the theorems cover the problem, else CORA's
/// steps and guard intersections; the result says which.
void the_choice() {
    alg::HybridStandard a = aux_options();
    const HybridAutomaton HA = aux_clock();
    check(priv_takes_sound(HA.locations(), aux_clock_start(), a), "choice: by default");
    const HybridReachSet R = HA.reach(aux_clock_start(), a);
    check(R.proven && R.branches.size() == 2 && aux_covered(R, 1.2, vec({std::exp(-1.2), 1.2})),
          "choice: the proven steps on the default backend");
    a.time_point_swap = false;
    check(!HA.reach(aux_clock_start(), a).proven, "choice: CORA's for what is not covered");
    // on lean
    const BackendScope lean("lean");
    alg::HybridStandard b = aux_options();
    b.time_point_swap = false;
    check(!aux_clock().reach(aux_clock_start(), b).proven, "choice: not covered on lean");
    check(aux_clock().reach(aux_clock_start(), b).branches.size() == 2,
          "choice: the guard intersections on lean");
    // the option of the curvature: the automatic choice is the speed with a constant input
    using alg::Curvature;
    for (const auto &[option, speed] :
         {std::pair{Curvature::automatic, true}, {Curvature::matrix, false}}) {
        const HybridAutomaton clock = aux_clock();
        const HybridReachProblem p = aux_clock_start();
        const alg::HybridStandard c = [&] {
            alg::HybridStandard x = aux_options();
            x.flow = {alg::Standard{.curvature = option}};
            return x;
        }();
        check(SoundHybridReach(clock.locations(), p, c).speed() == speed, "choice: the curvature");
    }
}


// Errors ------------------------------------------------------------------------------------------

/// A state that overflows, a step size without an enclosure and a guard without
/// a plane for ZonoGirard are errors, never sets.
void errors() {
    const BackendScope lean("lean");
    const auto alone = [](double a, double x0, double dt, double t_final) {
        const HybridAutomaton HA(
            "alone", {Location("a", Polytope::inf(1), {},
                               LinearSys(Tensor({{a}}), Tensor::zeros({1, 1})), vec({0.0}))});
        alg::HybridStandard options = aux_options();
        options.time_step = {dt};
        return HA.reach(
            {.initial_set = Zonotope(vec({x0}), Tensor({{0.1 * x0}})), .t_final = t_final},
            options);
    };
    check(test::raises([&] { alone(100.0, 1e300, 0.01, 1.0); }, Error::reach_set_explosion),
          "errors: an overflow");
    // a state that decays below the normal doubles does not end the run
    check(alone(-100.0, 1e-300, 0.01, 1.0).branches[0].time_interval.size() >= 100,
          "errors: none for a subnormal state");
    check(test::raises([&] { alone(1.0, 1.0, 1e9, 1e9); }, Error::reach_set_explosion),
          "errors: a step without an enclosure");
    // a slab has no plane
    const HybridAutomaton HA = aux_clock();
    const Polytope slab(Tensor({{0.0, 1.0}, {0.0, -1.0}}), vec({0.6, -0.5}));
    const HybridAutomaton other("slab",
                                {Location("run", HA.locations()[0].invariant(),
                                          {Transition(slab, LinearReset(Tensor::eye(2)), 0)},
                                          std::get<LinearSys>(HA.locations()[0].flow()))});
    check(
        test::raises([&] { other.reach(aux_clock_start(0.8), aux_options()); }, Error::wrong_value),
        "errors: ZonoGirard without a plane");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    balls_are_covered();
    rooms_are_covered();
    degenerate_cut_keeps_the_crossing();
    level_sets_are_covered();
    clock_jumps_at_its_step();
    no_jump_back_through_the_same_guard();
    specifications();
    refusals();
    the_choice();
    errors();
    return test::finish("hybrid automaton reach sound");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
