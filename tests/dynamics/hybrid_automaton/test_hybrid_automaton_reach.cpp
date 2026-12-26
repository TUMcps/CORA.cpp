// test_hybrid_automaton_reach - HybridAutomaton: construction, and reach on hand-checkable models
//
// A bouncing ball (x' = v, v' = -g, the guard x = 0 with v <= 0, the reset v := -0.75 v) is
// reached with every guard intersection; its jumps happen when the exact solution says, and
// every exact trajectory from random initial points lies, at every sampled time, in a set whose
// time range holds that time (the stated property). A clock that reaches a hyperplane exactly at
// a step jumps with the time-point set; specifications stop the analysis where they fail. The
// ball with a LinParamSys flow (x' = (1 +- 0.001) v) bounces the same way, and so does the ball
// written as a NonlinearSys. A flow of one's own runs in the location like the built-in one, on
// every class of flow; the flows a location cannot take are refused.

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       09-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Niklas Kochdumper, Stefan Liu
// CORA: hybridDynamics/@hybridAutomaton/hybridAutomaton.m
// CORA: hybridDynamics/@hybridAutomaton/reach.m
// CORA: hybridDynamics/@location/reach.m
// CORA: hybridDynamics/@location/potInt.m
// CORA: hybridDynamics/@location/guardIntersect.m
// CORA: hybridDynamics/@location/guardIntersect_zonoGirard.m
// CORA: hybridDynamics/@location/guardIntersect_nondetGuard.m
// CORA: hybridDynamics/@location/guardIntersect_conZonotope.m
// CORA: hybridDynamics/@location/calcBasis.m
// CORA: hybridDynamics/@location/checkFlow.m
// PROPERTY: hybridDynamics/@hybridAutomaton/reach.m
// PROPERTY: hybridDynamics/@location/reach.m
// PROPERTY: hybridDynamics/@location/potInt.m
// PROPERTY: hybridDynamics/@location/guardIntersect.m
// PROPERTY: hybridDynamics/@location/guardIntersect_zonoGirard.m
// PROPERTY: hybridDynamics/@location/guardIntersect_nondetGuard.m
// PROPERTY: hybridDynamics/@location/guardIntersect_conZonotope.m
// PROPERTY: hybridDynamics/@location/calcBasis.m
// PROPERTY: hybridDynamics/@location/checkFlow.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/flow.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/options.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "spec_testing.h"
#include "testing.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using namespace cora::specification;
using test::check;
using test::close;
using test::column;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kG = 9.81, kBounce = 0.75;

/// The flow of the ball: a LinearSys, a LinParamSys, or the same equations as a NonlinearSys.
enum class BallFlow { linear, parametric, nonlinear };

/// The ball on the floor x >= 0: one location, which the bounce enters again; its flow a
/// LinearSys, a LinParamSys whose x' = (1 +- 0.001) v holds the nominal ball, or a NonlinearSys.
HybridAutomaton aux_ball(BallFlow kind = BallFlow::linear) {
    const Polytope floor(Tensor({{-1.0, 0.0}}), vec({0.0}));
    const Polytope guard(Tensor({{0.0, 1.0}}), vec({0.0}), Tensor({{1.0, 0.0}}), vec({0.0}));
    const LinearReset bounce(Tensor({{1.0, 0.0}, {0.0, -kBounce}}));
    const std::vector<Transition> trans{Transition(guard, bounce, 0)};
    const Tensor A({{0.0, 1.0}, {0.0, 0.0}});
    if (kind == BallFlow::nonlinear) {
        const NonlinearSys sys(
            [](const std::vector<Expr> &x) { return std::vector<Expr>{x[1], Expr(-kG)}; }, 2);
        return HybridAutomaton("ball", {Location("fall", floor, trans, sys)});
    }
    if (kind == BallFlow::parametric) {
        const Zonotope set = Zonotope::matrix(A, Tensor({{0.0, 0.001}, {0.0, 0.0}}).expand_dims(0));
        const LinParamSys sys(set, Tensor::zeros({2, 1}), vec({0.0, -kG}));
        return HybridAutomaton("ball", {Location("fall", floor, trans, sys)});
    }
    const Location fall("fall", floor, trans, LinearSys(A, Tensor::zeros({2, 1})), vec({0.0, -kG}));
    return HybridAutomaton("ball", {fall});
}

/// The ball dropped from heights in [1, 1.2] at rest, up to 1.5 s.
HybridReachProblem aux_drop() {
    HybridReachProblem p;
    p.initial_set = Interval(vec({1.0, 0.0}), vec({1.2, 0.0})).zonotope();
    p.t_final = 1.5;
    return p;
}

/// The algorithm of the flow of the ball of `kind`, six Taylor terms and the order 20.
alg::FlowAlgorithm aux_flow(BallFlow kind) {
    if (kind == BallFlow::nonlinear) {
        return alg::Linearization{.taylor_terms = 6, .zonotope_order = 20};
    }
    if (kind == BallFlow::parametric) {
        return alg::LinParamStandard{.taylor_terms = 6, .zonotope_order = 20};
    }
    return alg::Standard{.taylor_terms = 6, .zonotope_order = 20};
}

/// A flow of one's own: the steps of alg::Standard, through a struct the library does not know.
struct MyFlow {
    double time_step = 0; ///< the step size, that of the location
    int taylor_terms = 6; ///< the order of the Taylor series

    static constexpr const char *name = "my_flow";

    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &MyFlow::time_step, alg::options::time_step),
            field("taylor_terms", &MyFlow::taylor_terms, alg::options::taylor_terms));
    }

    alg::Steps<> start(const LinearSys &sys, const ReachProblem<> &problem) const {
        const alg::Standard standard{
            .time_step = time_step, .taylor_terms = taylor_terms, .zonotope_order = 20};
        return standard.start(sys, problem);
    }
};

/// An algorithm with run only: it cannot be a flow, which goes step by step.
struct RunOnly {
    static constexpr const char *name = "run_only";
    static constexpr auto fields() { return std::make_tuple(); }
    ReachSet<> run(const LinearSys &, const ReachProblem<> &) const { return {}; }
};
static_assert(alg::IsFlowAlgorithm<MyFlow> && alg::IsFlowAlgorithm<alg::Standard> &&
              alg::IsFlowAlgorithm<alg::LinParamStandard> && !alg::IsFlowAlgorithm<RunOnly>);

/// How the steps of FrozenFlow end, or what is wrong with them.
enum class Frozen { full, early, no_interval, long_steps, own_type, nan_interval, nan_point };

/// The steps of FrozenFlow: `count` steps of `length`, each the start set itself.
struct FrozenSteps {
    Zonotope start;
    int count;
    double length;
    bool interval;
    Frozen frozen = Frozen::full;

    Zonotope initial() const { return start; }

    std::optional<alg::Step<>> next() {
        if (count-- <= 0) {
            return std::nullopt;
        }
        alg::Step<> step{.time_point = start, .length = length};
        if (interval) {
            step.time_interval = start;
        }
        // the second last step has NaN over it, or at its end
        const Zonotope broken(start.center() * std::numeric_limits<double>::quiet_NaN(),
                              start.generators());
        if (count == 1 && frozen == Frozen::nan_interval) {
            step.time_interval = broken;
        }
        if (count == 1 && frozen == Frozen::nan_point) {
            step.time_point = broken;
        }
        return step;
    }
};

/// A step of a type of one's own: its members are read as the members of a step.
struct OwnStep {
    Zonotope time_point, time_interval;
    double length;
};

/// The steps of a flow with a step of a type of one's own, and a run that ends by itself.
struct OwnSteps {
    Zonotope start;
    int count;
    double length;

    Zonotope initial() const { return start; }

    std::optional<OwnStep> next() {
        if (count-- <= 0) {
            return std::nullopt;
        }
        return OwnStep{start, start, length};
    }

    alg::Ending ending() const { return alg::Ending::completed; }
};

/// A flow of one's own on every class of flow: the start set stays where it is, up to the horizon
/// (full), for three steps (early), without sets over the steps, or with steps of twice the length.
struct FrozenFlow {
    double time_step = 0;         ///< the step size, that of the location
    Frozen frozen = Frozen::full; ///< how the steps end

    static constexpr const char *name = "frozen";

    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &FrozenFlow::time_step, alg::options::time_step));
    }

    template <class Sys>
    alg::Steps<> start(const Sys & /*sys*/, const ReachProblem<> &problem) const {
        const int all = int(std::lround(problem.t_final / time_step));
        if (frozen == Frozen::own_type) {
            return OwnSteps{*problem.initial_set, all, time_step};
        }
        return FrozenSteps{.start = *problem.initial_set,
                           .count = frozen == Frozen::early ? 3 : all,
                           .length = frozen == Frozen::long_steps ? 2 * time_step : time_step,
                           .interval = frozen != Frozen::no_interval,
                           .frozen = frozen};
    }
};

/// The options of the tests: 100 steps per second, the flow of `kind` and the guard method.
alg::HybridStandard aux_alg(alg::GuardIntersect method, BallFlow kind = BallFlow::linear) {
    alg::HybridStandard a;
    a.time_step = {0.01};
    a.flow = {aux_flow(kind)};
    a.guard_intersect = std::move(method);
    return a;
}

/// The exact state at time t from (x, 0): falls, bounces with v := -0.75 v.
std::array<double, 2> aux_exact(double x, double t) {
    double v = 0, now = 0;
    for (;;) {
        // the time to the floor from (x, v): x + v s - g s^2 / 2 = 0
        const double s = (v + std::sqrt(v * v + 2 * kG * x)) / kG;
        if (now + s > t) {
            const double dt = t - now;
            return {x + v * dt - kG * dt * dt / 2, v - kG * dt};
        }
        now += s;
        v = -kBounce * (v - kG * s);
        x = 0;
    }
}

/// Whether some set of R whose time range holds t contains the point (up to tol).
bool aux_covered(const HybridReachSet &R, double t, const Tensor &p) {
    for (const ReachSet<Set> &b : R.branches) {
        for (std::size_t k = 0; k < b.time_interval.size(); ++k) {
            const TimeRange &range = b.time_interval_times[k];
            if (t < range[0] || t > range[1]) {
                continue;
            }
            const Interval box = b.time_interval[k]->interval();
            // the interval first, then the set
            if ((box.inf() - p).max().item() <= 1e-9 && (p - box.sup()).max().item() <= 1e-9 &&
                contains(*b.time_interval[k], Zonotope(p, p.zeros_like({0, 2})), 1e-9)) {
                return true;
            }
        }
    }
    return false;
}

/// The first jump at the hit times sqrt(2 x0 / g) of [1, 1.2], with the speed 0.75 sqrt(2 g x0)
/// up; the exact trajectories of random heights lie in the sets of their times.
void ball(const std::string &name, alg::GuardIntersect method, BallFlow kind = BallFlow::linear) {
    const HybridReachSet R = aux_ball(kind).reach(aux_drop(), aux_alg(std::move(method), kind));
    check(R.verified && R.branches.size() >= 3, name + ": the ball bounces twice by 1.5 s");
    const ReachSet<Set> &second = R.branches[1];
    const double t_lo = std::sqrt(2 * 1.0 / kG), t_hi = std::sqrt(2 * 1.2 / kG);
    check(second.parent == 0 && second.time_point_times[0][0] <= t_lo &&
              second.time_point_times[0][1] >= t_hi && second.time_point_times[0][0] > t_lo - 0.05,
          name + ": the first bounce between the hit times");
    const Interval start = second.time_point[0]->interval();
    const double v_lo = kBounce * std::sqrt(2 * kG * 1.0), v_hi = kBounce * std::sqrt(2 * kG * 1.2);
    check(start.inf().data()[1] <= v_lo + 1e-6 && start.sup().data()[1] >= v_hi - 1e-6 &&
              start.sup().data()[1] < v_hi + 0.5 && std::abs(start.center().data()[0]) < 0.05,
          name + ": the ball leaves the floor upward at the bounced speed");
    // the property: exact trajectories from random heights at random times are covered
    Rng rng(41);
    for (int k = 0; k < 40; ++k) {
        double u[2];
        rng.uniform(u, 2, 0.0, 1.0);
        const double x0 = 1.0 + 0.2 * u[0], t = 1.45 * u[1];
        const std::array<double, 2> s = aux_exact(x0, t);
        check(aux_covered(R, t, vec({s[0], s[1]})), name + ": an exact state is reached");
    }
}

/// The nonlinear ball on polynomial zonotopes (alg "poly"): the sets are polynomial zonotopes, the
/// bounce lies between the hit times, and exact trajectories lie in the intervals of their times.
void ball_poly() {
    alg::HybridStandard a = aux_alg(alg::ZonoGirard{{alg::Enclose::box}});
    a.flow = {alg::Polynomialization{.taylor_terms = 6, .zonotope_order = 20}};
    HybridReachProblem p = aux_drop();
    p.initial_poly_set = PolyZonotope(*p.initial_set);
    p.initial_set.reset();
    const HybridReachSet R = aux_ball(BallFlow::nonlinear).reach(p, a);
    check(R.verified && R.branches.size() >= 3 && R.branches[0].time_interval[0].is<PolyZonotope>(),
          "poly ball: polynomial zonotopes, two bounces by 1.5 s");
    const double t_lo = std::sqrt(2 * 1.0 / kG), t_hi = std::sqrt(2 * 1.2 / kG);
    const TimeRange first = R.branches[1].time_point_times[0];
    check(first[0] <= t_lo && first[1] >= t_hi && first[0] > t_lo - 0.05,
          "poly ball: the first bounce between the hit times");
    // exact trajectories from random heights lie in the intervals of the sets of their times
    Rng rng(43);
    int missed = 0;
    for (int k = 0; k < 40; ++k) {
        double u[2];
        rng.uniform(u, 2, 0.0, 1.0);
        const double t = 1.45 * u[1];
        const std::array<double, 2> exact = aux_exact(1.0 + 0.2 * u[0], t);
        bool covered = false;
        for (const ReachSet<Set> &b : R.branches) {
            for (std::size_t j = 0; j < b.time_interval.size() && !covered; ++j) {
                const Interval box = b.time_interval[j]->interval();
                const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
                covered = t >= b.time_interval_times[j][0] && t <= b.time_interval_times[j][1] &&
                          exact[0] >= lo[0] - 1e-9 && exact[0] <= hi[0] + 1e-9 &&
                          exact[1] >= lo[1] - 1e-9 && exact[1] <= hi[1] + 1e-9;
            }
        }
        missed += covered ? 0 : 1;
    }
    check(missed == 0, "poly ball: exact states lie in the intervals");
    // exactly one initial set, and alg::Polynomialization goes with the polynomial one
    HybridReachProblem both = p;
    both.initial_set = aux_drop().initial_set;
    check(test::raises([&] { aux_ball(BallFlow::nonlinear).reach(both, a); }, Error::wrong_value),
          "poly ball: two initial sets");
    // with alg::Linearization a polynomial start set runs "lin" on it (CORA's reach with alg lin)
    const alg::HybridStandard lin = aux_alg(alg::ZonoGirard{}, BallFlow::nonlinear);
    check(aux_ball(BallFlow::nonlinear).reach(p, lin).branches.size() >= 2,
          "poly ball: a polynomial set runs lin without polynomialization");
    // and alg::Polynomialization needs the polynomial start set
    check(test::raises([&] { aux_ball(BallFlow::nonlinear).reach(aux_drop(), a); },
                       Error::wrong_value),
          "poly ball: polynomialization needs a polynomial set");
}

/// A clock reaches t = 1 exactly at a step: the jump uses the set at t = 1, at that time only.
void time_triggered() {
    const Polytope before(Tensor({{0.0, 1.0}}), vec({1.0}));
    const Polytope at(Tensor::zeros({0, 2}), Tensor::zeros({0}), Tensor({{0.0, 1.0}}), vec({1.0}));
    const LinearSys decay(Tensor({{-1.0, 0.0}, {0.0, 0.0}}), Tensor::zeros({2, 1}));
    const Location first("first", before, {Transition(at, LinearReset(Tensor::eye(2)), 1)}, decay,
                         vec({0.0, 1.0}));
    const Location second("second", Polytope(Tensor({{0.0, -1.0}}), vec({0.0})), {}, decay,
                          vec({0.0, 1.0}));
    const HybridAutomaton HA("clock", {first, second});
    // a flat initial clock: the time-point set at t = 1 lies on the guard
    HybridReachProblem p;
    p.initial_set = Zonotope(vec({1.0, 0.0}), Tensor({{0.1, 0.0}}));
    p.t_final = 1.5;
    const HybridReachSet R = HA.reach(p, aux_alg(alg::ZonoGirard{}));
    check(R.branches.size() == 2 && R.branches[1].location == 1, "clock: one jump");
    const TimeRange jump = R.branches[1].time_point_times[0];
    check(close(jump[0], 1.0, 1e-9) && close(jump[1], 1.0, 1e-9), "clock: at t = 1 exactly");
    const Interval x = R.branches[1].time_point[0]->interval();
    check(close(x.center().data()[0], std::exp(-1.0), 1e-6) && close(x.sup().data()[1], 1.0, 1e-9),
          "clock: the state e^-1 x0 at t = 1");
}

/// A safe set the ball leaves (x <= 1.1) fails at once; a custom predicate that holds is asked
/// on every time-interval set and keeps every branch.
void specifications() {
    const HybridAutomaton HA = aux_ball();
    const alg::HybridStandard a = aux_alg(alg::ZonoGirard{});
    const HybridReachSet low = HA.reach(
        aux_drop(), a, {{Specification::safe_set(test::halfspace(column({1.0, 0.0}), 1.1)), {}}});
    check(!low.verified && low.branches.size() == 1 && low.branches[0].time_interval.size() == 1,
          "specs: a violated safe set stops at the first set");
    // the predicate counts its calls
    int asked = 0;
    const Specification count = Specification::custom([&](const ContSet &) { return ++asked > 0; });
    const HybridReachSet all = HA.reach(aux_drop(), a, {{count, {}}});
    std::size_t sets = 0;
    for (const ReachSet<Set> &b : all.branches) {
        sets += b.time_interval.size();
    }
    check(all.verified && std::size_t(asked) == sets, "specs: a custom check on every set");
}

/// A flow of one's own runs in the location like the built-in one it calls: the same sets. The
/// flows must fit the locations: their number, the class of each, and their step size.
void flows() {
    const HybridAutomaton HA = aux_ball();
    // without the swap of the time points both take the guard intersections of guard_intersect
    alg::HybridStandard theirs = aux_alg(alg::ZonoGirard{});
    theirs.time_point_swap = false;
    const HybridReachSet builtin = HA.reach(aux_drop(), theirs);
    alg::HybridStandard mine = theirs;
    mine.flow = {MyFlow{}};
    const HybridReachSet own = HA.reach(aux_drop(), mine);
    bool same = own.branches.size() == builtin.branches.size();
    for (std::size_t b = 0; same && b < own.branches.size(); ++b) {
        const ReachSet<Set> &o = own.branches[b], &i = builtin.branches[b];
        same = o.time_interval.size() == i.time_interval.size();
        for (std::size_t k = 0; same && k < o.time_interval.size(); ++k) {
            const auto &Zo = o.time_interval[k].as<Zonotope>(),
                       &Zi = i.time_interval[k].as<Zonotope>();
            same = close(Zo.center(), Zi.center(), 1e-12) &&
                   close(Zo.generators(), Zi.generators(), 1e-12);
        }
    }
    check(same && own.branches.size() >= 3, "flows: one's own flow gives the sets of Standard");
    // a flow of another class, one too many, and a step size of its own are refused
    alg::HybridStandard wrong = aux_alg(alg::ZonoGirard{});
    wrong.flow = {alg::Linearization{}};
    check(test::raises([&] { HA.reach(aux_drop(), wrong); }, Error::wrong_value),
          "flows: a flow of another class");
    wrong.flow = {alg::Standard{}, alg::Standard{}};
    check(test::raises([&] { HA.reach(aux_drop(), wrong); }, Error::wrong_value),
          "flows: one per location");
    wrong.flow = {alg::Standard{.time_step = 0.02}};
    check(test::raises([&] { HA.reach(aux_drop(), wrong); }, Error::wrong_value),
          "flows: a step size of its own");
}

/// The defaults of the classes, and a flow of one's own on each class: with no flow given a
/// LinParamSys runs LinParamStandard with ten Taylor terms; a frozen flow keeps its start set up to
/// the horizon, or up to its last step if that comes earlier.
void flows_of_every_class() {
    const HybridAutomaton param = aux_ball(BallFlow::parametric);
    alg::HybridStandard none;
    none.time_step = {0.01};
    alg::HybridStandard ten = none;
    ten.flow = {alg::LinParamStandard{.taylor_terms = 10}};
    const HybridReachSet by_default = param.reach(aux_drop(), none);
    const HybridReachSet given = param.reach(aux_drop(), ten);
    check(by_default.branches.size() == given.branches.size() &&
              close(by_default.branches.back().time_interval.back().as<Zonotope>().center(),
                    given.branches.back().time_interval.back().as<Zonotope>().center(), 0),
          "flows: a LinParamSys runs LinParamStandard with ten Taylor terms by default");
    // the other classes run their defaults too
    check(!aux_ball().reach(aux_drop(), none).branches.empty() &&
              !aux_ball(BallFlow::nonlinear).reach(aux_drop(), none).branches.empty(),
          "flows: a LinearSys and a NonlinearSys run their defaults");
    // the frozen flow on each class: 150 steps of the start set
    for (const BallFlow kind : {BallFlow::linear, BallFlow::parametric, BallFlow::nonlinear}) {
        alg::HybridStandard frozen = none;
        frozen.flow = {FrozenFlow{}};
        const HybridReachSet R = aux_ball(kind).reach(aux_drop(), frozen);
        const ReachSet<Set> &b = R.branches.front();
        check(R.branches.size() == 1 && b.time_interval.size() == 150 &&
                  close(b.time_interval.back().as<Zonotope>().center(), vec({1.1, 0.0}), 1e-12),
              "flows: a frozen flow of one's own stays put");
    }
    // the steps of a type of one's own are those of the frozen flow
    alg::HybridStandard own = none;
    own.flow = {FrozenFlow{.frozen = Frozen::own_type}};
    const HybridReachSet O = aux_ball().reach(aux_drop(), own);
    check(O.branches.size() == 1 && O.branches.front().time_interval.size() == 150 &&
              close(O.branches.front().time_interval.back().as<Zonotope>().center(),
                    vec({1.1, 0.0}), 1e-12),
          "flows: the steps of a type of one's own");
    // steps that end before the horizon end the branch
    alg::HybridStandard early = none;
    early.flow = {FrozenFlow{.frozen = Frozen::early}};
    const HybridReachSet R = aux_ball().reach(aux_drop(), early);
    check(R.branches.size() == 1 && R.branches.front().time_interval.size() == 3 &&
              !R.branches.front().completed && R.verified,
          "flows: the steps of a flow end the branch when they end, which is not completed");
    // a specification that held so far is not verified for the horizon
    const Specification high =
        Specification::unsafe_set(test::halfspace(column({-1.0, 0.0}), -5.0));
    check(!aux_ball().reach(aux_drop(), early, {{high, {}}}).verified &&
              aux_ball().reach(aux_drop(), aux_alg(alg::ZonoGirard{}), {{high, {}}}).verified,
          "flows: a flow that ends before the horizon verifies nothing");
    // also with an unsafe set that the location itself never checks: it lies outside the invariant
    const Specification below =
        Specification::unsafe_set(test::halfspace(column({1.0, 0.0}), -5.0));
    check(!aux_ball().reach(aux_drop(), early, {{below, {}}}).verified,
          "flows: a stopped run is not verified for an unsafe set outside the invariant");
}

/// What a location refuses of a flow: no steps for the class of the system, steps without sets
/// over them or of another length, a bundle (box and pca at the bounce) for a nonlinear, float or
/// own flow, and a step that no Taylor order admits.
void flow_refusals() {
    const HybridAutomaton HA = aux_ball();
    const NonlinearSys sys(
        [](const std::vector<Expr> &x) { return std::vector<Expr>{x[1], Expr(-kG)}; }, 2);
    const ReachProblem<> problem{.initial_set = aux_drop().initial_set, .t_final = 1};
    // called directly, a flow starts from the initial set of the problem
    const LinearSys lin(Tensor({{0.0, 1.0}, {0.0, 0.0}}));
    alg::Steps<> steps = alg::FlowAlgorithm(MyFlow{}).start(lin, problem, 0.1);
    check(close(steps.initial().center(), problem.initial_set->center(), 0) &&
              steps.next().has_value(),
          "flow: the steps of MyFlow, called directly");
    check(test::raises([&] { (void)alg::FlowAlgorithm(MyFlow{}).start(sys, problem, 0.01); },
                       Error::not_supported),
          "flow: no steps of MyFlow for a NonlinearSys");
    // a set with NaN raises: it would leave the invariant and end the branch unnoticed
    for (const Frozen kind : {Frozen::nan_interval, Frozen::nan_point}) {
        alg::HybridStandard broken = aux_alg(alg::ZonoGirard{});
        broken.flow = {FrozenFlow{.frozen = kind}};
        check(test::raises([&] { HA.reach(aux_drop(), broken); }, Error::reach_set_explosion),
              "flow: a set with NaN");
    }
    // the steps of one's own flow that a location cannot take
    alg::HybridStandard a = aux_alg(alg::ZonoGirard{});
    a.flow = {FrozenFlow{.frozen = Frozen::no_interval}};
    check(test::raises([&] { HA.reach(aux_drop(), a); }, Error::not_supported),
          "flow: steps without sets over them");
    a.flow = {FrozenFlow{.frozen = Frozen::long_steps}};
    check(test::raises([&] { HA.reach(aux_drop(), a); }, Error::not_supported),
          "flow: steps of another length");
    // a bundle after the bounce, which three kinds of flow do not start from
    const alg::GuardIntersect bundle = alg::ZonoGirard{{alg::Enclose::box, alg::Enclose::pca}};
    check(test::raises(
              [&] {
                  aux_ball(BallFlow::nonlinear)
                      .reach(aux_drop(), aux_alg(bundle, BallFlow::nonlinear));
              },
              Error::not_supported),
          "flow: a nonlinear flow from a bundle");
    alg::HybridStandard b = aux_alg(bundle);
    b.flow = {MyFlow{}};
    check(test::raises([&] { HA.reach(aux_drop(), b); }, Error::not_supported),
          "flow: one's own flow from a bundle");
}

/// x' = a x (by a LinearSys, or a LinParamSys that holds it) in the half plane x1 <= bound, with a
/// jump at x1 = guard into a last location; the other row of the guard has the offset infinity.
HybridAutomaton aux_scaled(double a, double bound, double guard, bool parametric = false) {
    const double inf = std::numeric_limits<double>::infinity();
    const Tensor A = Tensor::eye(2) * a;
    const auto location = [&](const std::string &name, const std::vector<Transition> &trans) {
        const Polytope inv(Tensor({{1.0, 0.0}, {0.0, 1.0}}), vec({bound, inf}));
        if (parametric) {
            const Tensor spread = Tensor({{1e-3, 0.0}, {0.0, 0.0}}).expand_dims(0);
            return Location(name, inv, trans, LinParamSys(Zonotope::matrix(A, spread)));
        }
        return Location(name, inv, trans, LinearSys(A));
    };
    const Polytope at(Tensor({{0.0, 1.0}}), vec({inf}), Tensor({{1.0, 0.0}}), vec({guard}));
    return HybridAutomaton("scaled",
                           {location("first", {Transition(at, LinearReset(Tensor::eye(2)), 1)}),
                            location("last", {})});
}

/// The reach of steps of the size dt from [0.9, 1.1]^2 up to t_final, not into the last location.
HybridReachSet aux_reach(const HybridAutomaton &HA, double dt, double t_final,
                         const alg::FlowAlgorithm &flow,
                         const std::vector<HybridSpecification> &specs = {}) {
    HybridReachProblem p;
    p.initial_set = Zonotope(vec({1.0, 1.0}), Tensor::eye(2) * 0.1);
    p.t_final = t_final;
    p.final_locations = {1};
    alg::HybridStandard a = aux_alg(alg::ZonoGirard{});
    a.time_step = {dt};
    a.flow = {flow};
    return HA.reach(p, a, specs);
}

/// Sets of a location with NaN or infinite entries, which reach returned (and which seemed to meet
/// the guard x1 = -5): a state that overflows, and a step too large for the enclosure.
void sets_that_are_not_finite_are_refused() {
    const double inf = std::numeric_limits<double>::infinity();
    const auto refused = [&](const std::string &name, double a, double dt,
                             const alg::FlowAlgorithm &flow, bool parametric = false) {
        const HybridAutomaton HA = aux_scaled(a, inf, -5.0, parametric);
        check(test::raises([&] { (void)aux_reach(HA, dt, 10 * dt, flow); },
                           Error::reach_set_explosion, "time_step"),
              "not finite: " + name);
    };
    refused("x' = 800 x, standard", 800, 0.1, alg::Standard{});
    refused("x' = 800 x, wrapping_free", 800, 0.1, alg::WrappingFree{});
    refused("x' = 800 x, a LinParamSys", 800, 0.1, alg::LinParamStandard{.taylor_terms = 10}, true);
    // substeps enclose e^{A time_step} up to ||A|| time_step = 2^16
    refused("x' = -1e5 x, standard", -1e5, 1, alg::Standard{});
    // x1 >= 1e200, which every trajectory of x' = 800 x reaches by t = 0.6: it was verified
    const Polytope far(Tensor({{-1.0, 0.0}}), vec({-1e200}));
    check(!aux_reach(aux_scaled(800, inf, -5.0), 0.1, 1, alg::Standard{},
                     {{Specification::unsafe_set(far)}})
               .verified,
          "not finite: an unsafe set that is reached");
}

/// Offsets of infinity in the invariant and the guard are no entries of a set, and a location that
/// is left ends before the state would overflow (e^800 at t_final).
void infinite_offsets_and_a_left_location_are_not_refused() {
    const alg::FlowAlgorithm flow(alg::Standard{});
    const double inf = std::numeric_limits<double>::infinity();
    const HybridReachSet all = aux_reach(aux_scaled(1, inf, 2.0), 0.1, 1, flow);
    check(all.branches.size() == 1 && all.branches[0].time_interval.size() == 10,
          "infinite offsets");
    const HybridReachSet left = aux_reach(aux_scaled(100, 1e3, -5.0), 0.01, 8, flow);
    check(left.branches.size() == 1 && left.branches[0].time_interval.size() < 20,
          "a location that is left");
}

/// The constructor and reach refuse wrong input; with the checks off reach is the same.
void checks_and_their_switch() {
    const HybridAutomaton HA = aux_ball();
    const LinearSys flow(Tensor::zeros({2, 2}));
    const Polytope inv(Tensor({{1.0, 0.0}}), vec({0.0}));
    // the constructor: at least one location, and targets that exist
    check(test::raises([] { HybridAutomaton("none", {}); }, Error::wrong_input_in_constructor),
          "constructor: no location");
    check(test::raises(
              [&] {
                  HybridAutomaton(
                      "bad", {Location("a", inv, {Transition(inv, LinearReset(Tensor::eye(2)), 3)},
                                       flow)});
              },
              Error::wrong_input_in_constructor),
          "constructor: a target that is no location");
    // the algorithm against the automaton
    const alg::HybridStandard a = aux_alg(alg::ZonoGirard{});
    alg::HybridStandard two = a;
    two.time_step = {0.1, 0.1};
    check(test::raises([&] { HA.reach(aux_drop(), two); }, Error::wrong_value),
          "reach: a step size per location");
    // the options of the guard intersections are checked
    check(test::raises([&] { HA.reach(aux_drop(), aux_alg(alg::ConZonotopeGuard{})); },
                       Error::wrong_value),
          "reach: ConZonotopeGuard needs guard_order");
    check(test::raises(
              [&] { HA.reach(aux_drop(), aux_alg(alg::NondetGuard{{}, alg::CutBox::fm, -1})); },
              Error::wrong_value),
          "reach: NondetGuard fm_passes is not negative");
    const std::size_t on = HA.reach(aux_drop(), a).branches.size();
    ChecksScope off(false);
    check(HA.reach(aux_drop(), a).branches.size() == on, "reach: the same with the checks off");
}

/// An algorithm of one's own that only counts its runs.
struct CountedReach {
    int *runs = nullptr; ///< the count

    static constexpr const char *name = "counted";
    static auto fields() { return std::tuple<>(); }

    HybridReachSet run(const HybridAutomaton & /*HA*/, const HybridReachProblem & /*problem*/,
                       const std::vector<HybridSpecification> & /*specs*/) const {
        ++*runs;
        return {};
    }
};

/// Every refusal of a problem that does not fit the automaton, by the algorithm of the library and
/// by one's own, which the problem reaches unchecked with the checks off.
void every_problem_is_checked() {
    const HybridAutomaton HA = aux_ball();
    const double inf = std::numeric_limits<double>::infinity();
    const alg::HybridStandard a = aux_alg(alg::ZonoGirard{});
    using Reach = HybridReachSet(const HybridAutomaton &, const HybridReachProblem &,
                                 const std::vector<HybridSpecification> &);
    int runs = 0;
    const alg::Algorithm<Reach> own(CountedReach{&runs});
    const Zonotope line(vec({1.0}), Tensor({{0.1}})), drop = *aux_drop().initial_set;
    const Zonotope U(vec({0.0}), Tensor({{0.1}}));
    using Change = std::function<void(HybridReachProblem &)>;
    const std::vector<std::tuple<std::string, Error::Id, Change>> problems = {
        // the initial set
        {"no initial set", Error::wrong_value, [](auto &p) { p.initial_set.reset(); }},
        {"two initial sets", Error::wrong_value,
         [&](auto &p) { p.initial_poly_set = PolyZonotope(drop); }},
        {"a zonotope of another dimension", Error::wrong_value,
         [&](auto &p) { p.initial_set = line; }},
        {"a batch of zonotopes", Error::wrong_value,
         [&](auto &p) { p.initial_set = Zonotope::stack({drop, drop}); }},
        {"a polynomial zonotope of another dimension", Error::wrong_value,
         [&](auto &p) {
             p.initial_set.reset();
             p.initial_poly_set = PolyZonotope(line);
         }},
        {"a negative start location", Error::wrong_value, [](auto &p) { p.start_location = -1; }},
        {"a start location past the last", Error::wrong_value,
         [](auto &p) { p.start_location = 1; }},
        // the horizon, then the inputs
        {"an infinite end", Error::wrong_value, [&](auto &p) { p.t_final = inf; }},
        {"an infinite start", Error::wrong_value, [&](auto &p) { p.t_start = -inf; }},
        {"no end", Error::wrong_value, [](auto &p) { p.t_final = std::nan(""); }},
        {"an end at the start", Error::wrong_value, [](auto &p) { p.t_start = p.t_final; }},
        {"two input sets of one location", Error::wrong_value,
         [&](auto &p) { p.input_set = {U, U}; }},
        {"an input set of another dimension", Error::dimension_mismatch,
         [&](auto &p) { p.input_set = {drop}; }},
        {"a batch of input sets", Error::dimension_mismatch,
         [&](auto &p) { p.input_set = {Zonotope::stack({U, U})}; }}};
    for (const auto &[name, id, change] : problems) {
        HybridReachProblem p = aux_drop();
        change(p);
        check(test::raises([&] { HA.reach(p, a); }, id), "problem: " + name);
        check(test::raises([&] { HA.reach(p, own); }, id), "problem, one's own: " + name);
        ChecksScope off(false);
        HA.reach(p, own);
    }
    check(runs == int(problems.size()), "problem: only the unchecked runs reach one's own");
    // a specification of a location before the first and past the last
    const Specification low = Specification::safe_set(test::halfspace(column({1.0, 0.0}), 5));
    for (const int64_t at : {-1, 1}) {
        check(test::raises([&] { HA.reach(aux_drop(), a, {{low, {0, at}}}); }, Error::wrong_value),
              "problem: a specification of the location " + std::to_string(at));
    }
}

/// The overload by name is the call with the struct of that name, set by set; an unknown name is
/// refused.
void by_name_is_by_type() {
    // 1. the same run by the struct and by the name, on a short horizon before the first bounce
    HybridReachProblem problem = aux_drop();
    problem.t_final = 0.3;
    const HybridAutomaton HA = aux_ball();
    const std::vector<HybridSpecification> no_specs;
    alg::HybridStandard typed;
    typed.time_step = {0.01};
    const HybridReachSet a = HA.reach(problem, typed);
    const HybridReachSet b = HA.reach(problem, "standard", no_specs, {{"time_step", 0.01}});
    // 2. the same sets, step by step
    check(a.branches.size() == b.branches.size() && !a.branches.empty(),
          "by name: the same branches");
    for (std::size_t i = 0; i < a.branches.size() && i < b.branches.size(); ++i) {
        const ReachSet<Set> &x = a.branches[i], &y = b.branches[i];
        check(x.time_interval.size() == y.time_interval.size() && !x.time_interval.empty(),
              "by name: the same steps");
        for (std::size_t k = 0; k < x.time_interval.size() && k < y.time_interval.size(); ++k) {
            const Interval p = x.time_interval[k]->interval(), q = y.time_interval[k]->interval();
            check(test::close(p.inf(), q.inf(), 0.0) && test::close(p.sup(), q.sup(), 0.0),
                  "by name: the same set");
        }
    }
    check(test::raises([&] { (void)HA.reach(problem, "krylov", no_specs); }, Error::wrong_value),
          "by name: an unknown name is refused");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    using alg::Enclose;
    ball("zonoGirard box", alg::ZonoGirard{{Enclose::box}});
    ball("zonoGirard box pca", alg::ZonoGirard{{Enclose::box, Enclose::pca}});
    ball("zonoGirard flow", alg::ZonoGirard{{Enclose::flow}});
    ball("nondetGuard pca", alg::NondetGuard{{Enclose::pca}});
    ball("conZonotope box pca", alg::ConZonotopeGuard{{Enclose::box, Enclose::pca}, 5});
    // the cuts boxed by certificates of linear programs (CORA's ranges), by both, and by one pass
    using alg::CutBox;
    ball("conZonotope cert cut", alg::ConZonotopeGuard{{Enclose::box}, 5, CutBox::cert});
    ball("conZonotope both cut", alg::ConZonotopeGuard{{Enclose::box}, 5, CutBox::both, 3});
    ball("nondetGuard cert cut", alg::NondetGuard{{Enclose::box}, CutBox::cert});
    ball("nondetGuard one pass", alg::NondetGuard{{Enclose::box}, CutBox::fm, 1});
    // a LinParamSys flow: CORA's initReach and post in the location
    ball("LinParamSys zonoGirard box", alg::ZonoGirard{{Enclose::box}}, BallFlow::parametric);
    ball("LinParamSys conZonotope box pca", alg::ConZonotopeGuard{{Enclose::box, Enclose::pca}, 5},
         BallFlow::parametric);
    // a NonlinearSys flow: alg "lin" in the location, the flow evaluated by checkFlow
    ball("NonlinearSys nondetGuard pca", alg::NondetGuard{{Enclose::pca}}, BallFlow::nonlinear);
    ball("NonlinearSys zonoGirard flow", alg::ZonoGirard{{Enclose::flow}}, BallFlow::nonlinear);
    ball_poly();
    by_name_is_by_type();
    time_triggered();
    specifications();
    flows();
    flows_of_every_class();
    flow_refusals();
    sets_that_are_not_finite_are_refused();
    infinite_offsets_and_a_left_location_are_not_refused();
    checks_and_their_switch();
    every_problem_is_checked();
    return test::finish("hybrid_automaton reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
