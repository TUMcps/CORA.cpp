// test_lean_hybrid_automaton_reach_sound - the proven hybrid reach against the CORALean oracle
//
// HybridAutomaton::reach on the lean backend is CORALean's HybridAutomaton.reachSoundFloat for
// linear flows (alg::Standard) and ExprAutomaton.reachSoundFloat for nonlinear ones
// (alg::Linearization with the error loop), at nearest: every branch with its location and parent,
// every member of every set and both ends of every time agree bit for bit. The automata have three
// locations with several jumps, bundles and one basis, constant and varying inputs, a clock that is
// pinned to its step, a guard with inequalities, a final location, an uncertain start time and a
// last step that is shorter, a stay that starts on a guard with the flow inward; both curvatures,
// the flow check on and off. The Lyapunov weights go along, as the oracle checks but does not
// search them. The cuts of the constrained zonotopes are boxed by Fourier-Motzkin passes: the
// multipliers of box = cert come from CORA.cpp's own linear programs and are compared in
// test_lean_con_zonotope_interval_cert.

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   30-December-2026
// Reviewed:      ---

// ORACLE: coracpp/hybridAutomaton/reach_sound
// ORACLE: hybridDynamics/@hybridAutomaton/reach.m
// ORACLE: hybridDynamics/@location/reach.m
// ORACLE: hybridDynamics/@location/guardIntersect_polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "../../../examples/cpp/benchmarks/benchmark_rendezvous_model.h"
#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/polytope_guard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/options.h"
#include "cora/global/oracle/hybrid_automaton.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "dynamics/hybrid_automaton/private/priv_sound_reach.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::specification::Specification;
using cora::specification::Stl;
using cora::specification::StlCmp;
using cora::specification::StlExpr;
using cora::specification::StlInterval;
using cora::tensor::Expr;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The comparison ----------------------------------------------------------------------------------

/// What the compared runs contained.
struct Seen {
    std::size_t runs = 0, branches = 0, sets = 0, bundles = 0, weights = 0, late = 0;
};

void aux_print(const Seen &seen) {
    std::cout << "  " << seen.runs << " runs, " << seen.branches << " branches, " << seen.sets
              << " sets (" << seen.bundles << " bundles), " << seen.weights << " weights\n";
}

/// The members of a set.
std::vector<Zonotope> aux_members(const Set &S) {
    return S.is<ZonoBundle>() ? S.as<ZonoBundle>().zonotopes()
                              : std::vector<Zonotope>{S.as<Zonotope>()};
}

/// The weights of the locations and the curvature that the reach takes, as the oracle reads them.
std::pair<std::vector<std::optional<lean::HybridWeight>>, bool>
aux_choices(const HybridAutomaton &HA, const HybridReachProblem &problem,
            const alg::HybridStandard &alg) {
    SoundHybridReach run(HA.locations(), problem, alg);
    std::vector<std::optional<lean::HybridWeight>> out;
    const int64_t n = HA.dim();
    for (std::size_t i = 0; i < HA.locations().size(); ++i) {
        const LyapunovWeight &w = run.weight(int64_t(i));
        out.emplace_back(std::nullopt);
        if (!w.P.empty()) {
            out.back() = {Tensor::from_data(w.P, {n, n}), Tensor::from_data(w.L, {n, n}), w.a,
                          w.growth};
        }
    }
    return {std::move(out), run.speed()};
}

/// A branch of the reach against the oracle's.
void aux_check_branch(const std::string &at, const ReachSet<Set> &mine,
                      const lean::HybridSoundBranch &theirs, Seen &seen) {
    test::oracle::check(at + ".location", mine.location, theirs.location);
    test::oracle::check(at + ".parent", mine.parent, theirs.parent.value_or(-1));
    test::oracle::check(at + ".sets", int64_t(mine.time_interval.size()),
                        int64_t(theirs.sets.size()));
    for (std::size_t k = 0; k < theirs.sets.size() && k < mine.time_interval.size(); ++k) {
        const std::string set = at + ".R[" + std::to_string(k) + "]";
        const std::vector<Zonotope> members = aux_members(mine.time_interval[k]);
        test::check(members.size() == theirs.sets[k].size(), set + ": the same members");
        for (std::size_t i = 0; i < members.size() && i < theirs.sets[k].size(); ++i) {
            const Zonotope &a = members[i], &b = theirs.sets[k][i];
            test::oracle::check(set + ".c", a.center().expand_dims(-1), b.center().expand_dims(-1));
            test::oracle::check(set + ".G", a.generators(), b.generators());
        }
        for (const std::size_t end : {std::size_t(0), std::size_t(1)}) {
            test::oracle::check(set + ".time", mine.time_interval_times[k][end],
                                theirs.times[k][end]);
        }
        seen.bundles += members.size() > 1 ? 1 : 0;
    }
    seen.sets += theirs.sets.size();
    // a start time with two ends
    const TimeRange &start = mine.time_point_times.front();
    seen.late += start[0] < start[1] ? 1 : 0;
}

/// The reach of the automaton against the oracle's, branch by branch; returns the branches.
std::size_t aux_compare(const std::string &name, const HybridAutomaton &HA,
                        const HybridReachProblem &problem, const alg::HybridStandard &alg,
                        Seen &seen) {
    test::check(priv_sound_refusal(HA.locations(), problem, alg).empty(),
                name + ": the theorem covers it");
    const HybridReachSet mine = HA.reach(problem, alg);
    const auto [weights, speed] = aux_choices(HA, problem, alg);
    const std::vector<lean::HybridSoundBranch> theirs =
        lean::HybridAutomaton::reach_sound(HA, problem, alg, weights, speed);
    test::oracle::check(name + " branches", int64_t(mine.branches.size()), int64_t(theirs.size()));
    for (std::size_t b = 0; b < theirs.size() && b < mine.branches.size(); ++b) {
        aux_check_branch(name + " branch " + std::to_string(b), mine.branches[b], theirs[b], seen);
    }
    ++seen.runs;
    seen.branches += theirs.size();
    for (const auto &w : weights) {
        seen.weights += w ? 1 : 0;
    }
    return theirs.size();
}


// The automata ------------------------------------------------------------------------------------

/// The proven steps, the default.
alg::Standard aux_steps(int order) { return {.zonotope_order = order}; }

Tensor aux_vec(const std::vector<double> &v) { return Tensor::from_data(v, {int64_t(v.size())}); }

/// The rows A x <= b and Ae x = be in the plane.
Polytope aux_region(const std::vector<double> &A, const std::vector<double> &b,
                    const std::vector<double> &Ae = {}, const std::vector<double> &be = {}) {
    const auto rows = [](const std::vector<double> &M) {
        return M.empty() ? Tensor::zeros({0, 2}) : Tensor::from_data(M, {int64_t(M.size() / 2), 2});
    };
    const auto offsets = [](const std::vector<double> &v) {
        return v.empty() ? Tensor::zeros({0}) : aux_vec(v);
    };
    return {rows(A), offsets(b), rows(Ae), offsets(be)};
}

/// The reset x -> W x + w.
LinearReset aux_reset(const Tensor &W, const std::vector<double> &w) {
    return LinearReset(W, std::nullopt, aux_vec(w));
}

/// Three locations: 0 drifts along x1 and is left through x1 = 2 (or the guard given) to 1 and
/// through x2 = 1.2 to 2; 1 is left through x2 = 3.5 to 2, which runs to the horizon.
HybridAutomaton aux_linear(test::oracle::Random &rnd, const std::optional<Polytope> &first) {
    const Tensor I = Tensor::eye(2), B = Tensor::from_data({1.0, 0.5, 0.0, 1.0}, {2, 2});
    const auto flow = [&] { return LinearSys(rnd.matrix(2, 2) * 0.1 - I * 0.1, B); };
    const Transition right(first ? *first : aux_region({}, {}, {1, 0}, {2.0}),
                           aux_reset(I * 0.9, {0.1, 0.0}), 1);
    const Transition up(aux_region({}, {}, {0, 1}, {1.2}), aux_reset(I, {0.0, -0.5}), 2);
    const Transition top(aux_region({}, {}, {0, 1}, {3.5}),
                         aux_reset(rnd.matrix(2, 2) * 0.5 + I, {0.0, 0.0}), 2);
    return HybridAutomaton(
        "linear",
        {Location("l0", aux_region({1, 0}, {2.3}), {right, up}, flow(), aux_vec({1.1, 0.7})),
         Location("l1", aux_region({0, 1}, {3.75}), {top}, flow(), aux_vec({0.1, 1.6})),
         Location("l2", Polytope::inf(2), {}, flow(), aux_vec({0.2, 0.2}))});
}

/// A clock x2' = 1 that leaves location 0 at x2 = 1 exactly, a step of 1/8, and a damped x1; the
/// location 1 is left through the plane x1 = 0.5, at an uncertain time, back to 0 with x2 = 0.
HybridAutomaton aux_clock() {
    const Tensor A = Tensor::from_data({-0.5, 0.0, 0.0, 0.0}, {2, 2});
    const LinearSys flow(A, Tensor::zeros({2, 1}));
    const Transition ring(aux_region({}, {}, {0, 1}, {1.0}), aux_reset(Tensor::eye(2), {0.5, 0.0}),
                          1);
    const Transition low(aux_region({}, {}, {1, 0}, {0.75}),
                         aux_reset(Tensor::from_data({1.0, 0.0, 0.0, 0.0}, {2, 2}), {0.0, 0.0}), 0);
    return HybridAutomaton(
        "clock",
        {Location("run", aux_region({0, 1}, {1.0}), {ring}, flow, aux_vec({0.0, 1.0})),
         Location("fall", aux_region({-1, 0}, {-0.75}), {low}, flow, aux_vec({0.0, 1.0}))});
}

/// A drift along x1 through three locations with the planes x1 = 0 and x1 = 1, which each side has
/// a transition for: a stay starts on the plane that it came through, with the flow inward.
HybridAutomaton aux_gap() {
    const Tensor A = Tensor::from_data({0.0, 0.1, -0.1, 0.0}, {2, 2}), I = Tensor::eye(2);
    const auto through = [&](double d, int64_t target) {
        return Transition(aux_region({}, {}, {1, 0}, {d}), aux_reset(I, {0.0, 0.0}), target);
    };
    const LinearSys flow(A, Tensor::zeros({2, 1}));
    return HybridAutomaton(
        "gap",
        {Location("low", aux_region({1, 0}, {0.0}), {through(0, 1)}, flow, aux_vec({1, 0})),
         Location("mid", aux_region({1, 0, -1, 0}, {1.0, 0.0}), {through(0, 0), through(1, 2)},
                  flow, aux_vec({1, 0})),
         Location("high", aux_region({-1, 0}, {-1.0}), {through(1, 1)}, flow, aux_vec({1, 0}))});
}

/// The Van der Pol oscillator with the input u, and a linear drift, each left through a plane.
HybridAutomaton aux_nonlinear() {
    const NonlinearSys pol(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[1], (1.0 - x[0] * x[0]) * x[1] - x[0] + u[0]};
        },
        2, 1);
    const NonlinearSys bend(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{Expr(-1.0) + 0.1 * u[0], 0.2 * x[0] * x[1]};
        },
        2, 1);
    const Tensor I = Tensor::eye(2);
    return HybridAutomaton(
        "nonlinear",
        {Location("pol", aux_region({1, 0}, {1.4}),
                  {Transition(aux_region({}, {}, {1, 0}, {1.3}), aux_reset(I, {0.0, 0.1}), 1)},
                  pol),
         Location("bend", aux_region({-1, 0}, {-1.0}),
                  {Transition(aux_region({-1, 0, 1, 0}, {-1.0, 1.1}), aux_reset(I, {0.0, 0.0}), 2)},
                  bend),
         Location("end", Polytope::inf(2), {}, pol)});
}


// The cases ---------------------------------------------------------------------------------------

/// The guard methods: one and two bases, an uncertain guard, constrained zonotopes, those
/// without a reduction.
std::vector<alg::GuardIntersect> aux_methods() {
    using alg::Enclose;
    return {alg::ZonoGirard{{Enclose::box}},
            alg::ZonoGirard{{Enclose::pca}},
            alg::ZonoGirard{{Enclose::box, Enclose::pca}},
            alg::NondetGuard{{Enclose::pca, Enclose::box}, alg::CutBox::fm, 4},
            alg::ConZonotopeGuard{{Enclose::box, Enclose::pca}, 3, alg::CutBox::fm, 4},
            alg::PolytopeGuard{{Enclose::box, Enclose::pca}, alg::CutBox::fm, 4}};
}

/// Linear flows with a varying input: every method, a horizon that no step divides.
void linear_flows(test::oracle::Random &rnd, Seen &seen) {
    const Zonotope R0(aux_vec({0.0, 0.0}), rnd.matrix(3, 2) * 0.05);
    HybridReachProblem problem{.initial_set = R0, .t_final = 4.6};
    problem.input_set = {Zonotope(aux_vec({0.01, -0.02}), Tensor::eye(2) * 0.02)};
    std::size_t k = 0, branches = 0;
    for (const alg::GuardIntersect &method : aux_methods()) {
        alg::HybridStandard alg{
            .time_step = {0.25, 0.2, 0.3}, .flow = {aux_steps(4)}, .guard_intersect = method};
        // both curvatures by option, then the default; the flow check off once
        alg::Standard standard = aux_steps(4);
        standard.curvature = k % 3 == 0   ? alg::Curvature::matrix
                             : k % 3 == 1 ? alg::Curvature::speed
                                          : alg::Curvature::automatic;
        alg.flow = {standard};
        alg.check_flow = k != 1;
        branches += aux_compare("linear " + std::to_string(k), aux_linear(rnd, std::nullopt),
                                problem, alg, seen);
        ++k;
    }
    test::check(branches >= 3 * k, "linear: several jumps, " + std::to_string(branches));
    // no run enters the final location
    problem.final_locations = {2};
    aux_compare("final", aux_linear(rnd, std::nullopt), problem,
                {.time_step = {0.25}, .flow = {aux_steps(4)}}, seen);
}

/// Guards with inequalities: a hyperplane with a halfspace, and a slab.
void guards_with_rows(test::oracle::Random &rnd, Seen &seen) {
    const Zonotope R0(aux_vec({0.0, 0.0}), rnd.matrix(2, 2) * 0.05);
    const HybridReachProblem problem{.initial_set = R0, .t_final = 3.0};
    std::size_t k = 0;
    for (const alg::GuardIntersect &method : aux_methods()) {
        const bool slab = !std::holds_alternative<alg::ZonoGirard>(method);
        const Polytope guard = slab ? aux_region({1, 0, -1, 0}, {2.2, -1.9})
                                    : aux_region({0, 1, 0, -1}, {0.8, 0.1}, {1, 0}, {2.0});
        aux_compare("rows " + std::to_string(k++), aux_linear(rnd, guard), problem,
                    {.time_step = {0.25}, .flow = {aux_steps(5)}, .guard_intersect = method}, seen);
    }
    // a hyperplane crossed with a slab through it: both halfspaces narrow Girard's factors
    const Polytope crossed = aux_region({0, 1, 0, -1}, {0.65, -0.6}, {1, 0}, {1.0});
    for (const alg::Enclose method : {alg::Enclose::box, alg::Enclose::pca}) {
        aux_compare("crossed " + std::to_string(k++), aux_linear(rnd, crossed), problem,
                    {.time_step = {0.25},
                     .flow = {aux_steps(5)},
                     .guard_intersect = alg::ZonoGirard{{method}}},
                    seen);
    }
}

/// The clock: pinned to its step, then left at an uncertain time; the horizon cuts a step.
void clocks(Seen &seen) {
    const HybridAutomaton HA = aux_clock();
    const HybridReachProblem problem{
        .initial_set = Zonotope(aux_vec({1.0, 0.0}), Tensor::from_data({0.05, 0.0}, {1, 2})),
        .t_final = 4.3};
    for (const double dt : {0.125, 0.1}) {
        for (const alg::GuardIntersect &method : aux_methods()) {
            const std::size_t n = aux_compare(
                "clock " + std::to_string(dt), HA, problem,
                {.time_step = {dt}, .flow = {aux_steps(6)}, .guard_intersect = method}, seen);
            test::check(n >= 3, "clock: several jumps");
        }
    }
}

/// A point clock that reaches the guard at t_final: the state after the jump has its own window.
void jump_at_the_horizon(Seen &seen) {
    const HybridReachProblem problem{
        .initial_set = Zonotope(aux_vec({0.0, 1.0}), Tensor::from_data({0.0, 0.1}, {1, 2})),
        .t_final = 1.0};
    // the location left at x1 = 1 = t_final, and the one that the jump enters
    const HybridAutomaton HA("end",
                             {Location("a", aux_region({1, 0}, {1.0}),
                                       {Transition(aux_region({}, {}, {1, 0}, {1.0}),
                                                   aux_reset(Tensor::eye(2), {0.0, 10.0}), 1)},
                                       LinearSys(Tensor::from_data({0.0, 0.0, 0.0, -1.0}, {2, 2}),
                                                 Tensor::zeros({2, 1})),
                                       aux_vec({1.0, 0.0})),
                              Location("b", aux_region({1, 0}, {1e9}), {},
                                       LinearSys(Tensor::from_data({0.0, 0.0, 0.0, -1.0}, {2, 2}),
                                                 Tensor::zeros({2, 1})),
                                       aux_vec({1.0, 0.0}))});
    const std::size_t n = aux_compare("jump at t_final", HA, problem,
                                      {.time_step = {0.25}, .flow = {aux_steps(6)}}, seen);
    const alg::HybridStandard options{.time_step = {0.25}, .flow = {aux_steps(6)}};
    const HybridReachSet R = HA.reach(problem, options);
    test::check(n == 2 && R.branches[1].time_interval_times.size() == 1 &&
                    R.branches[1].time_interval_times[0][0] == 1.0 &&
                    R.branches[1].time_interval_times[0][1] == 1.0,
                "jump at t_final: a window of length 0 in the next location");
}

/// A bouncing ball with the principal axes alone: the guard x = 0 has the row v <= 0 as well, and
/// its normal is one axis, so the sets stay on the guard and the run ends.
void ball_on_the_principal_axes(Seen &seen) {
    const HybridAutomaton HA(
        "ball",
        {Location("fall", aux_region({-1, 0}, {0.0}),
                  {Transition(
                      aux_region({0, 1}, {0.0}, {1, 0}, {0.0}),
                      aux_reset(Tensor::from_data({1.0, 0.0, 0.0, -0.75}, {2, 2}), {0.0, 0.0}), 0)},
                  LinearSys(Tensor::from_data({0.0, 1.0, 0.0, 0.0}, {2, 2}), Tensor::zeros({2, 1})),
                  aux_vec({0.0, -9.81}))});
    const HybridReachProblem problem{
        .initial_set = Zonotope(aux_vec({1.1, 0.0}), Tensor::from_data({0.1, 0.0}, {1, 2})),
        .t_final = 1.5};
    const std::size_t n = aux_compare("ball", HA, problem,
                                      {.time_step = {0.01},
                                       .flow = {aux_steps(20)},
                                       .guard_intersect = alg::NondetGuard{{alg::Enclose::pca}}},
                                      seen);
    test::check(n >= 3 && n < 8, "ball: it bounces and the run ends");
}

/// The gap from an interval and from a point: two jumps, none back.
void one_way(Seen &seen) {
    for (const double radius : {0.1, 0.0}) {
        const HybridReachProblem problem{
            .initial_set = Zonotope(aux_vec({-0.5, 0.0}),
                                    Tensor::from_data({radius, 0.0, 0.0, radius}, {2, 2})),
            .t_final = 2.0};
        const std::size_t n = aux_compare("gap", aux_gap(), problem,
                                          {.time_step = {0.125}, .flow = {aux_steps(6)}}, seen);
        test::check(n == 3, "gap: no jump back");
    }
}

/// Nonlinear flows with an input: a hyperplane and a slab, one basis and a bundle.
void nonlinear_flows(Seen &seen) {
    HybridReachProblem problem{.initial_set = Zonotope(aux_vec({1.0, 1.0}), Tensor::eye(2) * 0.02),
                               .t_final = 1.03};
    problem.input_set = {Zonotope(aux_vec({0.05}), Tensor::from_data({0.01}, {1, 1}))};
    const alg::Linearization lin{.taylor_terms = 4,
                                 .zonotope_order = 6,
                                 .tensor_order = 2,
                                 .linear_step = alg::LinearStep::closed_form,
                                 .error_bound = alg::ErrorBound::loop};
    using alg::Enclose;
    for (const alg::GuardIntersect &method : std::vector<alg::GuardIntersect>{
             alg::NondetGuard{{Enclose::pca, Enclose::box}, alg::CutBox::fm, 4},
             alg::NondetGuard{{Enclose::box}, alg::CutBox::fm, 6},
             alg::ConZonotopeGuard{{Enclose::pca}, 3, alg::CutBox::fm, 4}}) {
        const std::size_t n = aux_compare(
            "nonlinear", aux_nonlinear(), problem,
            {.time_step = {0.05, 0.1, 0.05}, .flow = {lin}, .guard_intersect = method}, seen);
        test::check(n >= 3, "nonlinear: both jumps, " + std::to_string(n) + " branches");
    }
}

/// The docking of the rendezvous benchmark from close by: a jump and the steps of 0.02.
void rendezvous_docking(Seen &seen) {
    for (const char *name : {"SRA01", "SRA02"}) {
        auto [problem, alg] = cora::bench::rendezvous::options(name);
        problem.initial_set =
            Zonotope(aux_vec({-101, -30, 2, 1, 0}),
                     Tensor::from_data({0.5, 0, 0, 0, 0, 0, 0.5, 0, 0, 0}, {2, 5}));
        problem.t_final = 1.0;
        alg.flow = {aux_steps(10)};
        const HybridAutomaton HA =
            cora::bench::rendezvous::automaton(name, cora::bench::rendezvous::variant(name));
        test::check(aux_compare(name, HA, problem, alg, seen) >= 2, "rendezvous: the docking");
    }
}


// The verdicts ------------------------------------------------------------------------------------

/// A clock x1' = 1 up to x1 = 1, then x2 := x2 + 10 into a location where x2' = `drift` x2.
HybridAutomaton aux_verdict_automaton(double drift) {
    const Tensor still = Tensor::zeros({2, 2}), B = Tensor::zeros({2, 1});
    const Tensor A = Tensor::from_data({0.0, 0.0, 0.0, drift}, {2, 2});
    return HybridAutomaton(
        "verdict", {Location("a", aux_region({1, 0}, {1.0}),
                             {Transition(aux_region({}, {}, {1, 0}, {1.0}),
                                         aux_reset(Tensor::eye(2), {0.0, 10.0}), 1)},
                             LinearSys(still, B), aux_vec({1.0, 0.0})),
                    Location("b", Polytope::inf(2), {}, LinearSys(A, B), aux_vec({1.0, 0.0}))});
}

/// The verdict of CORA.cpp against the oracle's and against the expected one.
void aux_verdict(const std::string &name, const HybridAutomaton &HA,
                 const HybridReachProblem &problem, const alg::HybridStandard &alg,
                 const std::vector<HybridSpecification> &specs, bool expected, Seen &seen) {
    const auto [weights, speed] = aux_choices(HA, problem, alg);
    const bool mine = HA.reach(problem, alg, specs).verified;
    test::oracle::check(
        name + " verified", int64_t(mine),
        int64_t(lean::HybridAutomaton::verified_sound(HA, problem, alg, specs, weights, speed)));
    test::check(mine == expected, name + ": the expected verdict");
    ++seen.runs;
}

/// Specifications per location, safe and unsafe, with and without window, a jump and one instant.
void verdicts(Seen &seen) {
    const HybridReachProblem problem{
        .initial_set = Zonotope(aux_vec({0.0, 0.0}), Tensor::from_data({0.0, 0.01}, {1, 2})),
        .t_final = 2.0};
    // steps of 0.3: the last one before the guard passes the invariant x1 <= 1
    const alg::HybridStandard alg{.time_step = {0.3}, .flow = {aux_steps(6)}};
    const HybridAutomaton HA = aux_verdict_automaton(0.0), fall = aux_verdict_automaton(-4.0);
    const auto safe = [](const Polytope &P) { return Specification::safe_set(P); };
    const auto unsafe = [](const Polytope &P) { return Specification::unsafe_set(P); };
    const Polytope low = aux_region({0, 1}, {5.0}), high = aux_region({0, -1}, {-5.0});
    const auto run = [&](const std::string &name, const std::vector<HybridSpecification> &specs,
                         bool expected, const HybridAutomaton &A) {
        aux_verdict(name, A, problem, alg, specs, expected, seen);
    };
    run("safe everywhere", {{safe(aux_region({0, 1}, {20.0}))}}, true, HA);
    run("safe before the jump", {{safe(low), {0}}}, true, HA);
    run("unsafe after the jump", {{unsafe(high), {1}}}, false, HA);
    run("unsafe before the jump", {{unsafe(high), {0}}}, true, HA);
    run("after the jump alone", {{safe(low), {1}}}, false, fall);
    run("window before the jump", {{safe(low).with_time(0.0, 0.5)}}, true, HA);
    run("window after the jump", {{safe(low).with_time(1.5, 1.6)}}, false, HA);
    run("stopped", {{unsafe(aux_region({1, 0, -1, 0}, {0.5, -0.4}))}}, false, HA);
    // one instant: the sets over the steps that hold it, not the point at it
    run("instant, the steps", {{safe(aux_region({1, 0}, {0.65})).with_time(0.6, 0.6)}}, false, HA);
    run("instant, wide", {{safe(aux_region({1, 0}, {1.0})).with_time(0.6, 0.6)}}, true, HA);
    run("instant at the start", {{safe(aux_region({1, 0}, {0.35})).with_time(0.0, 0.0)}}, true, HA);
    // a window off the horizon by less than a tolerance is off it
    run("past the horizon", {{safe(low).with_time(2.0 + 1e-14, 3.0), {0}}}, false, HA);
    // the sets of a location reach past its invariant, and are checked there too
    run("unsafe past the invariant", {{unsafe(aux_region({-1, 0}, {-1.1})), {0}}}, false, HA);
}

/// An unsafe set that no row of it separates from the set, though they do not meet.
void unsafe_by_rows(Seen &seen) {
    const Tensor still = Tensor::zeros({2, 2});
    const HybridAutomaton HA(
        "still", {Location("a", Polytope::inf(2), {}, LinearSys(still, Tensor::zeros({2, 1})),
                           aux_vec({0.0, 0.0}))});
    const HybridReachProblem problem{
        .initial_set = Zonotope(aux_vec({0.0, 0.0}), Tensor::from_data({0.1, 0.1}, {1, 2})),
        .t_final = 1.0};
    const alg::HybridStandard alg{.time_step = {0.25}, .flow = {aux_steps(4)}};
    const Polytope corner = aux_region({-1, 0, 0, 1}, {-0.05, -0.05});
    aux_verdict("rows", HA, problem, alg, {{Specification::unsafe_set(corner)}}, false, seen);
}

/// A bundle of two bases after a jump, against an unsafe and a safe set.
void bundle_verdicts(test::oracle::Random &rnd, Seen &seen) {
    const Zonotope R0(aux_vec({0.0, 0.0}), rnd.matrix(2, 2) * 0.05);
    const HybridReachProblem problem{.initial_set = R0, .t_final = 3.0};
    const alg::HybridStandard alg{.time_step = {0.25},
                                  .flow = {aux_steps(5)},
                                  .guard_intersect =
                                      alg::ZonoGirard{{alg::Enclose::box, alg::Enclose::pca}}};
    const HybridAutomaton HA = aux_linear(rnd, std::nullopt);
    for (const double bound : {-50.0, 50.0}) {
        for (const bool unsafe : {false, true}) {
            const Polytope P = aux_region({1, 0}, {bound});
            const Specification spec =
                unsafe ? Specification::unsafe_set(P) : Specification::safe_set(P);
            // below x1 = -50 nothing, below 50 everything
            const bool expected = unsafe ? bound < 0.0 : bound > 0.0;
            const std::string name =
                "bundle " + std::string(unsafe ? "unsafe " : "safe ") + std::to_string(bound);
            aux_verdict(name, HA, problem, alg, {{spec, {1, 2}}}, expected, seen);
        }
    }
}

/// A nonlinear flow: a safe set that holds and one that the second location leaves.
void nonlinear_verdicts(Seen &seen) {
    HybridReachProblem problem{.initial_set = Zonotope(aux_vec({1.0, 1.0}), Tensor::eye(2) * 0.02),
                               .t_final = 1.03};
    problem.input_set = {Zonotope(aux_vec({0.05}), Tensor::from_data({0.01}, {1, 1}))};
    const alg::Linearization lin{.taylor_terms = 4,
                                 .zonotope_order = 6,
                                 .tensor_order = 2,
                                 .linear_step = alg::LinearStep::closed_form,
                                 .error_bound = alg::ErrorBound::loop};
    const alg::HybridStandard alg{.time_step = {0.05, 0.1, 0.05},
                                  .flow = {lin},
                                  .guard_intersect =
                                      alg::NondetGuard{{alg::Enclose::box}, alg::CutBox::fm, 4}};
    const HybridAutomaton HA = aux_nonlinear();
    aux_verdict("nonlinear safe", HA, problem, alg,
                {{Specification::safe_set(aux_region({1, 0}, {10.0}))}}, true, seen);
    aux_verdict("nonlinear left", HA, problem, alg,
                {{Specification::safe_set(aux_region({1, 0}, {1.25})), {1}}}, false, seen);
}


// The instant jumps and the visits that stop ------------------------------------------------------

/// x' = 0 from x1 = x0 in "a", which jumps to `target` with x1 + by; "b" stays. The guard is that
/// of CORA.cpp's instant jump (the whole space), or the halfspace x1 <= 1000 that every set meets.
HybridAutomaton aux_jumping(double by, int64_t target, bool instant) {
    const LinearSys still(Tensor::zeros({2, 2}), Tensor::zeros({2, 1}));
    const Polytope full = Polytope::inf(2), guard = instant ? full : aux_region({1, 0}, {1000.0});
    return HybridAutomaton(
        "jumping",
        {Location("a", full, {Transition(guard, aux_reset(Tensor::eye(2), {by, 0.0}), target)},
                  still, aux_vec({0.0, 0.0})),
         Location("b", full, {}, still, aux_vec({0.0, 0.0}))});
}

/// The verdict on instant jumps, by reach and by the formula on its sets, against the oracle's on
/// the automaton that may jump at every time, whose runs include them.
void instant_jumps(Seen &seen) {
    const alg::HybridStandard alg{.time_step = {0.5},
                                  .flow = {aux_steps(4)},
                                  .guard_intersect =
                                      alg::NondetGuard{{alg::Enclose::box}, alg::CutBox::fm, 4}};
    const Polytope low = aux_region({1, 0}, {5.0});
    const std::vector<HybridSpecification> specs{{Specification::safe_set(low)}};
    const Stl always = Stl::compare(StlCmp::lt, StlExpr::variables("x", 2)[0], StlExpr(5.0))
                           .globally(StlInterval(0.0, 1.0));
    struct Case {
        std::string name;
        double x0, by;
        int64_t target;
        bool expected;
    };
    // a livelock is an endless queue of the oracle, cut by its fuel: no verdict of the jumps
    for (const Case &c : {Case{"between safe sets", 0.0, 1.0, 1, true},
                          Case{"from an unsafe set", 10.0, -10.0, 1, false},
                          Case{"into an unsafe set", 0.0, 10.0, 1, false},
                          Case{"a livelock", 0.0, 0.0, 0, false}}) {
        const HybridReachProblem problem{
            .initial_set = Zonotope(aux_vec({c.x0, 0.0}), Tensor::eye(2) * 0.125), .t_final = 1.0};
        const HybridAutomaton may = aux_jumping(c.by, c.target, false);
        const auto [weights, speed] = aux_choices(may, problem, alg);
        const bool theirs =
            lean::HybridAutomaton::verified_sound(may, problem, alg, specs, weights, speed, 20);
        const HybridAutomaton must = aux_jumping(c.by, c.target, true);
        test::oracle::check("instant jump " + c.name + " verified",
                            int64_t(must.reach(problem, alg, specs).verified), int64_t(theirs));
        test::check(theirs == c.expected, "instant jump " + c.name + ": the expected verdict");
        // the sets of a livelock end at its instant, which is no run for a formula
        if (c.target == 1) {
            test::check(always.model_check_reach_set(must.reach(problem, alg).branches) == theirs,
                        "instant jump " + c.name + ": the formula on the sets");
        }
        ++seen.runs;
    }
}

/// The first steps of alg::Standard: a flow of one's own that ends before the horizon.
struct FirstSteps {
    alg::Steps<> steps;
    int left;

    Zonotope initial() const { return steps.initial(); }

    std::optional<alg::Step<>> next() { return left-- > 0 ? steps.next() : std::nullopt; }
};

struct FirstStepsFlow {
    double time_step = 0; ///< the step size, that of the location
    int count = 1;        ///< the number of steps

    static constexpr const char *name = "first_steps";

    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &FirstStepsFlow::time_step, alg::options::time_step));
    }

    alg::Steps<> start(const LinearSys &sys, const ReachProblem<> &problem) const {
        const alg::Standard all{.time_step = time_step, .taylor_terms = 4, .zonotope_order = 20};
        return alg::Steps<>(FirstSteps{all.start(sys, problem), count});
    }
};

/// A flow that ends before the horizon shows no more than the oracle's, which goes on: x1' = 1 from
/// 0 reaches 1.5 after the third of eight steps. It is unsafe there, or in the location it jumps
/// to.
void stopped_visits(Seen &seen) {
    const LinearSys still(Tensor::zeros({2, 2}), Tensor::zeros({2, 1}));
    const Transition jump(aux_region({}, {}, {1, 0}, {1.5}), aux_reset(Tensor::eye(2), {0.0, 0.0}),
                          1);
    const HybridAutomaton HA("clock",
                             {Location("a", Polytope::inf(2), {jump}, still, aux_vec({1.0, 0.0})),
                              Location("b", Polytope::inf(2), {}, still, aux_vec({0.0, 0.0}))});
    const HybridReachProblem problem{
        .initial_set = Zonotope(aux_vec({0.0, 0.0}), Tensor::eye(2) * 0.125), .t_final = 2.0};
    const alg::HybridStandard all{.time_step = {0.25}, .flow = {aux_steps(4)}};
    // the same steps, but the first three alone
    alg::HybridStandard first = all;
    first.flow = {FirstStepsFlow{.count = 3}};
    const auto [weights, speed] = aux_choices(HA, problem, all);
    const Specification late = Specification::unsafe_set(aux_region({-1, 0}, {-1.5}));
    for (const int64_t location : {0, 1}) {
        const std::vector<HybridSpecification> specs{{late, {location}}};
        const std::string name = "a visit that stops, unsafe in " + std::to_string(location);
        const bool theirs =
            lean::HybridAutomaton::verified_sound(HA, problem, all, specs, weights, speed);
        test::oracle::check(name, int64_t(HA.reach(problem, first, specs).verified),
                            int64_t(theirs));
        // the whole run reaches the sets of both locations
        test::check(HA.reach(problem, all, specs).verified == theirs && !theirs,
                    name + ": and the whole run");
        ++seen.runs;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("hybridAutomaton.reachSound", [](test::oracle::Random &rnd) {
        Seen seen;
        linear_flows(rnd, seen);
        guards_with_rows(rnd, seen);
        clocks(seen);
        jump_at_the_horizon(seen);
        ball_on_the_principal_axes(seen);
        one_way(seen);
        rendezvous_docking(seen);
        verdicts(seen);
        unsafe_by_rows(seen);
        bundle_verdicts(rnd, seen);
        instant_jumps(seen);
        stopped_visits(seen);
        // what the runs contained
        test::check(seen.bundles > 0 && seen.weights > 0 && seen.late > 0,
                    "bundles, weights and uncertain start times");
        aux_print(seen);
    });
    test::oracle::run("hybridAutomaton.reachSoundNonlinear", [](test::oracle::Random & /*rnd*/) {
        // elsewhere a nonlinear flow has other steps
        if (test::oracle::pass() != "lean") {
            return;
        }
        Seen seen;
        nonlinear_flows(seen);
        nonlinear_verdicts(seen);
        test::check(seen.bundles > 0 && seen.late > 0, "bundles and uncertain start times");
        aux_print(seen);
    });
    return test::finish("lean hybrid automaton reach sound");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
