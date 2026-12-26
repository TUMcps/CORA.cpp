// test_lean_hybrid_automaton_reach - hybrid reach against the CORALean oracle
//
// With time_point_swap off and the float steps as the flow (check_flow on or
// off), HybridAutomaton::reach is the oracle's `hybridAutomaton.reach`: the same branches in the
// same order, the same time-interval sets bit for bit, the same start times. The automata are small
// random ones in two states: a drift towards hyperplane guards, halfspace invariants that end each
// stay, linear resets, a guard that two stays cross at different times and a clock-like location.
// The invariant exit follows CORALean (a row of the invariant lies strictly beyond the set). With
// check_flow on, the guard x1 = 0 of the invariant x1 >= 0 is crossed by a flow that leaves (kept),
// enters (the group is dropped) or is tangential (kept), and a guard no invariant row bounds is not
// filtered. The long tier adds the pca basis at the crossings (the oracle takes minutes for it);
// with CORACPP_ORACLE_SLOW the rendezvous instances SRA01, SRNA01 and SRU01 run as well (minutes).
// The oracle takes whole steps only: a shorter last step is compared as a stay of its own.
// A child's sets start from guardIntersect (groups, checkFlow, calcBasis, the method).

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       12-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ORACLE: hybridDynamics/@hybridAutomaton/reach.m
// ORACLE: hybridDynamics/@location/reach.m
// ORACLE: hybridDynamics/@location/guardIntersect.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "../../../examples/cpp/benchmarks/benchmark_rendezvous_model.h"
#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/oracle/hybrid_automaton.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/hybrid_automaton/float_steps_flow.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::tensor::Expr;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The hyperplane normal'x = d.
Polytope aux_hyperplane(const std::vector<double> &normal, double d) {
    const auto n = int64_t(normal.size());
    return {Tensor::zeros({0, n}), Tensor::zeros({0}), Tensor::from_data(normal, {1, n}),
            Tensor::from_data({d}, {1})};
}

/// The halfspace normal'x <= d.
Polytope aux_halfspace(const std::vector<double> &normal, double d) {
    return {Tensor::from_data(normal, {1, int64_t(normal.size())}), Tensor::from_data({d}, {1})};
}

/// One transition: guard, reset x -> W x + w and target.
struct Edge {
    Polytope guard;
    Tensor W, w;
    int64_t target;
};

/// A location: the flow x' = A x + c, the invariant, the edges and the time step.
struct Spec {
    Tensor A, c;
    Polytope invariant;
    std::vector<Edge> edges;
    double dt;
};

/// The automaton of the locations.
HybridAutomaton aux_build(const std::vector<Spec> &specs) {
    std::vector<Location> locations;
    locations.reserve(specs.size());
    int k = 0;
    for (const Spec &s : specs) {
        std::vector<Transition> transitions;
        transitions.reserve(s.edges.size());
        for (const Edge &e : s.edges) {
            transitions.emplace_back(e.guard, LinearReset(e.W, std::nullopt, e.w), e.target);
        }
        const int64_t n = s.A.shape()[0];
        locations.emplace_back("l" + std::to_string(k++), s.invariant, transitions,
                               LinearSys(s.A, Tensor::zeros({n, 1})), s.c);
    }
    return HybridAutomaton("random", locations);
}

/// A small matrix of entries in [-scale, scale].
Tensor aux_small(test::oracle::Random &rnd, int64_t n, double scale) {
    return rnd.matrix(n, n) * scale;
}

/// The automaton of the trial: location 0 drifts along x1 and is left through x1 = 2 (location 1)
/// and through x2 = 1.2 (location 2); location 1 is left through x2 = 3.5 into location 2, which
/// runs to the horizon. Every stay ends at its invariant.
std::vector<Spec> aux_specs(test::oracle::Random &rnd, double dt) {
    const Tensor I = Tensor::eye(2);
    const auto drift = [&](double a, double b) { return Tensor::from_data({a, b}, {2}); };
    std::vector<Spec> specs;
    specs.push_back({aux_small(rnd, 2, 0.1),
                     drift(1.0, 0.25),
                     aux_halfspace({1, 0}, 2.6),
                     {{aux_hyperplane({1, 0}, 2.0), I * 0.9, drift(0.1, 0.0), 1},
                      {aux_hyperplane({0, 1}, 1.2), I, drift(0.0, -0.5), 2}},
                     dt});
    specs.push_back(
        {aux_small(rnd, 2, 0.1),
         drift(0.1, 1.0),
         aux_halfspace({0, 1}, 4.0),
         {{aux_hyperplane({0, 1}, 3.5), aux_small(rnd, 2, 0.5) + I, drift(0.0, 0.0), 2}},
         dt});
    specs.push_back({aux_small(rnd, 2, 0.1), drift(0.2, 0.2), Polytope::inf(2), {}, dt});
    return specs;
}

/// CORA.cpp's reach of the automaton without CORA's two unsound steps against the oracle's, branch
/// by branch: the location, the producing branch, the start times and every set bit for bit.
std::pair<std::size_t, std::size_t> aux_compare(const HybridAutomaton &HA,
                                                const HybridReachProblem &problem,
                                                alg::HybridStandard alg, bool check_flow = false) {
    alg.check_flow = check_flow;
    alg.time_point_swap = false;
    // CORA.cpp takes the float steps, with the options of the alg::Standard the oracle reads
    const HybridReachSet mine = HA.reach(problem, test::float_steps(alg));
    const std::vector<lean::HybridBranch> theirs = lean::HybridAutomaton::reach(HA, problem, alg);
    test::oracle::check("branches", int64_t(mine.branches.size()), int64_t(theirs.size()));
    std::size_t sets = 0;
    for (std::size_t b = 0; b < theirs.size() && b < mine.branches.size(); ++b) {
        const ReachSet<Set> &m = mine.branches[b];
        const lean::HybridBranch &t = theirs[b];
        const std::string name = "branch " + std::to_string(b);
        test::oracle::check(name + ".location", m.location, t.location);
        test::oracle::check(name + ".parent", m.parent, t.parent.value_or(-1));
        test::oracle::check(name + ".sets", int64_t(m.time_interval.size()),
                            int64_t(t.time_interval.size()));
        // the times of a step size that is not a power of two are rounded in the oracle's answer
        for (const int k : {0, 1}) {
            test::check(std::abs(m.time_point_times.front()[std::size_t(k)] -
                                 t.t_start[std::size_t(k)]) <= 1e-9,
                        name + ": the start time");
        }
        for (std::size_t k = 0; k < t.time_interval.size() && k < m.time_interval.size(); ++k) {
            const std::string set = name + ".R[" + std::to_string(k) + "]";
            const auto &Z = m.time_interval[k].as<Zonotope>();
            test::oracle::check(set + ".c", Z.center().expand_dims(-1),
                                t.time_interval[k].center().expand_dims(-1));
            test::oracle::check(set + ".G", Z.generators().matrix_transpose(),
                                t.time_interval[k].generators().matrix_transpose());
        }
        sets += t.time_interval.size();
    }
    return {theirs.size(), sets};
}

/// A horizon between two steps (1.0 with steps of 0.375): the oracle takes the whole steps only
/// (Reach.stepCount) and drops the rest. The whole steps are its sets up to 0.75, and the shorter
/// last one is its stay of one step of 0.25 from the set at 0.75. Returns the number of sets.
std::size_t aux_compare_rest(test::oracle::Random &rnd) {
    const double whole = 0.375, rest = 0.25;
    const alg::Standard standard{.taylor_terms = 6, .zonotope_order = 8};
    // the last location of the random automaton: no jump, no invariant
    const auto alone = [&](const Spec &s) { return aux_build({s}); };
    Spec s = aux_specs(rnd, whole)[2];
    alg::HybridStandard alg{.time_step = {whole}, .flow = {standard}, .time_point_swap = false};
    const Zonotope R0(Tensor::from_data({0.5, -0.5}, {2}), rnd.matrix(2, 2) * 0.05);
    const HybridReachSet mine =
        alone(s).reach({.initial_set = R0, .t_final = 1.0}, test::float_steps(alg));
    const ReachSet<Set> &b = mine.branches.front();
    test::check(b.time_interval.size() == 3 && b.time_interval_times.back()[1] == 1.0,
                "hybridAutomaton.reach: two whole steps and a shorter one");
    const auto same = [&](const std::string &name, const Zonotope &Z, const Zonotope &L) {
        test::oracle::check(name + ".c", Z.center().expand_dims(-1), L.center().expand_dims(-1));
        test::oracle::check(name + ".G", Z.generators().matrix_transpose(),
                            L.generators().matrix_transpose());
    };
    // the oracle's own answer to the horizon 1.0 ends at 0.75
    const auto grid =
        lean::HybridAutomaton::reach(alone(s), {.initial_set = R0, .t_final = 1.0}, alg);
    test::check(grid.front().time_interval.size() == 2, "the oracle takes the whole steps");
    for (std::size_t k = 0; k < 2; ++k) {
        same("whole step " + std::to_string(k), b.time_interval[k].as<Zonotope>(),
             grid.front().time_interval[k]);
    }
    // the shorter step
    s.dt = rest;
    alg.time_step = {rest};
    const auto last = lean::HybridAutomaton::reach(
        alone(s), {.initial_set = b.time_point[2].as<Zonotope>(), .t_final = rest}, alg);
    same("shorter step", b.time_interval[2].as<Zonotope>(), last.front().time_interval[0]);
    return 3;
}

/// The automaton of the checkFlow fixtures: x' = flow, the invariant x1 >= 0 and the guard x1 = 0
/// to a box location (`bounded`: the invariant row x1 >= 0 is -0.5 x1 <= 0, which certifies no
/// side).
std::vector<Spec> aux_flow_specs(double flow, bool bounded) {
    const Tensor I = Tensor::eye(2), Z = Tensor::zeros({2, 2});
    const auto vec = [](double a) { return Tensor::from_data({a, 0.0}, {2}); };
    const double scale = bounded ? 0.5 : 1.0;
    std::vector<Spec> specs;
    specs.push_back({Z,
                     vec(flow),
                     aux_halfspace({-scale, 0}, 0.0),
                     {{aux_hyperplane({1, 0}, 0.0), I, vec(0.0), 1}},
                     0.25});
    specs.push_back({Z, vec(0.0), aux_halfspace({1, 0}, 1.0), {}, 0.25});
    return specs;
}

/// A specification that names a location the automaton does not have is an error.
void aux_unknown_location() {
    const HybridAutomaton HA = aux_build(aux_flow_specs(-1.0, false));
    const Zonotope R0(Tensor::from_data({0.25, 0.0}, {2}), Tensor::zeros({0, 2}));
    const alg::HybridStandard alg{.time_step = {0.25}};
    const HybridSpecification spec{
        specification::Specification::safe_set(aux_halfspace({1, 0}, 1.0)),
        {static_cast<int64_t>(HA.locations().size())}};
    test::check(test::throws([&] { HA.reach({.initial_set = R0, .t_final = 1.0}, alg, {spec}); }),
                "hybridAutomaton.reach: an unknown location");
}

/// reach with a step size per location and flows that name the step of their location.
void aux_steps_per_location() {
    const HybridAutomaton HA = aux_build(aux_flow_specs(-1.0, false));
    const Zonotope R0(Tensor::from_data({0.25, 0.0}, {2}),
                      Tensor::from_data({0.0625, 0.0, 0.0, 0.0}, {2, 2}));
    const alg::HybridStandard alg{
        .time_step = {0.25, 0.125},
        .flow = {alg::Standard{.time_step = 0.25}, alg::Standard{.time_step = 0.125}}};
    test::check(HA.reach({.initial_set = R0, .t_final = 1.0}, alg).branches.size() == 2,
                "hybridAutomaton.reach: a step size per location");
}

/// reach of the nonlinear flow x' = (-1, 0) into the halfspace guard x_1 >= 1 of the invariant
/// x_1 <= 1, the flow checked: no hyperplane, so the jump is taken.
void aux_halfspace_guard() {
    const NonlinearSys flow(
        [](const std::vector<Expr> &x, const std::vector<Expr> &) {
            return std::vector<Expr>{0 * x[0] - 1, 0 * x[1]};
        },
        2, 0);
    const Tensor I = Tensor::eye(2);
    const std::vector<Location> locations{
        Location("in", aux_halfspace({1, 0}, 1.0),
                 {Transition(aux_halfspace({-1, 0}, -1.0),
                             LinearReset(I, std::nullopt, Tensor::zeros({2})), 1)},
                 flow),
        Location("out", Polytope::inf(2), {}, flow)};
    const Zonotope R0(Tensor::from_data({1.1, 0.0}, {2}), I * 0.02);
    alg::HybridStandard alg{.time_step = {0.05}};
    alg.guard_intersect = alg::NondetGuard{{alg::Enclose::box}, alg::CutBox::fm, 4};
    alg.check_flow = true;
    test::check(HybridAutomaton("halfspace", locations)
                        .reach({.initial_set = R0, .t_final = 0.2}, alg)
                        .branches.size() == 2,
                "hybridAutomaton.reach: the jump of a halfspace guard");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("hybridAutomaton.reach", [](test::oracle::Random &rnd) {
        aux_unknown_location();
        aux_steps_per_location();
        aux_halfspace_guard();
        std::size_t stays = 0, sets = 0;
        // small random automata: three locations, two guards of the first, a step size 1/8 and 1/16
        for (const double dt : {0.125, 0.0625}) {
            const HybridAutomaton HA = aux_build(aux_specs(rnd, dt));
            const Zonotope R0(Tensor::from_data({0.0, 0.0}, {2}),
                              rnd.matrix(2, 2).matrix_transpose() * 0.05);
            alg::HybridStandard alg{
                .time_step = {dt}, .flow = {alg::Standard{.taylor_terms = 6, .zonotope_order = 8}}};
            const auto [n, m] = aux_compare(HA, {.initial_set = R0, .t_final = 6.0}, alg);
            stays += n;
            sets += m;
            // long: the pca basis of each crossing, on a prefix of the horizon (under 5 minutes)
            if (test::long_tier()) {
                alg.guard_intersect = alg::ZonoGirard{{alg::Enclose::pca}};
                sets += aux_compare(HA, {.initial_set = R0, .t_final = 3.0}, alg).second;
            }
        }
        test::check(stays >= 6 && sets > 100, "hybridAutomaton.reach: the stays and their sets");
        // a horizon that the step does not divide
        sets += aux_compare_rest(rnd);
        // checkFlow at x1 = 0: a flow out, in, along the guard, and a guard no row certifies
        for (const auto &[flow, bounded, centre, branches] :
             {std::tuple{-1.0, false, 0.25, 2}, std::tuple{1.0, false, 0.0625, 1},
              std::tuple{0.0, false, 0.0625, 2}, std::tuple{1.0, true, 0.0625, 2}}) {
            const HybridAutomaton HA = aux_build(aux_flow_specs(flow, bounded));
            const Zonotope R0(Tensor::from_data({centre, 0.0}, {2}),
                              Tensor::from_data({0.0625, 0.0, 0.0, 0.0}, {2, 2}));
            alg::HybridStandard alg{
                .time_step = {0.25},
                .flow = {alg::Standard{.taylor_terms = 3, .zonotope_order = 10}}};
            const auto [n, m] = aux_compare(HA, {.initial_set = R0, .t_final = 1.0}, alg, true);
            test::check(n == std::size_t(branches), "hybridAutomaton.reach: checkFlow branches");
            sets += m;
        }
        // the rendezvous instances that the op serves, with coarse steps (the oracle is slow)
        if (std::getenv("CORACPP_ORACLE_SLOW") != nullptr) {
            for (const char *name : {"SRA01", "SRNA01", "SRU01"}) {
                auto [problem, alg] = cora::bench::rendezvous::options(name);
                // a start near the docking guard x = -100 and a short horizon
                problem.initial_set =
                    Zonotope(Tensor::from_data({-120, -30, 0, 0, 0}, {5}),
                             Tensor::from_data({1, 0, 0, 1, 0, 0, 0, 0, 0, 0}, {2, 5}));
                problem.t_final = 10;
                alg.time_step = std::vector<double>(alg.time_step.size() == 3 ? 3 : 2, 0.25);
                alg.time_step[0] = 0.5;
                const auto [n, m] = aux_compare(cora::bench::rendezvous::automaton(
                                                    name, cora::bench::rendezvous::variant(name)),
                                                problem, alg);
                test::check(n >= 2 && m > 50, std::string("hybridAutomaton.reach: ") + name);
            }
        }
    });
    return test::finish("lean hybrid automaton reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
