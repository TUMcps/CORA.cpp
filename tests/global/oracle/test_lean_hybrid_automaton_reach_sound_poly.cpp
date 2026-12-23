// test_lean_hybrid_automaton_reach_sound_poly - the proven reach over polynomial zonotopes
//
// HybridAutomaton::reach of nonlinear flows with level sets or polynomial steps is CORALean's
// RegionAutomaton.reachFloat: every branch with its location and parent, every set (up to the
// identifiers of the factors) and both ends of every time agree bit for bit on lean. The automata
// are those of the oracle's fixtures 14990-14995: the ring of the Lotka-Volterra benchmark as a
// level set with a way back that an inequality guards, at tensor order 3, and the van der Pol
// oscillators with hyperplanes in the principal axes, where the cut of a degenerate direction has
// ends that cross by rounding, with both kinds of step, an input and level set invariants.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/hybridAutomaton/reach_sound

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/algorithms/flow.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/oracle/hybrid_automaton.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::tensor::Expr;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The comparison ----------------------------------------------------------------------------------

/// The reach of the automaton against the oracle's, branch by branch; returns the branches.
std::size_t aux_compare(const std::string &name, const HybridAutomaton &HA,
                        const HybridReachProblem &problem, const alg::HybridStandard &alg) {
    const HybridReachSet mine = HA.reach(problem, alg);
    const std::vector<lean::HybridPolyBranch> theirs =
        lean::HybridAutomaton::reach_sound_poly(HA, problem, alg);
    test::oracle::check(name + " branches", int64_t(mine.branches.size()), int64_t(theirs.size()));
    std::size_t sets = 0;
    for (std::size_t b = 0; b < theirs.size() && b < mine.branches.size(); ++b) {
        const std::string at = name + " branch " + std::to_string(b);
        const ReachSet<Set> &R = mine.branches[b];
        test::oracle::check(at + ".location", R.location, theirs[b].location);
        test::oracle::check(at + ".parent", R.parent, theirs[b].parent.value_or(-1));
        test::oracle::check(at + ".sets", int64_t(R.time_interval.size()),
                            int64_t(theirs[b].sets.size()));
        // every set and its times
        for (std::size_t k = 0; k < theirs[b].sets.size() && k < R.time_interval.size(); ++k) {
            const std::string set = at + ".R[" + std::to_string(k) + "]";
            test::oracle::check_renamed(set, R.time_interval[k].as<PolyZonotope>(),
                                        theirs[b].sets[k]);
            for (const std::size_t end : {std::size_t(0), std::size_t(1)}) {
                test::oracle::check(set + ".time", R.time_interval_times[k][end],
                                    theirs[b].times[k][end]);
            }
        }
        sets += theirs[b].sets.size();
    }
    std::cout << "  " << name << ": " << theirs.size() << " branches, " << sets << " sets\n";
    return theirs.size();
}


// The automata ------------------------------------------------------------------------------------

Tensor aux_vec(const std::vector<double> &v) { return Tensor::from_data(v, {int64_t(v.size())}); }

/// The rows n'x <= d, or the hyperplane n'x = d.
Polytope aux_half(const std::vector<double> &n, double d) {
    return {aux_vec(n).expand_dims(0), aux_vec({d})};
}

Polytope aux_plane(const std::vector<double> &n, double d) {
    return {Tensor::zeros({0, int64_t(n.size())}), Tensor::zeros({0}), aux_vec(n).expand_dims(0),
            aux_vec({d})};
}

/// The Lotka-Volterra system with a clock, outside of a ring and inside, with a way back that the
/// inequality x1 <= 1 guards (fixtures 14990 and 14991).
HybridAutomaton aux_ring(bool back) {
    const NonlinearSys sys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &) {
            return std::vector<Expr>{3 * x[0] - 3 * x[0] * x[1], x[0] * x[1] - x[1], Expr(1.0)};
        },
        3, 1);
    const Expr ring = pow(Expr::var(0) - 1, 2) + pow(Expr::var(1) - 1, 2) - 0.025921000000000003;
    const LinearReset id(Tensor::eye(3), std::nullopt, Tensor::zeros({3}));
    Location outside("outside", LevelSet(-ring, 3, CompOp::le),
                     {Transition(LevelSet(-ring, 3, CompOp::eq), id, 1)}, sys);
    std::vector<Transition> way;
    if (back) {
        way.emplace_back(LevelSet({ring, Expr::var(0) - 1}, 3, {CompOp::eq, CompOp::le}), id, 0);
    }
    Location inside("inside", LevelSet(ring, 3, CompOp::le), way, sys);
    return HybridAutomaton("lotkaVolterra", {outside, inside});
}

/// The Lotka-Volterra ring at tensor order 3.
void rings() {
    const alg::Linearization lin{.taylor_terms = 3,
                                 .zonotope_order = 20,
                                 .tensor_order = 3,
                                 .error_order = 5,
                                 .intermediate_order = 20};
    const alg::HybridStandard a{.time_step = {0.022060606060606062}, .flow = {lin}};
    const HybridReachProblem problem{
        .initial_set = Zonotope(aux_vec({1.05, 1.155, 0.0}),
                                Tensor::from_data({0.0004999999999999449, 0.0, 0.0}, {1, 3})),
        .t_final = 0.05};
    test::check(aux_compare("ring", aux_ring(false), problem, a) == 2, "ring: the jump");
    HybridReachProblem longer = problem;
    longer.t_final = 0.07;
    test::check(aux_compare("ring back", aux_ring(true), longer, a) >= 2, "ring back: the jump");
}

/// A van der Pol oscillator left at the plane n'x = 0.55 into itself (fixtures 14993-14995), with
/// an input or a level set invariant.
HybridAutomaton aux_oscillator(bool input, bool level) {
    const int64_t m = input ? 1 : 0;
    const NonlinearSys sys(
        [input](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            const Expr f = (1.0 - pow(x[0], 2)) * x[1] - x[0];
            return std::vector<Expr>{x[1], input ? f + u[0] : f};
        },
        2, m);
    const std::vector<double> n{0.98, 0.73};
    const LinearReset halved(Tensor::from_data({1.0, 0.0, 0.0, -0.5}, {2, 2}), std::nullopt,
                             aux_vec({0.0, 0.25}));
    const Expr side = 0.55 - 0.98 * Expr::var(0) - 0.73 * Expr::var(1);
    const Region before =
        level ? Region(LevelSet(side, 2, CompOp::le)) : Region(aux_half({-0.98, -0.73}, -0.55));
    const Region after = level ? Region(LevelSet(Expr::var(0) - 9.0, 2, CompOp::lt))
                               : Region(aux_half({1.0, 0.0}, 9.0));
    return HybridAutomaton(
        "vanDerPol", {Location("before", before, {Transition(aux_plane(n, 0.55), halved, 1)}, sys),
                      Location("after", after, {}, sys)});
}

/// The oscillators with both steps, in the principal axes and the box.
void oscillators() {
    // a polynomial start set takes these steps also without a level set
    const HybridReachProblem problem{
        .initial_poly_set =
            PolyZonotope(Zonotope(aux_vec({1.5, -1.2}), Tensor::eye(2) * 0.010000000000000009)),
        .t_final = 0.08};
    using alg::Enclose;
    const alg::Linearization lin{.taylor_terms = 3, .zonotope_order = 10, .tensor_order = 2};
    const alg::Polynomialization poly{
        .taylor_terms = 3, .zonotope_order = 10, .red_factor = 0.0005};
    const std::vector<alg::FlowAlgorithm> steps{lin, poly};
    for (std::size_t i = 0; i < steps.size(); ++i) {
        for (const Enclose e : {Enclose::pca, Enclose::box}) {
            const alg::HybridStandard a{
                .time_step = {0.02}, .flow = {steps[i]}, .guard_intersect = alg::ZonoGirard{{e}}};
            const std::string name =
                std::string(i == 0 ? "lin" : "poly") + (e == Enclose::pca ? " pca" : " box");
            test::check(aux_compare(name, aux_oscillator(false, false), problem, a) == 2,
                        name + ": the crossing");
        }
        // an input set, and a level set as the invariant
        const alg::HybridStandard a{.time_step = {0.02},
                                    .flow = {steps[i]},
                                    .guard_intersect =
                                        alg::NondetGuard{{Enclose::box}, alg::CutBox::fm, 3}};
        HybridReachProblem input = problem;
        input.input_set = {Zonotope(aux_vec({0.0}), Tensor::from_data({0.01}, {1, 1}))};
        aux_compare("input " + std::to_string(i), aux_oscillator(true, false), input, a);
        aux_compare("level invariant " + std::to_string(i), aux_oscillator(false, true), problem,
                    a);
    }
    // a step that is shorter ends at the horizon
    HybridReachProblem shorter = problem;
    shorter.t_final = 0.075;
    aux_compare("shorter", aux_oscillator(false, false), shorter,
                {.time_step = {0.02}, .flow = {poly}, .guard_intersect = alg::ZonoGirard{}});
}

/// The two oscillators coupled by x5 of fixture 14992: two planes, one after the other.
void coupled() {
    const NonlinearSys sys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &) {
            return std::vector<Expr>{
                x[1], (1.0 - pow(x[0], 2)) * x[1] + x[4] * (x[2] - x[0]) - x[0], x[3],
                (1.0 - pow(x[2], 2)) * x[3] - x[4] * (x[2] - x[0]) - x[2], Expr(0.0)};
        },
        5, 1);
    const std::vector<double> n{0.9808, 0.7286, 0.9808, 0.7286, 0.0};
    const std::vector<double> m{-0.9808, -0.7286, -0.9808, -0.7286, 0.0};
    const LinearReset I(Tensor::eye(5));
    const HybridAutomaton HA(
        "coupled",
        {Location("first", aux_half(m, -0.9811), {Transition(aux_plane(m, -0.9811), I, 1)}, sys),
         Location("second", aux_half(n, 0.9811), {Transition(aux_plane(n, 0.9811), I, 2)}, sys),
         Location("third", aux_half({1.0, 0.0, 0.0, 0.0, 0.0}, 1000.0), {}, sys)});
    // the start box of the fixture
    const Tensor G = aux_vec({0.010000000000000009, 0.010000000000000009, 0.010000000000000009,
                              0.010000000000000009, 0.050000000000000044})
                         .expand_dims(-1)
                         .diag();
    const HybridReachProblem problem{
        .initial_poly_set = PolyZonotope(Zonotope(aux_vec({1.5, -1.2, 1.5, -1.2, 1.05}), G)),
        .t_final = 0.14};
    const alg::HybridStandard a{.time_step = {0.02},
                                .flow = {alg::Polynomialization{
                                    .taylor_terms = 3, .zonotope_order = 20, .red_factor = 0.0005}},
                                .guard_intersect = alg::ZonoGirard{{alg::Enclose::pca}}};
    // the second location is entered on its own guard: check_flow drops the jump back at once
    test::check(aux_compare("coupled", HA, problem, a) == 2, "coupled: one crossing");
    alg::HybridStandard unchecked = a;
    unchecked.check_flow = false;
    test::check(aux_compare("coupled, unchecked", HA, problem, unchecked) == 3,
                "coupled: the jump at once");
}

/// The sets of the guard tests split up to the depth 3, on the ring and the coupled oscillators.
void split_guard_tests() {
    const alg::Polynomialization poly{.taylor_terms = 3, .zonotope_order = 20};
    const alg::HybridStandard a{
        .time_step = {0.022060606060606062}, .flow = {poly}, .guard_split = 3};
    const HybridReachProblem problem{
        .initial_poly_set =
            PolyZonotope(Zonotope(aux_vec({1.05, 1.155, 0.0}),
                                  Tensor::from_data({0.0004999999999999449, 0.0, 0.0}, {1, 3}))),
        .t_final = 0.07};
    // TODO(pin): drop the catch once the pinned oracle has guardSplit
    try {
        test::check(aux_compare("ring split", aux_ring(true), problem, a) >= 2, "split: jumps");
    } catch (const Error &e) {
        if (std::string(e.what()).find("guardSplit") == std::string::npos) {
            throw;
        }
        std::cout << "  ring split skipped: the pinned oracle has no guardSplit\n";
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("hybridAutomaton.reachSoundPoly", [](test::oracle::Random & /*rnd*/) {
        rings();
        oscillators();
        coupled();
        split_guard_tests();
    });
    return test::finish("lean hybrid automaton reach sound over polynomial zonotopes");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
