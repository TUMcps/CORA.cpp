// test_hybrid_automaton_guard_maps - the guard intersections polytope, hyperplane_map and pancake
//
//   HAND       a flow of constant speed: the crossing is an affine image of the start, exact
//   STATED PROPERTY  the crossings of sampled runs of a spiral and of a nonlinear flow lie in the
//              enclosures, which are on the guard and not wide; CORA's hyperplaneMap leaves out
//              the crossings of the spiral below 0.588
//   PROPERTY   the sampled crossings of random flows lie in the enclosures of every method
//   ERROR      a flow parallel to the guard, a start on it, a guard that is no hyperplane, a linear
//              parametric flow, a set that does not pass

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   28-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// PROPERTY: hybridDynamics/@location/guardIntersect_hyperplaneMap.m
// PROPERTY: hybridDynamics/@location/guardIntersect_pancake.m
// PROPERTY: hybridDynamics/@location/guardIntersect_polytope.m
// CORA: hybridDynamics/@location/guardIntersect.m
// CORA: hybridDynamics/@location/guardIntersect_hyperplaneMap.m
// CORA: hybridDynamics/@location/guardIntersect_pancake.m
// CORA: hybridDynamics/@location/guardIntersect_polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hyperplane_map.h"
#include "cora/dynamics/hybrid_automaton/algorithms/pancake.h"
#include "cora/dynamics/hybrid_automaton/algorithms/polytope_guard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The automaton of the flow left of x1 = level (right with sign -1), which a run leaves there.
HybridAutomaton aux_automaton(const Flow &flow, double level, double sign) {
    const Polytope inside(Tensor({{sign, 0.0}}), vec({sign * level}));
    const Polytope guard(Tensor::zeros({0, 2}), Tensor::zeros({0}), Tensor({{1.0, 0.0}}),
                         vec({level}));
    const LinearReset stay(Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const Location first = std::visit(
        [&](const auto &f) { return Location("before", inside, {Transition(guard, stay, 1)}, f); },
        flow);
    const Location second("after", Polytope(Tensor({{0.0, 0.0}}), vec({1.0})), {},
                          LinearSys(Tensor({{0.0, 0.0}, {0.0, 0.0}}), Tensor({{0.0}, {0.0}})));
    return HybridAutomaton("crossing", {first, second});
}

/// The box of the set that enters the second location.
Interval aux_entered(const HybridAutomaton &HA, const HybridReachProblem &problem,
                     const alg::GuardIntersect &method, double time_step) {
    const HybridReachSet R =
        HA.reach(problem, alg::HybridStandard{.time_step = {time_step}, .guard_intersect = method});
    const bool proven = std::holds_alternative<alg::PolytopeGuard>(method) &&
                        std::holds_alternative<LinearSys>(HA.locations().front().flow());
    check(R.branches.size() == 2 && R.proven == proven,
          "one crossing, proven by the cut for a linear flow");
    return R.branches.at(1).time_point.front()->interval();
}

const std::vector<std::pair<std::string, alg::GuardIntersect>> &aux_methods() {
    static const std::vector<std::pair<std::string, alg::GuardIntersect>> methods{
        {"polytope", alg::PolytopeGuard{.box = alg::CutBox::cert}},
        {"polytope, pca",
         alg::PolytopeGuard{.enclose = {alg::Enclose::pca}, .box = alg::CutBox::cert}},
        {"hyperplane_map", alg::HyperplaneMap{}},
        {"hyperplane_map 10", alg::HyperplaneMap{.guard_order = 10}},
        {"pancake", alg::Pancake{}}};
    return methods;
}

/// x' = (1, 1/2) from a box: at x1 = 2, x2 = x2(0) + (2 - x1(0)) / 2 exactly.
void aux_constant_speed() {
    const HybridAutomaton HA = aux_automaton(NonlinearSys(
                                                 [](const std::vector<tensor::Expr> &) {
                                                     return std::vector<tensor::Expr>{
                                                         tensor::Expr(1.0), tensor::Expr(0.5)};
                                                 },
                                                 2),
                                             2, 1);
    const HybridReachProblem problem{
        .initial_set = Zonotope(vec({0.0, 0.0}), Tensor({{0.2, 0.0}, {0.0, 0.1}})), .t_final = 3};
    const Interval I = aux_entered(HA, problem, alg::HyperplaneMap{}, 0.1);
    check(close(I.inf(), {2.0, 0.8}) && close(I.sup(), {2.0, 1.2}), "the map is exact");
}

/// The smallest and the largest x2 where the sampled runs of the flow meet x1 = level.
std::pair<double, double> aux_crossings(const NonlinearSys &sys, const HybridReachProblem &problem,
                                        double level) {
    Rng rng(4);
    const int64_t N = 400;
    SimulationProblem runs{.initial_state = problem.initial_set->rand_point(N, "extreme", rng),
                           .t_final = 1.5};
    if (!problem.input_set.empty()) {
        runs.input = problem.input_set.front().rand_point(N, "extreme", rng);
    }
    const std::vector<double> x =
        sys.simulate(runs, alg::RungeKutta4{.time_step = 0.001}).x()->data();
    const std::size_t K = x.size() / (2 * std::size_t(N));
    double low = 1e9, high = -1e9;
    for (std::size_t r = 0; r < std::size_t(N); ++r) {
        const double *run = &x[2 * K * r];
        for (std::size_t k = 0; k + 1 < K; ++k) {
            // the first step across, between its ends
            const double a = run[2 * k] - level, b = run[2 * k + 2] - level;
            if (a * b <= 0) {
                const double y = run[2 * k + 1] + a / (a - b) * (run[2 * k + 3] - run[2 * k + 1]);
                low = std::min(low, y);
                high = std::max(high, y);
                break;
            }
        }
    }
    return {low, high};
}

/// Every method holds the sampled crossings, on the guard, and is at most `factor` times as wide.
void aux_holds_runs(const HybridAutomaton &HA, const NonlinearSys &sys,
                    const HybridReachProblem &problem, double level, double dt, double factor) {
    const auto [low, high] = aux_crossings(sys, problem, level);
    for (const auto &[name, method] : aux_methods()) {
        const Interval I = aux_entered(HA, problem, method, dt);
        const std::vector<double> inf = I.inf().data(), sup = I.sup().data();
        check(inf[1] <= low + 1e-6 && sup[1] >= high - 1e-6, name + ": holds the runs");
        check(std::abs(inf[0] - level) < 1e-9 && std::abs(sup[0] - level) < 1e-9,
              name + ": on the guard");
        check(sup[1] - inf[1] <= factor * (high - low), name + ": not wide");
    }
}

/// The spiral and a nonlinear flow with an input.
void aux_flows() {
    // the runs cross from 0.536 to 1.264, CORA encloses them by [0.588, 1.311]
    const LinearSys spiral(Tensor({{-1.0, -4.0}, {4.0, -1.0}}));
    const NonlinearSys same(
        [](const std::vector<tensor::Expr> &x) {
            return std::vector<tensor::Expr>{-1.0 * x[0] - 4.0 * x[1], 4.0 * x[0] - x[1]};
        },
        2);
    const HybridReachProblem turn{
        .initial_set = Zonotope(vec({2.0, 1.0}), Tensor({{0.15, 0.0}, {0.075, 0.15}})),
        .t_final = 2};
    aux_holds_runs(aux_automaton(spiral, -1, -1), same, turn, -1, 0.02, 2.1);
    // x1' = 1 + x2^2 / 4 + u, x2' = -x1 x2
    const NonlinearSys curved(
        [](const std::vector<tensor::Expr> &x, const std::vector<tensor::Expr> &u) {
            return std::vector<tensor::Expr>{1.0 + 0.25 * x[1] * x[1] + u[0], -1.0 * x[0] * x[1]};
        },
        2, 1);
    const HybridReachProblem bend{.initial_set =
                                      Zonotope(vec({0.0, 1.0}), Tensor({{0.05, 0.0}, {0.0, 0.05}})),
                                  .t_final = 2,
                                  .input_set = {Zonotope(vec({0.0}), Tensor({{0.02}}))}};
    aux_holds_runs(aux_automaton(curved, 1, 1), curved, bend, 1, 0.02, 3);
}

/// Random flows x1' = a + b x2^2, x2' = c x2 + d through the guard x1 = 1.
void aux_random_flows() {
    Rng rng(4);
    for (int seed = 1; seed <= 6; ++seed) {
        const double a = rng.uniform(0.8, 1.5), b = rng.uniform(-0.15, 0.15);
        const double c = rng.uniform(-0.6, 0.6), d = rng.uniform(-0.5, 0.5);
        const NonlinearSys flow(
            [a, b, c, d](const std::vector<tensor::Expr> &x) {
                return std::vector<tensor::Expr>{a + b * x[1] * x[1], c * x[1] + d};
            },
            2);
        const HybridReachProblem problem{
            .initial_set = Zonotope(vec({0.0, rng.uniform(-0.8, 0.8)}),
                                    Tensor({{rng.uniform(0.02, 0.1), 0.02}, {0.0, 0.1}})),
            .t_final = 2.5};
        test::run_case("flow " + std::to_string(seed), [&] {
            aux_holds_runs(aux_automaton(flow, 1, 1), flow, problem, 1, 0.02, 4);
        });
    }
}

/// What the two maps refuse.
void aux_refused() {
    const auto refuses = [](const HybridAutomaton &HA, const Zonotope &X0,
                            const alg::GuardIntersect &method) {
        return test::raises(
            [&] {
                HA.reach({.initial_set = X0, .t_final = 1},
                         alg::HybridStandard{.time_step = {0.05}, .guard_intersect = method});
            },
            Error::not_supported);
    };
    // x1' = x2 with x2 of both signs: some runs turn back before the guard
    const HybridAutomaton turns = aux_automaton(LinearSys(Tensor({{0.0, 1.0}, {0.0, 0.0}})), 1, 1);
    const Zonotope both(vec({0.8, 0.5}), Tensor({{0.0, 1.0}}));
    check(refuses(turns, both, alg::HyperplaneMap{}) && refuses(turns, both, alg::Pancake{}),
          "refused: runs that do not cross");
    const Zonotope on(vec({1.0, 1.0}), Tensor({{0.1, 0.0}}));
    check(refuses(turns, on, alg::HyperplaneMap{}) && refuses(turns, on, alg::Pancake{}),
          "refused: a start on the guard");
    // a guard given by an inequality
    const Location half("half", Polytope(Tensor({{1.0, 0.0}}), vec({1.0})),
                        {Transition(Polytope(Tensor({{-1.0, 0.0}}), vec({-1.0})),
                                    LinearReset(Tensor({{1.0, 0.0}, {0.0, 1.0}})), 0)},
                        LinearSys(Tensor({{0.0, 1.0}, {0.0, 0.0}})));
    check(refuses(HybridAutomaton("half", {half}), Zonotope(vec({0.5, 1.0}), Tensor({{0.1, 0.0}})),
                  alg::Pancake{}),
          "refused: a guard that is no hyperplane");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    aux_constant_speed();
    aux_flows();
    aux_random_flows();
    aux_refused();
    // the option of a method out of its range
    const HybridAutomaton HA = aux_automaton(LinearSys(Tensor({{0.0, 1.0}, {0.0, 0.0}})), 1, 1);
    const HybridReachProblem problem{.initial_set = Zonotope(vec({0.0, 1.0}), Tensor({{0.1, 0.0}})),
                                     .t_final = 2};
    check(test::raises([&] { aux_entered(HA, problem, alg::Pancake{.steps = 0}, 0.1); },
                       Error::wrong_value),
          "refused: no steps");
    // the same without the checks
    ChecksScope off(false);
    check(close(aux_entered(HA, problem, alg::HyperplaneMap{}, 0.1).sup(), {1.0, 1.0}, 1e-6),
          "valid with checks off");
    return test::finish("hybrid automaton guard maps");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
