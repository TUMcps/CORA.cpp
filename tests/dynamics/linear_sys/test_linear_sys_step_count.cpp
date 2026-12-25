// test_linear_sys_step_count - horizons that a run would cover by no step
//
// A run without a step would hold its initial set alone, which proves any safe set that holds the
// start: x1' = 1 from 0 leaves x1 <= 0.5 before t = 1, whatever the step size.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "../hybrid_automaton/hybrid_testing.h"
#include "cora/dynamics/dynamics/algorithms/runge_kutta4.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/zono_girard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/linear_sys/algorithms/decomposition.h"
#include "cora/dynamics/linear_sys/algorithms/krylov.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/algorithms/wrapping_free.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization_adaptive.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "testing.h"

#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;


// ===========================================  MAIN  =========================================== //

int main() {
    const Zonotope X0(Tensor({0.0, 0.0}), Tensor::eye(2) * 0.01);
    const LinearSys sys(Tensor::zeros({2, 2}), Tensor::zeros({2, 1}));
    const NonlinearSys non(
        [](const std::vector<tensor::Expr> &x, const std::vector<tensor::Expr> &) {
            return std::vector<tensor::Expr>{x[1] * 0.0 + 1.0, x[1] * 0.0};
        },
        2, 0);
    const ReachProblem<> unit{.initial_set = X0, .t_final = 1.0};

    // 1. 1e10 steps: an error of every algorithm, not a run of no step
    const double dt = 1e-10;
    alg::Decomposition blocks;
    blocks.time_step = dt;
    blocks.partition = {{0, 1}};
    alg::Linearization lin;
    lin.time_step = dt;
    test::check(test::throws([&] { sys.reach(unit, alg::Standard{.time_step = dt}); }), "standard");
    test::check(test::throws([&] { sys.reach(unit, alg::WrappingFree{.time_step = dt}); }),
                "wrappingFree");
    test::check(test::throws([&] { sys.reach(unit, alg::Krylov{.time_step = dt}); }), "krylov");
    test::check(test::throws([&] { sys.reach(unit, blocks); }), "decomposition");
    test::check(test::throws([&] { non.reach(unit, lin); }), "linearization");

    // a hybrid automaton whose steps are not the proven ones counts the steps of a location
    alg::HybridStandard hybrid;
    hybrid.time_step = {dt};
    hybrid.flow = {alg::WrappingFree{}};
    hybrid.guard_intersect = alg::ZonoGirard{};
    const HybridReachProblem drop{.initial_set = X0, .t_final = 1.0};
    test::check(test::throws([&] { test::hybrid::ball().reach(drop, hybrid); }), "hybrid");

    // max_step past int or far above time_step, and a too fine grid: each once kept the start
    const auto simulate = [&](double max_step) {
        alg::RungeKutta4 rk4;
        rk4.time_step = 0.5;
        rk4.max_step = max_step;
        return non.simulate({.initial_state = Tensor({{0.0, 0.0}}), .t_final = 1.0}, rk4);
    };
    test::check(test::throws([&] { simulate(1e-10); }), "simulate: too many substeps");
    test::check(simulate(1e10).x()->data().at(4) == 1.0, "simulate: a large max_step");
    const Trajectory line(std::nullopt, Tensor({{0.0}, {1.0}}), std::nullopt, {0.0, 1.0});
    test::check(test::throws([&] { line.uniform_time_step(1e-19); }), "uniform_time_step");

    // 2. the adaptive algorithm ends at 1e-12: it raises instead of taking no step
    const ReachProblem<> tiny{.initial_set = X0, .t_final = 1e-13};
    test::check(test::throws([&] { non.reach(tiny, alg::LinearizationAdaptive{}); }), "adaptive");

    // 3. a reach set without a set satisfies no specification
    const specification::Specification safe =
        specification::Specification::safe_set(Polytope(Tensor({{1.0, 0.0}}), Tensor({0.5})));
    test::check(!safe.check(ReachSet<Zonotope>{}), "a reach set without a set");
    return test::finish("linear sys step count");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
