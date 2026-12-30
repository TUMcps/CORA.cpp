// test_lean_checks_dae - the states of a simulated differential-algebraic system
//
// NonlinDASys::simulate integrates with a Runge-Kutta method, which proves nothing. The reachable
// sets of NonlinDASys::reach from the same start point are CORALean's bit for bit
// (contDynamics/nonlinDASys/reach); the oracle decides exactly that every point of the set at a
// sample time is within the tolerance of the simulated state (global.checkGuardCut without a
// hyperplane, a = 0, with the state as the claimed set).

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@nonlinDASys/simulate.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "check_testing.h"
#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using tensor::Expr;
namespace oracle = test::oracle;
using namespace test::oracle::check_answer;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kStep = 1.0 / 32;
constexpr int64_t kSteps = 16;
/// The tolerance on a state of a simulation.
constexpr double kStateTol = 1e-3;

/// Whether every point of the set is within the tolerance of the state x.
bool aux_near(const Zonotope &R, const std::vector<double> &x) {
    const Json set = Json::object().set("c", vec(R.center())).set("G", rows(R.generators()));
    return verdict("global.checkGuardCut", Json::object()
                                               .set("n", Json(int64_t(x.size())))
                                               .set("a", vec(std::vector<double>(x.size(), 0.0)))
                                               .set("d", num(0.0))
                                               .set("c", vec(x))
                                               .set("G", Json::array())
                                               .set("sets", Json::array().push(set))
                                               .set("tol", num(kStateTol)));
}

/// The simulated states from x0 are near the sets of reach from x0; moved ones are not.
void aux_run(const std::string &name, const NonlinDASys &sys, double x0, double y_guess, double u) {
    const Trajectory T = sys.simulate(Tensor({x0}), Tensor({y_guess}), Tensor({u}),
                                      double(kSteps) * kStep, alg::RungeKutta4{.time_step = kStep});
    ReachProblem<> problem;
    problem.initial_set = Zonotope(Tensor({x0}), Tensor::zeros({0, 1}));
    problem.y0_guess = Tensor({y_guess});
    problem.input = Tensor({u});
    problem.t_final = double(kSteps) * kStep;
    const ReachSet<> R = sys.reach(problem, alg::DaeLinearization{.time_step = kStep});
    test::check(R.time_point.size() == std::size_t(kSteps) + 1, name + ": a set per sample");
    for (int64_t k = 0; k <= kSteps && std::size_t(k) < R.time_point.size(); ++k) {
        const std::string what = name + ", sample " + std::to_string(k);
        const double x = T.points_at(k).reshape({1}).item();
        test::check(aux_near(R.time_point[std::size_t(k)], {x}), what + ": near the state");
        test::check(!aux_near(R.time_point[std::size_t(k)], {x + 0.01}),
                    what + ": not a moved one");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("global.checkGuardCut")) {
        return test::finish("lean checks of DAE runs");
    }
    oracle::run("global.checkGuardCut", [](oracle::Random &) {
        // x' = -x + y with y = x / 2 + u
        const NonlinDASys linear(
            [](const std::vector<Expr> &x, const std::vector<Expr> &y, const std::vector<Expr> &) {
                return std::vector<Expr>{-1.0 * x[0] + y[0]};
            },
            [](const std::vector<Expr> &x, const std::vector<Expr> &y, const std::vector<Expr> &u) {
                return std::vector<Expr>{y[0] - 0.5 * x[0] - u[0]};
            },
            1, 1, 1);
        aux_run("linear constraint", linear, 1.0, 0.0, 0.25);
        // x' = -x + y with y + y^3 / 8 = x + u
        const NonlinDASys cubic(
            [](const std::vector<Expr> &x, const std::vector<Expr> &y, const std::vector<Expr> &) {
                return std::vector<Expr>{-1.0 * x[0] + y[0]};
            },
            [](const std::vector<Expr> &x, const std::vector<Expr> &y, const std::vector<Expr> &u) {
                return std::vector<Expr>{y[0] + 0.125 * y[0] * y[0] * y[0] - x[0] - u[0]};
            },
            1, 1, 1);
        aux_run("cubic constraint", cubic, 0.5, 0.5, 0.125);
    });
    return test::finish("lean checks of DAE runs");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
