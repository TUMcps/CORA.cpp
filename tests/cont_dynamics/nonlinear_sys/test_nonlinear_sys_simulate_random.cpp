// test_nonlinear_sys_simulate_random - nonlinearSys simulate_random: points of the set, repeatable

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/simulateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

NonlinearSys decay() {
    return NonlinearSys(
        [](const std::vector<Expr> &x) { return std::vector<Expr>{-x[0], -2 * x[1]}; }, 2);
}

void the_start_points_lie_in_the_set_and_repeat(const std::string &b) {
    const Zonotope X0(Tensor({1.0, 2.0}), Tensor({{0.1, 0.0}, {0.0, 0.2}}));
    cora::Rng first(3), second(3);
    // the same seed gives the same points, which lie in the set
    const std::vector<Tensor> a = decay()
                                      .simulate_random({.initial_set = X0, .t_final = 0.5},
                                                       alg::RungeKutta4{.time_step = 0.1}, 6, first)
                                      .points();
    const std::vector<Tensor> c =
        decay()
            .simulate_random({.initial_set = X0, .t_final = 0.5},
                             alg::RungeKutta4{.time_step = 0.1}, 6, second)
            .points();
    check(a.size() == 6 && a[0].shape() == std::vector<int64_t>({6, 2}), b + ": six rows");
    check(test::close(a.back(), c.back(), 0.0), b + ": the same seed gives the same points");
    const std::vector<double> start = a[0].data();
    bool inside = true;
    for (int j = 0; j < 6; ++j) {
        inside = inside && std::abs(start[2 * j] - 1.0) <= 0.1 &&
                 std::abs(start[2 * j + 1] - 2.0) <= 0.2;
    }
    check(inside, b + ": the start points are points of the set");
}

/// No points are refused; with the checks off the draw is the same.
void checks_and_their_switch() {
    const NonlinearSys sys = NonlinearSys(
        [](const std::vector<Expr> &x) {
            {
                return std::vector<Expr>{{x[1], -x[0]}};
            }
        },
        2);
    const RandomSimulationProblem problem{
        .initial_set = Set(Zonotope(Tensor({1.0, 1.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}))),
        .t_final = 1};
    cora::Rng rng(6), again(6);
    check(test::raises(
              [&] { sys.simulate_random(problem, alg::RungeKutta4{.time_step = 0.1}, 0, rng); },
              Error::wrong_value),
          "simulate_random: no points");
    const Tensor on =
        sys.simulate_random(problem, alg::RungeKutta4{.time_step = 0.1}, 2, rng).points().back();
    ChecksScope off(false);
    // the same with the checks off
    check(test::close(sys.simulate_random(problem, alg::RungeKutta4{.time_step = 0.1}, 2, again)
                          .points()
                          .back(),
                      on, 0),
          "simulate_random: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(
        [](const std::string &b) { the_start_points_lie_in_the_set_and_repeat(b); });
    checks_and_their_switch();
    return test::finish("nonlinearSys simulate_random");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
