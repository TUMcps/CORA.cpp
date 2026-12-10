// test_nonlinear_sys_simulate_random - nonlinearSys simulate_random: points of the set, repeatable

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/simulateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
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

/// The problem is the one reach takes; the generator and the sampling step are optional: a fresh
/// Rng(kSeed) and t_final / 100.
void problem_of_reach_and_defaults() {
    const Zonotope X0(Tensor({1.0, 2.0}), Tensor({{0.1, 0.0}, {0.0, 0.2}}));
    const ReachProblem<> problem{.initial_set = X0, .t_final = 0.5};
    cora::Rng fresh(kSeed);
    const Tensor given = decay()
                             .simulate_random(problem, alg::RungeKutta4{.time_step = 0.1}, 3, fresh)
                             .points()
                             .back();
    check(
        test::close(
            decay().simulate_random(problem, alg::RungeKutta4{.time_step = 0.1}, 3).points().back(),
            given, 0.0),
        "simulate_random: no generator is a fresh Rng(kSeed)");
    // 100 samples over the horizon, from the default algorithm or a time_step left at 0
    const Trajectory by_default = decay().simulate_random(problem, 3);
    check(by_default.points().size() == 101, "simulate_random: t_final / 100 by default");
    check(test::close(by_default.points().back(),
                      decay().simulate_random(problem, alg::RungeKutta4{}, 3).points().back(), 0.0),
          "simulate_random: a time_step of 0 is the default");
    cora::Rng again(kSeed);
    check(test::close(by_default.points().back(),
                      decay().simulate_random(problem, 3, again).points().back(), 0.0),
          "simulate_random: the default algorithm with a generator");
    // a field that is not used is refused
    ReachProblem<> unused = problem;
    unused.input = Tensor({1.0});
    check(test::raises([&] { decay().simulate_random(unused, 3); }, Error::not_supported),
          "simulate_random: input is not used");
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
    const ReachProblem<sets::Set> problem{
        .initial_set = Set(Zonotope(Tensor({1.0, 1.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}))),
        .t_final = 1};
    cora::Rng rng(6), again(6);
    check(test::raises(
              [&] { sys.simulate_random(problem, alg::RungeKutta4{.time_step = 0.1}, 0, rng); },
              Error::wrong_value),
          "simulate_random: no samples");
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
    problem_of_reach_and_defaults();
    checks_and_their_switch();
    return test::finish("nonlinearSys simulate_random");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
