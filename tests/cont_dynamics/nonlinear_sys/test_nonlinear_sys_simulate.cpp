// test_nonlinear_sys_simulate - nonlinearSys simulate: exact on a linear system, and its limits

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@nonlinearSys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The harmonic oscillator x' = (x2, -x1) has the solution (cos t, -sin t) from (1, 0).
void follows_the_harmonic_oscillator(const std::string &b) {
    const NonlinearSys sys(
        [](const std::vector<Expr> &x) { return std::vector<Expr>{x[1], -x[0]}; }, 2);
    const std::vector<Tensor> x =
        sys.simulate({.initial_state = Tensor({{1.0, 0.0}, {0.0, 1.0}}), .t_final = 2.0},
                     alg::RungeKutta4{.time_step = 0.1})
            .points();
    check(x.size() == 21, b + ": ceil(2.0 / 0.1) + 1 time points");
    double worst = 0;
    for (std::size_t k = 0; k < x.size(); ++k) {
        const double t = 0.1 * double(k);
        const std::vector<double> d = x[k].data(); // rows the two start points, columns (x1, x2)
        worst = std::max({worst, std::abs(d[0] - std::cos(t)), std::abs(d[1] + std::sin(t)),
                          std::abs(d[2] - std::sin(t)), std::abs(d[3] - std::cos(t))});
    }
    check(worst < 1e-9, b + ": a trajectory differs from the solution by " + std::to_string(worst));
}

/// The van der Pol oscillator settles on its limit cycle: x1 stays within about [-2.1, 2.1].
void van_der_pol_stays_on_its_limit_cycle(const std::string &b) {
    const NonlinearSys sys(
        [](const std::vector<Expr> &x) {
            return std::vector<Expr>{x[1], (1 - x[0] * x[0]) * x[1] - x[0]};
        },
        2);
    const std::vector<Tensor> x =
        sys.simulate({.initial_state = Tensor({{1.4, 2.3}}), .t_final = 20.0},
                     alg::RungeKutta4{.time_step = 0.05})
            .points();
    double amplitude = 0;
    for (std::size_t k = x.size() / 2; k < x.size(); ++k) {
        amplitude = std::max(amplitude, std::abs(x[k].data()[0]));
    }
    check(amplitude > 1.9 && amplitude < 2.2,
          b + ": the amplitude is " + std::to_string(amplitude));
}

/// Without a time_step the trajectory holds every integration step and ends at t_final; with one it
/// is the sampled trajectory, unchanged, and both agree at the sampling times.
void dense_output_is_every_integration_step(const std::string &b) {
    const NonlinearSys sys(
        [](const std::vector<Expr> &x) { return std::vector<Expr>{x[1], -x[0]}; }, 2);
    const SimulationProblem problem{.initial_state = Tensor({{1.0, 0.0}}), .t_final = 2.0};
    const Trajectory dense = sys.simulate(problem, alg::RungeKutta4{});
    const Trajectory sampled = sys.simulate(problem, alg::RungeKutta4{.time_step = 0.1});
    // every integration step of at most max_step, the last one at t_final
    check(dense.num_steps() == 2001, b + ": 2.0 / 1e-3 steps and the start point");
    check(dense.num_steps() > sampled.num_steps(), b + ": more points than sampled");
    check(std::abs(dense.t().back() - 2.0) < 1e-12, b + ": the final time is t_final");
    bool monotone = true;
    for (std::size_t k = 1; k < dense.t().size(); ++k) {
        monotone = monotone && dense.t()[k] > dense.t()[k - 1];
    }
    check(monotone, b + ": the times increase");
    check(dense.t().size() == std::size_t(dense.num_steps()), b + ": a time per point");
    // the sampled points are the dense ones at the sampling times (the steps are the same here)
    bool agree = true;
    for (int64_t k = 0; k < sampled.num_steps(); ++k) {
        agree = agree && test::close(sampled.points_at(k), dense.points_at(100 * k), 1e-9);
    }
    check(agree, b + ": the sampled points are the dense ones at the sampling times");
    // an explicit time_step is the sampled trajectory as before: 21 points at k * 0.1
    check(sampled.num_steps() == 21 && std::abs(sampled.t().back() - 2.0) < 1e-12,
          b + ": the sampled trajectory is unchanged");
    // a coarser integrator (steps of 0.1 / 4) agrees up to its tolerance
    const Trajectory coarse =
        sys.simulate(problem, alg::RungeKutta4{.time_step = 0.1, .max_step = 0.03});
    bool near = true;
    for (int64_t k = 0; k < coarse.num_steps(); ++k) {
        near = near && test::close(coarse.points_at(k), dense.points_at(100 * k), 1e-6);
    }
    check(near, b + ": a coarser integrator agrees up to its tolerance");
}

void wrong_arguments_are_described(const std::string &b) {
    const NonlinearSys sys(
        [](const std::vector<Expr> &x) { return std::vector<Expr>{x[1], -x[0]}; }, 2);
    check(test::throws([&] {
              // a start point of the wrong dimension
              sys.simulate({.initial_state = Tensor({{1.0, 0.0, 1.0}}), .t_final = 1.0},
                           alg::RungeKutta4{.time_step = 0.1});
          }),
          b + ": a start point of the wrong dimension");
    check(test::throws([&] {
              sys.simulate({.initial_state = Tensor({{1.0, 0.0}}), .t_final = 1.0},
                           alg::RungeKutta4{.time_step = -0.1});
          }),
          b + ": a negative time step");
    check(test::throws([] { NonlinearSys([](const std::vector<Expr> &x) { return x; }, 0); }),
          "no states");
    check(test::throws([] {
              NonlinearSys([](const std::vector<Expr> &x) { return std::vector<Expr>{x[0]}; }, 2);
          }),
          "too few components");
}

/// An input is refused (no inputs); with the checks off the trajectory is the same.
void checks_and_their_switch() {
    const NonlinearSys sys = NonlinearSys(
        [](const std::vector<Expr> &x) {
            {
                return std::vector<Expr>{{x[1], -x[0]}};
            }
        },
        2);
    const Tensor x0({{1.0, 0.0}});
    const Tensor u = test::vec({0.0});
    check(test::raises(
              [&] {
                  sys.simulate({.initial_state = x0, .input = u, .t_final = 1},
                               alg::RungeKutta4{.time_step = 0.1});
              },
              Error::not_supported),
          "simulate: an input");
    const SimulationProblem problem{.initial_state = x0, .t_final = 1};
    const Tensor on = sys.simulate(problem, alg::RungeKutta4{.time_step = 0.1}).points().back();
    ChecksScope off(false);
    // the same with the checks off
    check(test::close(sys.simulate(problem, alg::RungeKutta4{.time_step = 0.1}).points().back(), on,
                      0),
          "simulate: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        follows_the_harmonic_oscillator(b);
        van_der_pol_stays_on_its_limit_cycle(b);
        dense_output_is_every_integration_step(b);
        wrong_arguments_are_described(b);
    });
    checks_and_their_switch();
    return test::finish("nonlinearSys simulate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
