// test_linear_sys_simulate_inputs - linear_sys simulate and simulate_random with constant inputs:
//
// exact against the closed form, one input per trajectory, and the errors

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/linear_sys_testing.h"
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h" // IWYU pragma: keep
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::throws;
using namespace test::lin;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x(t) = e^{At} x0 + A^{-1} (e^{At} - I) B u for an invertible A.
void follows_the_closed_form(const std::string &b) {
    const Eigen::MatrixXd A = oscillator3();
    Eigen::MatrixXd B(3, 2), x0(4, 3), u(4, 2); // the points and inputs as rows
    B << 1, 0, 0.5, -1, 0, 0.3;
    x0 << 1, 0, 0.3, 0, 1, -0.2, -1, 0.2, 1, 0.5, -0.5, 0;
    u << 0.4, -0.2, -1, 0.5, 0, 1, 2, 0;
    const double dt = 0.15;
    const std::vector<Tensor> x =
        LinearSys(tensor_of(A), tensor_of(B))
            .simulate({.initial_state = tensor_of(x0), .input = tensor_of(u), .t_final = 1.0},
                      alg::Exact{.time_step = dt})
            .points();

    check(x.size() == 8, b + ": ceil(1.0 / 0.15) + 1 time points");
    check(close(x[0], tensor_of(x0)), b + ": the start is the start");
    double worst = 0.0;
    for (std::size_t k = 0; k < x.size(); ++k) {
        const Eigen::MatrixXd E = (A * dt * double(k)).exp();
        const Eigen::MatrixXd exact =
            (E * x0.transpose() +
             A.inverse() * (E - Eigen::MatrixXd::Identity(3, 3)) * B * u.transpose())
                .transpose();
        worst = std::max(worst, (host_of(x[k]) - exact).cwiseAbs().maxCoeff());
    }
    // the trajectory agrees with the closed form
    check(worst < 1e-12,
          b + ": a trajectory differs from the closed form by " + std::to_string(worst));
}

/// x' = -x + u from 0 with u = 1 is 1 - e^{-t}; a single input vector serves every trajectory.
void one_input_serves_all_trajectories(const std::string &b) {
    const LinearSys sys(Tensor({{-1.0}}), Tensor({{1.0}}));
    const std::vector<Tensor> x = sys.simulate({.initial_state = Tensor({{0.0}, {0.0}, {0.0}}),
                                                .input = test::vec({1.0}),
                                                .t_final = 2.0},
                                               alg::Exact{.time_step = 0.5})
                                      .points();
    for (std::size_t k = 0; k < x.size(); ++k) {
        check(close(x[k], std::vector<double>(3, 1 - std::exp(-0.5 * double(k))), 1e-12),
              b + ": 1 - e^{-t} at step " + std::to_string(k));
    }
}

/// simulate_random draws the start points and then the inputs from the same generator.
void random_inputs_come_from_the_set(const std::string &b) {
    const Tensor A = tensor_of(oscillator3());
    const Tensor B = Tensor::from_data({1, 0, 0.5, -1, 0, 0.3}, {3, 2});
    const LinearSys sys(A, B);
    const Zonotope X0(test::vec({1, 0, 0}), 0.1 * Tensor::eye(3));
    const Zonotope U(test::vec({0.5, -0.5}), 0.2 * Tensor::eye(2));

    // the runs of simulate_random, and the same draws made by hand
    cora::Rng rng(3), same(3);
    const std::vector<Tensor> x =
        sys.simulate_random({.initial_set = X0, .input_set = U, .t_final = 0.5},
                            alg::Exact{.time_step = 0.1}, 7, rng)
            .points();
    const Tensor x0 = X0.rand_point(7, same);
    const std::vector<Tensor> y =
        sys.simulate({.initial_state = x0, .input = U.rand_point(7, same), .t_final = 0.5},
                     alg::Exact{.time_step = 0.1})
            .points();
    check(x.size() == y.size() && close(x.back(), y.back(), 1e-14),
          b + ": simulate_random with inputs");
    check(x[0].shape() == std::vector<int64_t>({7, 3}), b + ": one trajectory per point");
}

void reports_errors(const std::string &b) {
    const Tensor A = tensor_of(oscillator3());
    const Tensor B = Tensor::from_data({1, 0, 0.5, -1, 0, 0.3}, {3, 2});
    // an input of the wrong dimension is refused
    const Tensor x0 = Tensor::zeros({4, 3});
    check(throws([&] {
              LinearSys(A).simulate(
                  {.initial_state = x0, .input = Tensor::zeros({4, 2}), .t_final = 0.5},
                  alg::Exact{.time_step = 0.1});
          }),
          b + ": inputs without B are refused");
    check(throws([&] {
              LinearSys(A, B).simulate(
                  {.initial_state = x0, .input = Tensor::zeros({3, 2}), .t_final = 0.5},
                  alg::Exact{.time_step = 0.1});
          }),
          b + ": one input per trajectory, or one for all");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        follows_the_closed_form(b);
        one_input_serves_all_trajectories(b);
        random_inputs_come_from_the_set(b);
        reports_errors(b);
    });
    return test::finish("linear_sys simulate (inputs)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
