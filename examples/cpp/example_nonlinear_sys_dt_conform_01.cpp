// example_nonlinear_sys_dt_conform_01 - conformance synthesis of a pendulum, with outliers
//
// A damped pendulum, sampled every 0.1, measures its angle and the product of angle and velocity.
// Test cases are simulated from initial states and inputs perturbed within sets unknown to the
// synthesis; two test cases are corrupted. conform scales the sets of an estimate so that the
// output sets of the system linearized along every test case hold its measurements: first with
// every test case (the corrupted ones blow up the sets), then with two outliers found by the
// search, and with the Frobenius cost. With --long there are more test cases and realizations.
//
// Syntax:
//           build/examples/cpp/example_nonlinear_sys_dt_conform_01 [--long]
//
// Outputs:
//           the cost, the outliers and the time of every synthesis
//
// See also: example_linear_sys_dt_conform_01_pedestrian, example_hybrid_automaton_identify_01

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    const bool long_run = argc > 1 && std::string(argv[1]) == "--long";
    const int64_t M = long_run ? 40 : 16, S = long_run ? 20 : 3, K = 10;
    const double dt = 0.1;
    Rng rng(0);


    // System Dynamics -------------------------------------------------------------------------

    const NonlinearSysDT sys(
        [&](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[0] + dt * x[1],
                                     x[1] + dt * (-sin(x[0]) - 0.2 * x[1] + u[0])};
        },
        2, 1, dt,
        [](const std::vector<Expr> &x, const std::vector<Expr> &) {
            return std::vector<Expr>{x[0], x[0] * x[1]};
        },
        2);


    // Test Suite ------------------------------------------------------------------------------

    // nominal initial states and inputs; the samples perturbed by up to 0.05 and 0.02
    const Tensor x0 = Zonotope(Tensor::zeros({2}), Tensor::eye(2) * 0.5).rand_point(M, rng);
    const Tensor u = Zonotope(Tensor::zeros({1}), Tensor::eye(1) * 0.3)
                         .rand_point(M * K, rng)
                         .reshape(Shape{M, K, 1});
    std::vector<Tensor> samples;
    for (int64_t s = 0; s < S; ++s) {
        const Tensor xs =
            x0 + Zonotope(Tensor::zeros({2}), Tensor::eye(2) * 0.05).rand_point(M, rng);
        const Tensor us = u + Zonotope(Tensor::zeros({1}), Tensor::eye(1) * 0.02)
                                  .rand_point(M * K, rng)
                                  .reshape(Shape{M, K, 1});
        std::vector<Tensor> signal;
        signal.reserve(std::size_t(K));
        for (int64_t k = 0; k < K; ++k) {
            signal.push_back(us.slice(1, k, k + 1).squeeze(1));
        }
        const Trajectory run = sys.simulate({.initial_state = xs,
                                             .t_final = double(K - 1) * dt,
                                             .input_signal = signal,
                                             .with_output = true});
        samples.push_back(run.y()->squeeze(1)); // (M, K, 2)
    }
    // test cases 3 and 11 corrupted: an offset on every measurement
    std::vector<double> offset(static_cast<std::size_t>(M * 2), 0.0);
    for (const int64_t m : {3, 11}) {
        offset[std::size_t(2 * m)] = 0.4;
        offset[std::size_t(2 * m + 1)] = -0.3;
    }
    const Tensor y = Tensor::stack(samples, 1) + Tensor::like(x0, offset, {M, 1, 1, 2});
    const Trajectory suite(u, x0.reshape(Shape{M, 1, 1, 2}), y, {}, dt);


    // Conformance Synthesis -------------------------------------------------------------------

    // the estimate: unit boxes of the initial states and the input
    ReachProblem<> estimate;
    estimate.initial_set = Zonotope(Tensor::zeros({2}), Tensor::eye(2));
    estimate.input_set = Zonotope(Tensor::zeros({1}), Tensor::eye(1));
    const auto run = [&](const std::string &what, const alg::ConformWhite &options) {
        const auto start = std::chrono::steady_clock::now();
        const ConformResult r = sys.conform(suite, estimate, options);
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << what << ": cost " << r.cost.item() << ", outliers";
        for (const int64_t m : r.outliers) {
            std::cout << " " << m;
        }
        std::cout << (r.outliers.empty() ? " none" : "") << " (" << seconds << " s)\n";
    };
    run("every test case", {.constraints = "half"});
    run("two outliers, search",
        {.constraints = "half", .num_outliers = 2, .outlier_method = "search"});
    run("two outliers, rmse", {.constraints = "half", .num_outliers = 2});
    run("Frobenius cost", {.constraints = "half", .cost = "frob", .num_outliers = 2});

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
