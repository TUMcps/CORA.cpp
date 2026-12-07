// example_linear_sys_dt_conform_01_pedestrian - reachset conformance synthesis of a pedestrian
//
// CORA's pedestrian model (loadDynamics): a point mass whose acceleration is the input; the
// measured positions carry noise, which enters as extra inputs through D. Test cases are simulated
// with inputs and noise from unknown sets; conform finds the smallest sets of the shape of an
// estimate whose reachable outputs hold every measurement, and isconform and reach confirm it.
//
// Syntax:
//           build/examples/cpp/example_linear_sys_dt_conform_01_pedestrian
//
// Outputs:
//           the cost and the scaling factors, the conformance check, the computation time
//
// See also: example_linear_sys_dt_identify_01, example_linear_sys_dt_conform_02_gpu

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <optional>
#include <vector>


using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;


// ===========================================  MAIN  =========================================== //

int main() {
    // System Dynamics -------------------------------------------------------------------------

    // x = (position, velocity), input = (acceleration, measurement noise)
    const double dt = 0.01;
    const LinearSysDT sys(Tensor({{1, 0, dt, 0}, {0, 1, 0, dt}, {0, 0, 1, 0}, {0, 0, 0, 1}}),
                          Tensor({{5e-5, 0, 0, 0}, {0, 5e-5, 0, 0}, {dt, 0, 0, 0}, {0, dt, 0, 0}}),
                          std::nullopt, Tensor({{1.0, 0, 0, 0}, {0, 1.0, 0, 0}}),
                          Tensor({{0, 0, 1.0, 0}, {0, 0, 0, 1.0}}), std::nullopt, std::nullopt,
                          std::nullopt, dt);


    // Test Suite ------------------------------------------------------------------------------

    // the unknown sets: the initial state up to 0.01, inputs up to 0.2, noise up to 0.05
    Rng rng(1);
    const int64_t M = 4, S = 5, K = 10;
    const Zonotope R0_true(Tensor::zeros({4}), Tensor::eye(4) * 0.01);
    const Zonotope U_true(
        Tensor({0.0, 0.0, 0.0, 0.0}),
        Tensor({{0.2, 0, 0, 0}, {0, 0.2, 0, 0}, {0, 0, 0.05, 0}, {0, 0, 0, 0.05}}));
    const Tensor u =
        Zonotope(Tensor::zeros({4}), Tensor::eye(4)).rand_point(M * K, rng).reshape(Shape{M, K, 4});
    const Tensor x0 = Zonotope(Tensor::zeros({4}), Tensor::eye(4)).rand_point(M, rng);
    std::vector<Tensor> ys;
    for (int64_t s = 0; s < S; ++s) {
        const Tensor us = u + U_true.rand_point(M * K, rng).reshape(Shape{M, K, 4});
        ys.push_back(
            sys.simulate(x0 + R0_true.rand_point(M, rng), (K - 1) * dt, us).y()->squeeze(1));
    }
    const Trajectory suite(u, x0.reshape(Shape{M, 1, 1, 4}), Tensor::stack(ys, 1), {}, dt);


    // Conformance Synthesis -------------------------------------------------------------------

    // the shapes of the sets: unit generators and a diagonal one
    const Zonotope shape(Tensor::zeros({4}),
                         Tensor::concat({Tensor::eye(4), Tensor::ones({1, 4})}, 0));
    ReachProblem<> estimate;
    estimate.initial_set = shape;
    estimate.input_set = shape;

    const auto timer_val = std::chrono::steady_clock::now();
    const ConformResult result = sys.conform(suite, estimate);
    const std::chrono::duration<double> computation_time =
        std::chrono::steady_clock::now() - timer_val;
    std::cout << "computation time of conform: " << computation_time.count() << " s\n";


    // Evaluation ------------------------------------------------------------------------------

    std::cout << "cost (interval norm of the output sets): " << result.cost.item() << "\n";
    const std::vector<double> alpha = result.scaling.data();
    std::cout << "scaling factors of R0 and U:";
    for (const double a : alpha) {
        std::cout << " " << a;
    }
    std::cout << "\n";
    const ConformCheck check = sys.isconform(suite, result.sets);
    std::cout << "every measurement in its reachable set: " << (check.conform ? "yes" : "no")
              << "\n";

    // example completed
    return check.conform ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
