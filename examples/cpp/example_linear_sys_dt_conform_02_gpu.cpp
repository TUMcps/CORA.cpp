// example_linear_sys_dt_conform_02_gpu - conformance synthesis with the data on the GPU
//
// The test suite and the system live on a CUDA device: the general output model, the deviations and
// the cost are computed there, only the linear program runs on the host. The cost carries the
// gradient of the optimal value with respect to the parameters of the model. Prints a note and
// returns if the machine has no CUDA device.
//
// Syntax:
//           build/examples/cpp/example_linear_sys_dt_conform_02_gpu
//
// Outputs:
//           where the data lives, the cost, its gradient by the parameters, the time
//
// See also: example_linear_sys_dt_conform_01_pedestrian

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/backend/torch.h"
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
    if (!torch::cuda::is_available()) {
        std::cout << "no CUDA device: nothing to show\n";
        return 0;
    }
    const BackendScope backend_scope("torch"); // gpu requires torch
    const torch::TensorOptions gpu =
        torch::TensorOptions().dtype(torch::kDouble).device(torch::kCUDA);


    // System Dynamics -------------------------------------------------------------------------

    // the pedestrian model of the parameters p, which gradients reach
    const torch::Tensor p = torch::tensor({1.0, 0.01, 5e-5, 0.01}, gpu).requires_grad_(true);
    const torch::Tensor z = torch::zeros({}, gpu);
    const auto row = [](const std::vector<torch::Tensor> &v) { return torch::stack(v); };
    const torch::Tensor A = torch::stack({row({p[0], z, p[1], z}), row({z, p[0], z, p[1]}),
                                          row({z, z, p[0], z}), row({z, z, z, p[0]})});
    const torch::Tensor B = torch::stack(
        {row({p[2], z, z, z}), row({z, p[2], z, z}), row({p[3], z, z, z}), row({z, p[3], z, z})});
    const LinearSysDT sys(from_torch(A), from_torch(B), std::nullopt,
                          from_torch(torch::eye(2, 4, gpu)),
                          from_torch(torch::eye(4, gpu).slice(0, 2, 4)), std::nullopt, std::nullopt,
                          std::nullopt, 0.01);


    // Test Suite ------------------------------------------------------------------------------

    torch::manual_seed(0);
    const int64_t M = 8, S = 5, K = 10;
    const torch::Tensor u = torch::randn({M, K, 4}, gpu);
    const torch::Tensor x0 = 0.1 * torch::randn({M, 4}, gpu);
    std::vector<torch::Tensor> ys;
    for (int64_t s = 0; s < S; ++s) {
        // inputs and noise up to 0.2
        const Tensor us = from_torch((u + 0.2 * (2 * torch::rand({M, K, 4}, gpu) - 1)).detach());
        ys.push_back(
            to_torch(*sys.simulate(from_torch(x0), (K - 1) * 0.01, us).y()).squeeze(1).detach());
    }
    const Trajectory suite(from_torch(u), from_torch(x0.reshape({M, 1, 1, 4})),
                           from_torch(torch::stack(ys, 1)), {}, 0.01);


    // Conformance Synthesis -------------------------------------------------------------------

    ReachProblem<> estimate;
    estimate.initial_set =
        Zonotope(from_torch(torch::zeros({4}, gpu)),
                 from_torch(torch::cat({torch::eye(4, gpu), torch::ones({1, 4}, gpu)})));
    estimate.input_set = estimate.initial_set;
    const auto timer_val = std::chrono::steady_clock::now();
    const ConformResult result = sys.conform(suite, estimate);
    const torch::Tensor cost = to_torch(result.cost);
    cost.backward();
    const std::chrono::duration<double> computation_time =
        std::chrono::steady_clock::now() - timer_val;


    // Evaluation ------------------------------------------------------------------------------

    std::cout << "the suite lives on " << suite.y()->device() << ", the cost on "
              << result.cost.device() << "\n";
    std::cout << "cost " << cost.item<double>() << ", its gradient by p: " << p.grad().cpu()
              << "\n";
    std::cout << "computation time of conform and the gradient: " << computation_time.count()
              << " s\n";

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
