// example_arx_identify_02_gpu - identification and reachability of ARX models on the GPU
//
// The runs live on a CUDA device: the candidates of the dynamic mode decomposition, their
// simulations, the Levenberg-Marquardt fit (only its decisions on the host), and the exact output
// sets of the linear ARX model are computed there; the gradient of the size of the sets by the
// matrices of the model comes from autograd. Prints a note and returns without a CUDA device. With
// --long there are many more runs.
//
// Syntax:
//           build/examples/cpp/example_arx_identify_02_gpu [--long]
//
// Outputs:
//           where the data lives, the error of the fit, the size of the sets and its gradient,
//             times
//
// See also: example_linear_arx_01

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/global/backend/torch.h"
#include "cora/global/tensor/tensor.h"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>


using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    if (!torch::cuda::is_available()) {
        std::cout << "no CUDA device: nothing to show\n";
        return 0;
    }
    const bool long_run = argc > 1 && std::string(argv[1]) == "--long";
    const BackendScope backend_scope("torch"); // gpu requires torch
    const torch::TensorOptions gpu =
        torch::TensorOptions().dtype(torch::kDouble).device(torch::kCUDA);
    const int64_t M = long_run ? 20000 : 1000, K = 50;


    // System Dynamics -------------------------------------------------------------------------

    // CORA's example model
    const torch::Tensor A =
        torch::tensor({-0.4, 0.6, 0.6, -0.4, 0.1, 0.0, 0.2, -0.5}, gpu).reshape({2, 2, 2});
    const torch::Tensor B = torch::tensor({0.0, 0.0, 0.3, -0.7, 0.1, 0.0}, gpu).reshape({3, 2, 1});
    const LinearARX truth(from_torch(A), from_torch(B), 0.1);


    // Data ------------------------------------------------------------------------------------

    torch::manual_seed(0);
    const torch::Tensor u = torch::randn({M, K, 1}, gpu);
    const Tensor y =
        *truth
             .simulate(from_torch(torch::randn({M, 2, 2}, gpu)), double(K - 1) * 0.1, from_torch(u))
             .y();
    const Trajectory data(from_torch(u), std::nullopt,
                          y + from_torch(1e-3 * torch::randn({M, 1, K, 2}, gpu)), {}, 0.1);
    std::cout << "the runs live on " << data.y()->device() << "\n";


    // Identification --------------------------------------------------------------------------

    auto start = std::chrono::steady_clock::now();
    const LinearARX fit = LinearARX::identify(data, alg::SimulationFit{}, 2);
    std::cout << "opt: largest error of A_bar " << (fit.A_bar() - truth.A_bar()).abs().max().item()
              << " ("
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
              << " s)\n";


    // Reachability and its gradient -----------------------------------------------------------

    start = std::chrono::steady_clock::now();
    const torch::Tensor Ag = to_torch(fit.A_bar()).detach().clone().requires_grad_(true);
    const LinearARX model(from_torch(Ag), fit.B_bar(), 0.1);
    const ReachProblem<> problem{
        .initial_set = Zonotope(from_torch(torch::tensor({1.0, 2.0, -1.0, 0.5}, gpu)),
                                from_torch(0.1 * torch::eye(4, gpu))),
        .input_set =
            Zonotope(from_torch(torch::zeros({1}, gpu)), from_torch(torch::ones({1, 1}, gpu))),
        .t_final = double(K - 1) * 0.1};
    torch::Tensor size = torch::zeros({}, gpu);
    for (const Zonotope &Y : model.reach(problem).time_point) {
        size = size + to_torch(Y.generators()).abs().sum();
    }
    size.backward();
    std::cout << "size of the sets " << size.item<double>() << ", its gradient by A_1 "
              << Ag.grad()[0].cpu() << " ("
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
              << " s)\n";

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
