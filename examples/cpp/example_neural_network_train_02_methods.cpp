// example_neural_network_train_02_methods - the six training methods of CORA on one problem
//
// Point-based training, set-based training (Koller, Ladner, Althoff), PGD adversarial training
// (madry), interval bound propagation (gowal), TRADES and SABR train the same network on the points
// of a circle. Each method is a loss with options of its own (cora/nn/train/options.h); train()
// puts the loss, torch's Adam and a data loader together. The robust methods raise the share of
// training points whose noise ball the zonotope propagation certifies. The argument names the
// device ("cuda", "cuda:1" or "cpu"; default CUDA if there is one), where the network and the data
// are moved before training.
//
// Syntax:
//           build/examples/cpp/example_neural_network_train_02_methods [device]
//
// Outputs:
//           accuracy and certified share of the balls of radius 0.03 around the points, per method
//
// See also: example_neural_network_train_01_set_based, docs/nn_training.md

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/train/options/gowal_options.h"
#include "cora/nn/train/options/madry_options.h"
#include "cora/nn/train/options/method_options.h"
#include "cora/nn/train/options/objective.h"
#include "cora/nn/train/options/optimizer_options.h"
#include "cora/nn/train/options/perturbation.h"
#include "cora/nn/train/options/point_options.h"
#include "cora/nn/train/options/sabr_options.h"
#include "cora/nn/train/options/set_options.h"
#include "cora/nn/train/options/trades_options.h"
#include "cora/nn/train/options/train_options.h"
#include "cora/nn/train/train.h"
#include "cora/sets/zonotope/zonotope.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::nn;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

/// N points of [0, 1]^2 labeled by a circle, with one-hot targets (N, 2).
std::pair<torch::Tensor, torch::Tensor> problem(int64_t N) {
    const torch::Tensor x = torch::rand({N, 2}, torch::kDouble);
    const torch::Tensor label = ((x - 0.5).square().sum(1) < 0.1).to(torch::kLong);
    return {x, torch::one_hot(label, 2).to(torch::kDouble)};
}

/// A network 2-16-16-2 of ReLUs with seeded random weights.
NeuralNetwork new_network() {
    std::vector<AnyLayer> layers;
    int64_t in = 2;
    for (const int64_t out : {16, 16, 2}) {
        if (!layers.empty()) {
            layers.push_back(ReLU());
        }
        layers.push_back(
            Linear(from_torch(torch::randn({out, in}, torch::kDouble) / std::sqrt(double(in))),
                   from_torch(0.1 * torch::randn({out}, torch::kDouble))));
        in = out;
    }
    return NeuralNetwork(layers);
}

/// The share of the points whose eps-ball the zonotope propagation certifies as its class: the
/// largest (logit of the other class - logit of the true class) over the output set is below 0.
double certified(const NeuralNetwork &net, const torch::Tensor &x, const torch::Tensor &t,
                 double eps) {
    const torch::Tensor G =
        (eps * torch::eye(2, x.options())).expand({x.size(0), 2, 2}).contiguous();
    const torch::Tensor direction = (t.flip(1) - t).contiguous();
    const Zonotope Y = net.evaluate(Zonotope(from_torch(x), from_torch(G)));
    return (to_torch(Y.support_function(from_torch(direction))).flatten() < 0)
        .to(torch::kDouble)
        .mean()
        .item<double>();
}

double accuracy(const NeuralNetwork &net, const torch::Tensor &x, const torch::Tensor &t) {
    return (to_torch(net.evaluate(from_torch(x))).argmax(1) == t.argmax(1))
        .to(torch::kDouble)
        .mean()
        .item<double>();
}


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    const BackendScope backend_scope("torch");
    torch::manual_seed(1);

    // the device: the argument, else CUDA if there is one
    std::string device = argc > 1 ? argv[1] : (torch::cuda::is_available() ? "cuda" : "cpu");
    if (device.rfind("cuda", 0) == 0 && !torch::cuda::is_available()) {
        std::cout << "no GPU: running on the CPU\n";
        device = "cpu";
    }


    // Data ----------------------------------------------------------------------------------------

    // drawn on the CPU (the same values on every device), then moved to the device
    const torch::Device on = torch_device(device);
    const auto [x_cpu, t_cpu] = problem(300);
    const auto [vx_cpu, vt_cpu] = problem(200);
    const torch::Tensor x = x_cpu.to(on), t = t_cpu.to(on), vx = vx_cpu.to(on), vt = vt_cpu.to(on);
    const NeuralNetwork net = new_network().to(DType::float64, device);


    // Training ------------------------------------------------------------------------------------

    // the options of each method: the noise ball of radius 0.03, cut to [0, 1]^2
    const Objective loss = Objective::cross_entropy();
    Perturbation ball;
    ball.noise = 0.03;
    SetOptions set{.objective = loss, .perturbation = ball, .tau = 0.02};
    MadryOptions madry{.objective = loss, .perturbation = ball, .pgd = {.iterations = 3}};
    GowalOptions gowal{.objective = loss, .perturbation = ball};
    TradesOptions trades{
        .objective = loss, .perturbation = ball, .pgd = {.iterations = 3}, .lambda = 1.0};
    SabrOptions sabr{
        .objective = loss, .perturbation = ball, .pgd = {.iterations = 3}, .lambda = 0.5};
    // the six methods, each a variant of the options
    const std::vector<MethodOptions> methods = {
        PointOptions{loss}, set, madry, gowal, trades, sabr};

    TrainOptions options;
    options.optim = OptimizerOptions::adam(0.01);
    options.max_epoch = 40;
    options.mini_batch_size = 50;
    std::cout << "method    accuracy   certified   time\n";
    for (const MethodOptions &method : methods) {
        const auto start = std::chrono::steady_clock::now();
        const TrainResult r = train(net, from_torch(x), from_torch(t), from_torch(vx),
                                    from_torch(vt), method, options);
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("%-8s  %8.3f  %9.3f  %5.1fs\n", method_name(method).c_str(),
                    accuracy(r.network, vx, vt), certified(r.network, vx, vt, 0.03), seconds);
    }

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
