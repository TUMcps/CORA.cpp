// example_neural_network_train_05_gpu - training on the GPU
//
// The network, the data, the propagations, the random numbers and the optimizer stay on one device:
// TrainOptions::device names it ("cuda", "cuda:1", or "cpu"); empty uses the network's. train
// returns the trained network on the device of the network it was given, so the example moves the
// network and the data to the device first and the printed device is where training ran. Set-based
// training of a network on CUDA is the same call as on the CPU. Without a GPU the example runs on
// the CPU and says so.
//
// Syntax:
//           build/examples/cpp/example_neural_network_train_05_gpu [device]
//
// Outputs:
//           the device, the final loss and the time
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
#include "cora/nn/train/options/objective.h"
#include "cora/nn/train/options/optimizer_options.h"
#include "cora/nn/train/options/set_options.h"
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
        (eps * torch::eye(2, torch::kDouble)).expand({x.size(0), 2, 2}).contiguous();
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
    const auto [x_cpu, t_cpu] = problem(300);
    const torch::Tensor x = x_cpu.to(torch_device(device)), t = t_cpu.to(torch_device(device));
    const NeuralNetwork net = new_network().to(DType::float64, device);


    // Training ------------------------------------------------------------------------------------

    SetOptions set;
    set.objective = Objective::cross_entropy();
    set.perturbation.noise = 0.03;
    set.tau = 0.02;
    // the training on the chosen device
    TrainOptions options;
    options.optim = OptimizerOptions::adam(0.01);
    options.max_epoch = 30;
    options.mini_batch_size = 50;
    options.device = device;
    const auto start = std::chrono::steady_clock::now();
    const TrainResult r =
        train(net, from_torch(x), from_torch(t), Tensor(), Tensor(), set, options);
    std::printf("device %s: final loss %.4f in %.1fs, the network is on %s\n", device.c_str(),
                r.loss.train.back(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
                to_torch(r.network.layers()[0].W).device().str().c_str());

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
