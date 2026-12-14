// example_neural_network_train_03_interval_bounds - interval bound propagation with autograd and
//
// with CORA's backward pass
//
// Gowal et al.'s interval bound propagation trains the network on a mix of the loss of the outputs
// and the loss of the worst-case logits over the interval bounds of the noise ball. The gradients
// come from autograd through evaluate_interval_batch; with custom_backward they come from CORA's
// hand-written backpropIntervalBatch (a custom autograd function that also gives the weights'
// gradients). Both give the same network, and evaluate_interval_batch_custom is usable on its own.
//
// Syntax:
//           build/examples/cpp/example_neural_network_train_03_interval_bounds
//
// Outputs:
//           the final losses and the largest weight difference of the two runs
//
// See also: example_neural_network_train_02_methods, cora/nn/train/custom_backward.h

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/train/custom_backward.h"
#include "cora/nn/train/options/gowal_options.h"
#include "cora/nn/train/options/objective.h"
#include "cora/nn/train/options/optimizer_options.h"
#include "cora/nn/train/options/train_options.h"
#include "cora/sets/zonotope/zonotope.h"

#include "cora/global/backend/torch.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/train.h"

#include <algorithm>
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

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(1);


    // Data ----------------------------------------------------------------------------------------

    const auto [x, t] = problem(300);
    const NeuralNetwork net = new_network();

    GowalOptions gowal;
    gowal.objective = Objective::cross_entropy();
    gowal.perturbation.noise = 0.03;


    // Training ------------------------------------------------------------------------------------

    // the training of both runs: the same optimizer and batches
    TrainOptions options;
    options.optim = OptimizerOptions::adam(0.01);
    options.max_epoch = 30;
    options.mini_batch_size = 50;
    std::vector<TrainResult> runs;
    for (const bool custom : {false, true}) {
        gowal.custom_backward = custom;
        runs.push_back(
            train(net, from_torch(x), from_torch(t), Tensor(), Tensor(), gowal, options));
        std::cout << (custom ? "CORA's backpropIntervalBatch" : "autograd                    ")
                  << ": final loss " << runs.back().loss.train.back() << ", certified "
                  << certified(runs.back().network, x, t, 0.03) << "\n";
    }


    // Evaluation ----------------------------------------------------------------------------------

    double gap = 0.0;
    const std::vector<AnyLayer> &first = runs[0].network.layers();
    const std::vector<AnyLayer> &second = runs[1].network.layers();
    for (std::size_t k = 0; k < first.size(); ++k) {
        if (first[k].is_linear()) {
            const torch::Tensor d = to_torch(first[k].map().W) - to_torch(second[k].map().W);
            gap = std::max(gap, d.abs().max().item<double>());
        }
    }
    std::cout << "the weights of the two runs differ by " << gap << "\n";

    // the custom pass on its own: its gradients in the weights are autograd's
    torch::Tensor W = to_torch(net.layers()[0].map().W).clone().set_requires_grad(true);
    std::vector<AnyLayer> layers = net.layers();
    layers[0] = Linear(from_torch(W), layers[0].map().b);
    const auto [lo, hi] = evaluate_interval_batch_custom(
        NeuralNetwork(layers), from_torch(x - 0.03), from_torch(x + 0.03));
    (to_torch(hi) - to_torch(lo)).sum().backward();
    std::cout << "d(width of the output intervals) / dW1 has the norm "
              << W.grad().norm().item<double>() << "\n";

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
