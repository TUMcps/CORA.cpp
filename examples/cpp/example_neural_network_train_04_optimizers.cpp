// example_neural_network_train_04_optimizers - the optimizer options of CORA: SGD, Adam, the
//
// learning rate's decay and the gradient clipping
//
// CORA's nnSGDOptimizer and nnAdamOptimizer are torch's SGD and Adam with CORA's hyperparameters
// (OptimizerOptions): the learning rate, the momentum or the moment decays, the weight decay lambda
// (coupled L2) and amsgrad. TrainOptions adds the learning rate's decay after the epochs of
// lr_decay_epoch and the clipping of the gradients' norm. The optimizers are also usable on their
// own (make_optimizer). The argument names the device ("cuda", "cuda:1" or "cpu"; default CUDA if
// there is one), where the network and the data are moved before training.
//
// Syntax:
//           build/examples/cpp/example_neural_network_train_04_optimizers [device]
//
// Outputs:
//           the final training loss of each configuration
//
// See also: example_neural_network_train_02_methods, cora/nn/train/optimizer.h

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
#include "cora/nn/train/options/point_options.h"
#include "cora/nn/train/options/train_options.h"
#include "cora/nn/train/train.h"
#include "cora/sets/zonotope/zonotope.h"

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
    const auto [x_cpu, t_cpu] = problem(300);
    const torch::Tensor x = x_cpu.to(torch_device(device)), t = t_cpu.to(torch_device(device));
    const NeuralNetwork net = new_network().to(DType::float64, device);


    // Training ------------------------------------------------------------------------------------

    struct Run {
        std::string name;
        TrainOptions options;
    };
    // the settings every run shares
    TrainOptions base;
    base.max_epoch = 30;
    base.mini_batch_size = 50;
    std::vector<Run> runs;
    runs.push_back({"Adam", base});
    runs.back().options.optim = OptimizerOptions::adam(0.01);
    runs.push_back({"Adam, weight decay, amsgrad", base});
    runs.back().options.optim = OptimizerOptions::adam(0.01, 0.9, 0.999, 1e-8, 1e-4, true);
    runs.push_back({"SGD with momentum", base});
    runs.back().options.optim = OptimizerOptions::sgd(0.1, 0.9);
    // the decay of the learning rate after the epochs 10 and 20
    runs.push_back({"SGD, lr x 0.5 after epochs 10 and 20", base});
    runs.back().options.optim = OptimizerOptions::sgd(0.1, 0.9);
    runs.back().options.lr_decay = 0.5;
    runs.back().options.lr_decay_epoch = {10, 20};
    runs.push_back({"SGD, gradients clipped to norm 0.5", base});
    runs.back().options.optim = OptimizerOptions::sgd(0.1, 0.9);
    runs.back().options.grad_threshold = 0.5;
    // each run trains the same network on the same data
    for (const Run &run : runs) {
        const TrainResult r = train(net, from_torch(x), from_torch(t), Tensor(), Tensor(),
                                    PointOptions{Objective::cross_entropy()}, run.options);
        std::printf("%-40s final loss %.4f  (%s)\n", run.name.c_str(), r.loss.train.back(),
                    run.options.optim.print().c_str());
    }

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
