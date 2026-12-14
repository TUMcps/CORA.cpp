// example_neural_network_train_01_set_based - set-based training moves boundaries off the samples
//
// The loss of set-based training (Koller, Ladner, Althoff: "Set-Based Training for Neural Network
// Verification", TMLR 2025) combines the usual loss of the center of the output set with the size
// of the output set, both for the input set of an eps-ball around every training point:
//
//     L = (1 - tau) CE(center of Y, t)  +  tau / eps * ||Y||_F,     ||Y||_F = sqrt(sum G^2) / n
//
// with the output zonotope Y = <c, G>. `train` with SetOptions is this loss: its gradients come
// from autograd through the set propagation, or with `custom` from CORA's backpropZonotopeBatch
// (the same network). Data and hyperparameters are those of the paper's Fig. 7 (Appendix C): the
// decision boundary of the standard network cuts the eps-intervals around the points, the set-based
// not.
//
// Syntax:
//           build/examples/cpp/example_neural_network_train_01_set_based [epochs, default 300]
//             [custom]
//
// Outputs:
//           accuracy and certified share of the training points for both models
//
// See also: the Python example of the same name, example_neural_network_verify_01

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   23-November-2026
//                30-November-2026 (Claude Sonnet 5.5: on cora's train)
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/train/options/method_options.h"
#include "cora/nn/train/options/objective.h"
#include "cora/nn/train/options/optimizer_options.h"
#include "cora/nn/train/options/point_options.h"
#include "cora/nn/train/options/set_options.h"
#include "cora/nn/train/options/train_options.h"
#include "cora/nn/train/train.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>


using namespace cora;
using namespace cora::sets;
using namespace cora::nn;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

/// The four hidden layers of 100 ReLUs and the output layer of the paper's nn-med, as torch's
/// Linear initializes them.
NeuralNetwork new_network() {
    torch::nn::Sequential model;
    int64_t in = 2;
    for (int layer = 0; layer < 4; ++layer) {
        model->push_back(torch::nn::Linear(in, 100));
        in = 100;
    }
    model->push_back(torch::nn::Linear(100, 2));
    model->to(torch::kDouble);
    std::vector<AnyLayer> layers;
    for (const auto &module : model->children()) {
        const auto linear = std::dynamic_pointer_cast<torch::nn::LinearImpl>(module);
        if (!layers.empty()) {
            layers.push_back(ReLU());
        }
        layers.push_back(
            Linear(from_torch(linear->weight.detach()), from_torch(linear->bias.detach())));
    }
    return NeuralNetwork(layers);
}

/// Per point whether every input of the eps-interval gets its class: the largest value of
/// (logit of the other class - logit of the true class) over the output set is below 0.
torch::Tensor certified(const NeuralNetwork &net, const torch::Tensor &points,
                        const torch::Tensor &targets, double eps) {
    const torch::Tensor generators =
        (eps * torch::eye(2, torch::kDouble)).expand({points.size(0), 2, 2}).contiguous();
    const Zonotope Y = net.evaluate(Zonotope(from_torch(points), from_torch(generators)));
    return to_torch(Y.support_function(from_torch((targets.flip(1) - targets).contiguous())))
               .flatten() < 0;
}


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    const BackendScope backend_scope("torch");
    torch::manual_seed(1);


    // Parameters ----------------------------------------------------------------------------------

    // the Python example trains 1500 epochs; 300 already show the effect and take seconds
    const int epochs = argc > 1 ? std::stoi(argv[1]) : 300;
    const bool custom = argc > 2 && std::string(argv[2]) == "custom"; // CORA's backward pass
    const double eps_train = 0.05; // half-width of the input intervals during set-based training
    const double tau = 0.05;       // weight of the output-set size against the loss of the center


    // Data ----------------------------------------------------------------------------------------

    // the 20 points of the paper (Appendix C); the target (1, 0) is class 0, (0, 1) is class 1
    const torch::Tensor points = torch::tensor(
        {{0.0622, 0.6995}, {0.6534, 0.9409}, {0.4759, 0.7163}, {0.8812, 0.1020}, {0.5047, 0.4685},
         {0.1470, 0.3275}, {0.3439, 0.1395}, {0.9098, 0.5422}, {0.8588, 0.8696}, {0.0545, 0.0825},
         {0.6889, 0.4771}, {0.9329, 0.2857}, {0.6781, 0.3043}, {0.4641, 0.3302}, {0.4575, 0.9487},
         {0.1272, 0.4699}, {0.6506, 0.7315}, {0.5207, 0.1229}, {0.3271, 0.4574}, {0.6858, 0.0616}},
        torch::kDouble);
    const torch::Tensor labels =
        torch::tensor({1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0}, torch::kLong);
    const torch::Tensor targets = torch::one_hot(labels, 2).to(torch::kDouble);


    // Training ------------------------------------------------------------------------------------

    // the standard method is the point loss, the set-based one the loss of the output sets
    SetOptions set;
    set.objective = Objective::cross_entropy();
    set.perturbation.noise = eps_train;
    set.tau = tau;
    set.custom_backward = custom;
    TrainOptions options;
    options.optim = OptimizerOptions::adam(0.01);
    options.max_epoch = epochs;
    options.mini_batch_size = 10;
    const NeuralNetwork initial = new_network();


    // Evaluation ----------------------------------------------------------------------------------

    std::cout
        << "method      accuracy   certified share of the 20 eps-intervals at eps = 0.02, 0.05\n";
    for (const bool set_based : {false, true}) {
        const MethodOptions method =
            set_based ? MethodOptions(set) : MethodOptions(PointOptions{set.objective});
        const NeuralNetwork net = train(initial, from_torch(points), from_torch(targets), Tensor(),
                                        Tensor(), method, options)
                                      .network;
        torch::NoGradGuard no_grad;
        const double accuracy = (to_torch(net.evaluate(from_torch(points))).argmax(1) == labels)
                                    .to(torch::kDouble)
                                    .mean()
                                    .item<double>();
        std::cout << (set_based ? "set-based" : "standard ") << "   " << accuracy;
        for (const double eps : {0.02, 0.05}) {
            std::cout
                << "   "
                << certified(net, points, targets, eps).to(torch::kDouble).mean().item<double>();
        }
        std::cout << "\n";
    }

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
