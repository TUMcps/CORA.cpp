// test_train_matlab_torch - a few epochs of training agree with MATLAB CORA's train.m
//
// The same network, data, order (no shuffling), optimizer and options as the MATLAB run recorded in
// matlab_train_reference.h (R2024b, CORA 904a444): the weights after 3 epochs and the losses of
// every iteration of the point method, of set-based training (exact_backprop true and false, with
// autograd and with the custom backward pass) and of gowal agree within the tolerance of single
// precision (CORA trains in single precision; so does this test). Set-based training with
// exact_backprop false is CORA's held lines: the custom pass reproduces it, autograd (always exact)
// is CORA's exact_backprop = true.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/train.m
// CORA: nn/@neuralNetwork/backpropZonotopeBatch.m
// CORA: nn/@neuralNetwork/backpropIntervalBatch.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/options/gowal_options.h"
#include "cora/nn/train/options/method_options.h"
#include "cora/nn/train/options/objective.h"
#include "cora/nn/train/options/optimizer_options.h"
#include "cora/nn/train/options/perturbation.h"
#include "cora/nn/train/options/point_options.h"
#include "cora/nn/train/options/set_options.h"
#include "cora/nn/train/options/train_options.h"
#include "cora/nn/train/train.h"
#include "matlab_train_reference.h"
#include "testing.h"
#include "train_testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;
namespace tt = train_test;
namespace ref = matlab_train_reference;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The network of the MATLAB run: 2-6-6-2, weights 0.8 sin(1.3 i + 0.7 j + k), biases 0.1 cos(i +
/// k).
NeuralNetwork aux_network(const torch::TensorOptions &options, const AnyLayer &hidden) {
    const int64_t sizes[] = {2, 6, 6, 2};
    std::vector<AnyLayer> layers;
    for (int k = 1; k <= 3; ++k) {
        const int64_t out = sizes[k], in = sizes[k - 1];
        torch::Tensor W = torch::zeros({out, in}, torch::kDouble),
                      b = torch::zeros({out}, torch::kDouble);
        for (int64_t i = 0; i < out; ++i) {
            for (int64_t j = 0; j < in; ++j) {
                W[i][j] = 0.8 * std::sin(1.3 * double(i + 1) + 0.7 * double(j + 1) + k);
            }
            b[i] = 0.1 * std::cos(double(i + 1) + k);
        }
        layers.emplace_back(Linear(from_torch(W.to(options)), from_torch(b.to(options))));
        // the hidden layers' activation, none after the output layer
        if (k < 3) {
            layers.push_back(hidden);
        }
    }
    return NeuralNetwork(layers);
}

/// N points x_n = (mod(0.37 n + o, 1), mod(0.61 n + 0.2 + o, 1)) and the one-hot class x1 + x2 > 1.
std::pair<torch::Tensor, torch::Tensor> aux_data(int64_t N, double shift,
                                                 const torch::TensorOptions &options) {
    torch::Tensor x = torch::zeros({N, 2}, torch::kDouble),
                  t = torch::zeros({N, 2}, torch::kDouble);
    for (int64_t n = 1; n <= N; ++n) {
        const double a = std::fmod(0.37 * double(n) + shift, 1.0),
                     b = std::fmod(0.61 * double(n) + 0.2 + shift, 1.0);
        x[n - 1][0] = a;
        x[n - 1][1] = b;
        t[n - 1][a + b > 1.0 ? 1 : 0] = 1.0;
    }
    return {x.to(options), t.to(options)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    for (const std::string &device : tt::devices()) {
        const std::string at = " on " + device;
        const auto options =
            torch::TensorOptions().dtype(torch::kFloat).device(torch::Device(device));
        const NeuralNetwork nn = aux_network(options, ReLU());
        const NeuralNetwork tanh_nn = aux_network(options, Tanh());
        const auto [x, t] = aux_data(32, 0.0, options);
        // the validation data of the runs
        const auto [vx, vt] = aux_data(16, 0.05, options);
        TrainOptions o;
        o.optim = OptimizerOptions::adam(0.01);
        o.max_epoch = 3;
        o.mini_batch_size = 8;
        o.shuffle = false;
        o.val_freq = 5;
        o.device = device;
        Perturbation ball;
        ball.noise = 0.05;
        // the options the runs share
        const Objective ce = Objective::cross_entropy();
        SetOptions set;
        set.objective = ce;
        set.perturbation = ball;
        set.tau = 0.3;
        SetOptions set_custom = set;
        set_custom.custom_backward = true;
        SetOptions held = set_custom;
        held.exact_backprop = false;
        // the interval bound propagation
        GowalOptions gowal;
        gowal.objective = ce;
        gowal.perturbation = ball;
        GowalOptions gowal_custom = gowal;
        gowal_custom.custom_backward = true;
        SetOptions interval = set;
        interval.volume_heuristic = VolumeHeuristic::interval;
        SetOptions numerr = set;
        numerr.num_approx_err = 4;
        // the runs: MATLAB's key, the label, the options
        const std::vector<std::tuple<std::string, std::string, MethodOptions>> runs = {
            {"point", "point", PointOptions{ce}},
            {"set_exact", "set (autograd)", set},
            {"set_exact", "set (custom backward, exact_backprop)", set_custom},
            {"set_held", "set (custom backward, exact_backprop false)", held},
            {"gowal", "gowal (autograd)", gowal},
            {"gowal", "gowal (custom backward)", gowal_custom},
            {"set_interval", "set (interval size)", interval},
            {"set_numerr",
             "set (num_approx_err 4, MATLAB: exact pass without gradient of the offsets)", numerr},
            {"tanh_set_exact", "tanh set (autograd)", set},
            {"tanh_set_exact", "tanh set (custom backward, exact_backprop)", set_custom},
            {"tanh_set_held", "tanh set (custom backward, exact_backprop false)", held},
            {"tanh_gowal", "tanh gowal (autograd)", gowal},
            // the runs of the table
            {"tanh_gowal", "tanh gowal (custom backward)", gowal_custom}};
        for (const auto &[key, name, method] : runs) {
            const ref::Run &m = ref::runs().at(key);
            const TrainResult r = train(name.rfind("tanh", 0) == 0 ? tanh_nn : nn, from_torch(x),
                                        from_torch(t), from_torch(vx), from_torch(vt), method, o);
            double w_gap = 0.0, loss_gap = 0.0;
            for (std::size_t k = 0; k < 3; ++k) {
                const torch::Tensor W =
                    to_torch(r.network.pairs().layers[k].W).to(torch::kDouble).cpu();
                const torch::Tensor b =
                    to_torch(r.network.pairs().layers[k].b).to(torch::kDouble).cpu();
                const torch::Tensor m_w =
                    torch::tensor(m.weights[2 * k], torch::kDouble).view_as(W);
                const torch::Tensor mb = torch::tensor(m.weights[2 * k + 1], torch::kDouble);
                w_gap = std::max({w_gap, (W - m_w).abs().max().item<double>(),
                                  (b - mb).abs().max().item<double>()});
            }
            // the iterations and losses against MATLAB's
            check(r.loss.train.size() == m.train.size() && r.loss.val_total.size() == m.val.size(),
                  name + ": as many iterations and validations as MATLAB's" + at);
            for (std::size_t i = 0; i < std::min(m.train.size(), r.loss.train.size()); ++i) {
                loss_gap = std::max({loss_gap, std::abs(r.loss.train[i] - m.train[i]),
                                     std::abs(r.loss.center[i] - m.center[i]),
                                     std::abs(r.loss.vol[i] - m.vol[i])});
            }
            for (std::size_t i = 0; i < std::min(m.val.size(), r.loss.val_total.size()); ++i) {
                loss_gap = std::max(loss_gap, std::abs(r.loss.val_total[i] - m.val[i]));
            }
            if (key == "set_numerr") {
                // MATLAB's exact pass is not the loss's gradient here (see the gradients test)
                check(std::abs(r.loss.train[0] - m.train[0]) < 2e-5 &&
                          std::abs(r.loss.vol[0] - m.vol[0]) < 2e-5,
                      name + ": the first iteration agrees with MATLAB's" + at);
                check(w_gap > 5e-4,
                      name + ": the weights follow another gradient than MATLAB's" + at);
                continue;
            }
            std::cout << "  " << name << at << ": weights differ by " << w_gap << ", losses by "
                      << loss_gap << "\n";
            check(loss_gap < 2e-5, name + ": the losses agree with MATLAB's train" + at);
            check(w_gap < 2e-5, name + ": the weights agree with MATLAB's train" + at);
        }
    }
    return test::finish("train against MATLAB CORA (libtorch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
