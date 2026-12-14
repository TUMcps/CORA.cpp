// test_train_methods_torch - every training method lowers its loss, on every device
//
// On a small seeded problem (points of [0, 1]^2 labeled by a circle) each of the six methods trains
// a network, with autograd and with the custom backward passes where there are some: the loss of
// the last iterations is below that of the first, a fixed seed gives the same weights and losses,
// another seed does not, the network given is not changed, and the validation, the noise's ramp,
// the early stop and the learning rate's decay are recorded as CORA's loss struct does. The losses
// compose in a program's own loop (make_loss, a module, torch's optimizer), a module saves and
// loads its state, and everything runs on CUDA too where there is a GPU (skipped without).

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// PROPERTY: nn/@neuralNetwork/train.m
// CORA: nn/@neuralNetwork/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/loss.h"
#include "cora/nn/train/module.h"
#include "cora/nn/train/optimizer.h"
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
#include "testing.h"
#include "train_testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <sstream>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;
namespace tt = train_test;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

double aux_mean(const std::vector<double> &v, std::size_t from, std::size_t to) {
    double sum = 0.0;
    for (std::size_t i = from; i < to; ++i) {
        sum += v[i];
    }
    return sum / double(to - from);
}

/// The largest difference of two networks' weights.
double aux_weights_gap(const NeuralNetwork &a, const NeuralNetwork &b) {
    double gap = 0.0;
    for (std::size_t k = 0; k < a.pairs().layers.size(); ++k) {
        gap = std::max(gap, (to_torch(a.pairs().layers[k].W) - to_torch(b.pairs().layers[k].W))
                                .abs()
                                .max()
                                .item<double>());
        gap = std::max(gap, (to_torch(a.pairs().layers[k].b) - to_torch(b.pairs().layers[k].b))
                                .abs()
                                .max()
                                .item<double>());
    }
    return gap;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(4);
    const std::vector<AnyLayer> acts = {ReLU(), ReLU()};
    for (const std::string &device : tt::devices()) {
        const std::string at = " on " + device;
        const NeuralNetwork nn = tt::network({2, 12, 12, 2}, acts, device, 2);
        const auto [x, t] = tt::circle(96, device, 3);
        const auto [vx, vt] = tt::circle(32, device, 4);
        // the options every method shares
        TrainOptions o;
        o.optim = OptimizerOptions::adam(0.01);
        o.max_epoch = 30;
        o.mini_batch_size = 32;
        o.val_freq = 10;
        o.device = device;
        const Objective ce = Objective::cross_entropy();
        Perturbation ball;
        ball.noise = 0.03;

        // the set method
        SetOptions set;
        set.objective = ce;
        set.perturbation = ball;
        set.tau = 0.1;
        SetOptions set_custom = set;
        set_custom.custom_backward = true;
        MadryOptions madry;
        madry.objective = ce;
        madry.perturbation = ball;
        madry.pgd.iterations = 3;
        madry.pgd.stepsize = 0.01;
        // the interval bound propagation
        GowalOptions gowal;
        gowal.objective = ce;
        gowal.perturbation = ball;
        GowalOptions gowal_custom = gowal;
        gowal_custom.custom_backward = true;
        // TRADES with its weight
        TradesOptions trades;
        trades.objective = ce;
        trades.perturbation = ball;
        trades.pgd.iterations = 3;
        trades.lambda = 1.0;
        SabrOptions sabr;
        sabr.objective = ce;
        sabr.perturbation = ball;
        sabr.pgd.iterations = 3;
        sabr.lambda = 0.5;
        // SABR, with the interval and the attack
        SabrOptions sabr_custom = sabr;
        sabr_custom.custom_backward = true;
        const std::vector<std::pair<std::string, MethodOptions>> methods = {
            {"point", PointOptions{ce}},
            {"set", set},
            {"set (custom backward)", set_custom},
            {"madry", madry},
            {"gowal", gowal},
            {"gowal (custom backward)", gowal_custom},
            {"trades", trades},
            {"sabr", sabr},
            {"sabr (custom backward)", sabr_custom}};

        for (const auto &[name, method] : methods) {
            const TrainResult a =
                train(nn, from_torch(x), from_torch(t), from_torch(vx), from_torch(vt), method, o);
            // the loss falls over the iterations
            const std::size_t n = a.loss.train.size();
            check(n == 90, name + ": 3 iterations per epoch for 30 epochs" + at);
            check(aux_mean(a.loss.train, n - 6, n) < 0.95 * aux_mean(a.loss.train, 0, 6),
                  name + ": the loss of the last iterations is below that of the first" + at);
            check(a.loss.val_iter.size() == a.loss.val_total.size() &&
                      a.loss.val_iter.front() == 1 && a.loss.val_iter.back() == 90,
                  name + ": validation at the first, every val_freq-th and the last iteration" +
                      at);
            // determinism: the seed fixes the batches, the starts and the weights
            const TrainResult b =
                train(nn, from_torch(x), from_torch(t), from_torch(vx), from_torch(vt), method, o);
            check(aux_weights_gap(a.network, b.network) == 0.0 && a.loss.train == b.loss.train,
                  name + ": the same seed gives the same network and losses" + at);
            TrainOptions other = o;
            other.seed = 7;
            const TrainResult c = train(nn, from_torch(x), from_torch(t), from_torch(vx),
                                        from_torch(vt), method, other);
            check(aux_weights_gap(a.network, c.network) > 0.0,
                  name + ": another seed another network" + at);
        }

        // the network given is not changed; the result is on its device and in its dtype
        const NeuralNetwork old = nn; // NOLINT(performance-unnecessary-copy-initialization): a copy
        const TrainResult r =
            train(nn, from_torch(x), from_torch(t), Tensor(), Tensor(), PointOptions{ce}, o);
        check(aux_weights_gap(old, nn) == 0.0, "the network given is immutable" + at);
        // the given network's device as torch reports it ("cuda:0" for "cuda")
        const torch::Device given = to_torch(nn.pairs().layers[0].W).device();
        check(given.type() == torch::Device(device).type() &&
                  to_torch(r.network.pairs().layers[0].W).device() == given &&
                  to_torch(r.network.pairs().layers[0].W).dtype() == torch::kDouble,
              "the trained network is where and what the given one was" + at);
        check(r.loss.val_iter.empty(), "no validation data, no validation" + at);

        // the noise's ramp: 0 for the warm-up, linear to 1 at ramp_up, then 1
        TrainOptions ramp = o;
        ramp.max_epoch = 6;
        ramp.warm_up = 1;
        ramp.ramp_up = 3;
        const TrainResult rr =
            train(nn, from_torch(x), from_torch(t), Tensor(), Tensor(), set, ramp);
        check(rr.loss.iter_scale[0] == 0.0 && rr.loss.iter_scale[2] == 0.0 &&
                  std::abs(rr.loss.iter_scale[5] - 0.5) < 1e-12 && rr.loss.iter_scale[17] == 1.0,
              "the noise ramps up as CORA's iterScale" + at);
        check(rr.loss.vol[0] == 0.0 && rr.loss.vol[17] > 0.0, "no set size without noise" + at);

        // early stopping and the learning rate's decay
        TrainOptions stop = o;
        stop.optim = OptimizerOptions::sgd(0.0, 0.0);
        stop.early_stop = 1;
        stop.val_freq = 1;
        const TrainResult rs = train(nn, from_torch(x), from_torch(t), from_torch(vx),
                                     from_torch(vt), PointOptions{ce}, stop);
        check(rs.loss.stopped_early && rs.loss.train.size() < 90,
              "early stop when the validation does not decrease" + at);
        TrainOptions decay = o;
        decay.optim = OptimizerOptions::sgd(0.1, 0.0);
        decay.max_epoch = 2;
        decay.lr_decay = 0.0;
        decay.lr_decay_epoch = {1};
        const TrainResult rd =
            train(nn, from_torch(x), from_torch(t), Tensor(), Tensor(), PointOptions{ce}, decay);
        // the rate 0 from the last iteration of epoch 1 on: epoch 2 changes nothing
        TrainOptions one = decay;
        one.max_epoch = 1;
        const TrainResult r1 =
            train(nn, from_torch(x), from_torch(t), Tensor(), Tensor(), PointOptions{ce}, one);
        check(aux_weights_gap(rd.network, r1.network) < 1e-12,
              "lr_decay_epoch decays the learning rate at CORA's iteration" + at);

        // training leaves torch's global generator as it was
        torch::manual_seed(11);
        const torch::Tensor expected = torch::rand({3});
        torch::manual_seed(11);
        train(nn, from_torch(x), from_torch(t), Tensor(), Tensor(), set, o);
        check(torch::equal(torch::rand({3}), expected), "train keeps the global generator" + at);

        // the losses compose in a program's own loop on a module and a torch optimizer
        NeuralNetworkModule model(nn);
        model->to(torch::Device(device));
        const auto optimizer = make_optimizer(model->parameters(), OptimizerOptions::adam(0.01));
        const auto loss = make_loss(set);
        double first = 0.0, last = 0.0;
        for (int step = 0; step < 40; ++step) {
            optimizer->zero_grad();
            const LossValue v = (*loss)(model->network(), from_torch(x), from_torch(t));
            to_torch(v.total).backward();
            optimizer->step();
            (step == 0 ? first : last) = to_torch(v.total).item<double>();
        }
        check(last < first, "a loss in the user's own loop lowers itself" + at);

        // a module's state saves and loads (torch's state_dict)
        std::stringstream buffer;
        torch::save(model, buffer);
        NeuralNetworkModule copy(nn);
        copy->to(torch::Device(device));
        torch::load(copy, buffer);
        check(aux_weights_gap(model->trained(), copy->trained()) == 0.0,
              "a module's state_dict round trips" + at);
        const torch::Tensor y = model->forward(x);
        check(y.sizes() == torch::IntArrayRef({96, 2}),
              "the module's forward is the network's" + at);
    }
    return test::finish("train methods (libtorch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
