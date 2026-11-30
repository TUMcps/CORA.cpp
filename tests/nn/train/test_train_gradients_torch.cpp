// test_train_gradients_torch - autograd's gradients through the network's passes are the right ones
//
// The input gradient of autograd through evaluate, evaluate_interval_batch and
// evaluate_zonotope_batch (with the lines held, and exact) agrees with the hand-written backprop,
// backprop_interval_batch and backprop_zonotope_batch (exact_backprop false and true) within a
// tolerance on the torch backend; the weights' gradients of every method's loss (point, set in both
// gradient modes, gowal) agree with float64 finite differences of the same loss. Where autograd
// and a hand-written pass differ the finite differences decide (docs/cora-differences.md).
//
// PROPERTY: nn/@neuralNetwork/train.m
// CORA: nn/@neuralNetwork/train.m
// CORA: nn/@neuralNetwork/backprop.m
// CORA: nn/@neuralNetwork/backpropIntervalBatch.m
// CORA: nn/@neuralNetwork/backpropZonotopeBatch.m
// CORA authors: Lukas Koller
// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

#include "cora/nn/train/custom_backward.h"
#include "cora/nn/train/loss.h"
#include "train_testing.h"

using namespace cora;
using test::check;
namespace tt = train_test;

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const std::vector<Activation> kSmooth = {Activation::tanh, Activation::sigmoid,
                                         Activation::identity};
const std::vector<Activation> kRelu = {Activation::relu, Activation::relu, Activation::identity};

double aux_max_diff(const torch::Tensor &a, const torch::Tensor &b) {
    return (a - b).abs().max().item<double>();
}

/// The weights' gradients of the loss by autograd (or the custom pass of its options) against
/// central finite differences of its value: the largest difference over a sample of the entries.
double aux_fd_gap(const NeuralNetwork &nn, const MethodOptions &method, const torch::Tensor &x,
                  const torch::Tensor &t) {
    const auto value = [&](const std::vector<torch::Tensor> &p, bool backward) {
        const auto loss = make_loss(method);
        const LossValue v = (*loss)(tt::on(nn, p), from_torch(x), from_torch(t));
        const torch::Tensor total = to_torch(v.total);
        if (backward) total.backward();
        return total.item<double>();
    };
    // the network as leaves of the graph
    auto params = tt::parameters(nn);
    value(params, true);
    double gap = 0.0;
    for (std::size_t k = 0; k < params.size(); ++k) {
        const torch::Tensor grad = params[k].grad().reshape({-1});
        const int64_t n = grad.numel(), stride = std::max<int64_t>(1, n / 6);
        for (int64_t i = 0; i < n; i += stride) {
            const double h = 1e-6;
            // the parameters moved by plus and minus h
            std::vector<torch::Tensor> plus, minus;
            for (const auto &q : params) {
                plus.push_back(q.detach().clone());
                minus.push_back(q.detach().clone());
            }
            plus[k].view({-1})[i] += h;
            minus[k].view({-1})[i] -= h;
            const double fd = (value(plus, false) - value(minus, false)) / (2 * h);
            gap = std::max(gap, std::abs(fd - grad[i].item<double>()));
        }
    }
    return gap;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(4);
    for (const std::string &device : tt::devices()) {
        const std::string at = " on " + device;
        const auto options =
            torch::TensorOptions().dtype(torch::kDouble).device(torch::Device(device));
        for (const bool smooth : {true, false}) {
            const std::string kind = smooth ? "smooth" : "relu";
            const NeuralNetwork nn = tt::network({3, 6, 5, 2}, smooth ? kSmooth : kRelu, device, 3);
            torch::manual_seed(11);
            const torch::Tensor x = torch::rand({4, 3}, options), w = torch::randn({4, 2}, options);

            // points: autograd's input gradient is backprop's
            torch::Tensor xg = x.clone().set_requires_grad(true);
            (to_torch(nn.evaluate(from_torch(xg))) * w).sum().backward();
            const torch::Tensor hand = to_torch(nn.backprop(from_torch(x), from_torch(w)));
            check(aux_max_diff(xg.grad(), hand) < 1e-10,
                  "points: autograd = backprop, " + kind + at);

            // an interval batch: the gradients at the bounds are backprop_interval_batch's
            const torch::Tensor l = x - 0.05, u = x + 0.05;
            const torch::Tensor gl = torch::randn({4, 2}, options),
                                gu = torch::randn({4, 2}, options);
            torch::Tensor lg = l.clone().set_requires_grad(true),
                          ug = u.clone().set_requires_grad(true);
            const auto [yl, yu] = nn.evaluate_interval_batch(from_torch(lg), from_torch(ug));
            ((to_torch(yl) * gl).sum() + (to_torch(yu) * gu).sum()).backward();
            const auto [hl, hu] = nn.backprop_interval_batch(from_torch(l), from_torch(u),
                                                             from_torch(gl), from_torch(gu));
            check(aux_max_diff(lg.grad(), to_torch(hl)) < 1e-10 &&
                      aux_max_diff(ug.grad(), to_torch(hu)) < 1e-10,
                  "interval batch: autograd = backprop_interval_batch, " + kind + at);

            // zonotope batches: the exact gradients are backprop_zonotope_batch's (exact)
            const torch::Tensor G = 0.05 * torch::eye(3, options).expand({4, 3, 3}).contiguous();
            torch::Tensor cg = x.clone().set_requires_grad(true),
                          Gg = G.clone().set_requires_grad(true);
            const ZonotopeBatch Y = nn.evaluate_zonotope_batch(from_torch(cg), from_torch(Gg));
            const torch::Tensor yc = to_torch(Y.c), y_gen = to_torch(Y.G);
            const torch::Tensor wc = torch::randn(yc.sizes(), options),
                                w_gen = torch::randn(y_gen.sizes(), options);
            ((yc * wc).sum() + (y_gen * w_gen).sum()).backward();
            const ZonotopeBatch H =
                nn.backprop_zonotope_batch(from_torch(x), from_torch(G), from_torch(wc),
                                           from_torch(w_gen), Tensor(), {}, true);
            check(aux_max_diff(cg.grad(), to_torch(H.c)) < 1e-8 &&
                      aux_max_diff(Gg.grad(), to_torch(H.G)) < 1e-8,
                  "zonotope batch: autograd = backprop_zonotope_batch (exact), " + kind + at);

            // the custom functions: the same values, and the weights' gradients are autograd's
            auto params = tt::parameters(nn);
            const NeuralNetwork net = tt::on(nn, params);
            const ZonotopeBatch Yc =
                evaluate_zonotope_batch_custom(net, from_torch(x), from_torch(G), {}, true);
            check(aux_max_diff(to_torch(Yc.c), yc) < 1e-12 &&
                      aux_max_diff(to_torch(Yc.G), y_gen) < 1e-12,
                  "custom zonotope pass: the forward values are the propagation's, " + kind + at);
            ((to_torch(Yc.c) * wc).sum() + (to_torch(Yc.G) * w_gen).sum()).backward();
            auto reference = tt::parameters(nn);
            // the reference output of the plain evaluation
            const ZonotopeBatch Yr =
                tt::on(nn, reference).evaluate_zonotope_batch(from_torch(x), from_torch(G));
            ((to_torch(Yr.c) * wc).sum() + (to_torch(Yr.G) * w_gen).sum()).backward();
            double gap = 0.0;
            for (std::size_t k = 0; k < params.size(); ++k)
                gap = std::max(gap, aux_max_diff(params[k].grad(), reference[k].grad()));
            std::cout << "  custom zonotope weights vs autograd, " << kind << at << ": " << gap
                      << "\n";
            check(gap < 1e-8,
                  "custom zonotope pass: weights' gradients = autograd's, " + kind + at);

            // the interval pass, as a custom function
            auto iparams = tt::parameters(nn);
            const auto [cl, cu] =
                evaluate_interval_batch_custom(tt::on(nn, iparams), from_torch(l), from_torch(u));
            ((to_torch(cl) * gl).sum() + (to_torch(cu) * gu).sum()).backward();
            auto ireference = tt::parameters(nn);
            const auto [rl, ru] =
                tt::on(nn, ireference).evaluate_interval_batch(from_torch(l), from_torch(u));
            ((to_torch(rl) * gl).sum() + (to_torch(ru) * gu).sum()).backward();
            gap = 0.0;
            for (std::size_t k = 0; k < iparams.size(); ++k)
                gap = std::max(gap, aux_max_diff(iparams[k].grad(), ireference[k].grad()));
            std::cout << "  custom interval weights vs autograd, " << kind << at << ": " << gap
                      << "\n";
            check(gap < 1e-8,
                  "custom interval pass: weights' gradients = autograd's, " + kind + at);
        }

        // the weights' gradients of each method's loss are finite differences'
        const NeuralNetwork nn = tt::network({2, 5, 4, 2}, kSmooth, device, 5);
        const auto [x, t] = tt::circle(6, device, 7);
        // the methods' weights' gradients: autograd's, and the custom passes' where there are
        for (const bool custom : {false, true}) {
            const std::string how = custom ? " (custom backward)" : " (autograd)";
            const Objective ce = Objective::cross_entropy();
            Perturbation ball;
            ball.noise = 0.05;
            check(aux_fd_gap(nn, PointOptions{ce}, x, t) < 1e-6, "point: FD" + how + at);
            SetOptions set;
            set.objective = ce;
            set.perturbation = ball;
            // the set loss with its weights
            set.tau = 0.3;
            set.custom_backward = custom;
            check(aux_fd_gap(nn, set, x, t) < 1e-5, "set: FD" + how + at);
            set.volume_heuristic = VolumeHeuristic::interval;
            check(aux_fd_gap(nn, set, x, t) < 1e-5, "set, interval size: FD" + how + at);
            GowalOptions gowal;
            gowal.objective = ce;
            gowal.perturbation = ball;
            gowal.custom_backward = custom;
            check(aux_fd_gap(nn, gowal, x, t) < 1e-5, "gowal: FD" + how + at);
            // SABR, with the same objective
            SabrOptions sabr;
            sabr.objective = ce;
            sabr.perturbation = ball;
            sabr.lambda = 0.5;
            sabr.custom_backward = custom;
            check(aux_fd_gap(nn, sabr, x, t) < 1e-5, "sabr: FD" + how + at);
            MadryOptions madry;
            madry.objective = ce;
            madry.perturbation = ball;
            madry.pgd.iterations = 3;
            check(aux_fd_gap(nn, madry, x, t) < 1e-5, "madry: FD" + how + at);
            TradesOptions trades;
            trades.objective = ce;
            trades.perturbation = ball;
            trades.pgd.iterations = 2;
            trades.lambda = 1.0;
            // CORA's held softmax target is not seen by finite differences: lambda 0
            trades.lambda = 0.0;
            check(aux_fd_gap(nn, trades, x, t) < 1e-6, "trades (clean part): FD" + how + at);
        }

        // an almost point set in float32: a ReLU neuron that crosses 0 on a width of 2e-26 (its
        // squared width underflows): the exact custom pass is finite and autograd's; on a width of
        // 2e-39 (below float's least normal, where the line's denominator is floored) both finite
        for (const int variant : {0, 1, 2}) {
            // float32, float64, float32 at the subnormal width
            const bool single = variant != 1, subnormal = variant == 2;
            const auto o = torch::TensorOptions()
                               .dtype(single ? torch::kFloat32 : torch::kFloat64)
                               .device(torch::Device(device));
            const std::string dt = subnormal ? " (float32, subnormal width)"
                                   : single  ? " (float32)"
                                             : " (float64)";
            const NeuralNetwork tiny(
                {{from_torch(torch::tensor({{1.0}, {2.0}}, o)), from_torch(torch::zeros({2}, o))},
                 {from_torch(torch::tensor({{1.0, -1.0}}, o)), from_torch(torch::zeros({1}, o))}},
                {Activation::relu, Activation::identity});
            const torch::Tensor c = torch::full({1, 1}, subnormal ? 5e-40 : 5e-27, o),
                                G = torch::full({1, 1, 1}, subnormal ? 1e-39 : 1e-26, o);
            std::vector<std::vector<torch::Tensor>> grads;
            for (const bool custom : {false, true}) {
                auto p = tt::parameters(tiny);
                torch::Tensor cg = c.clone().set_requires_grad(true),
                              Gg = G.clone().set_requires_grad(true);
                const NeuralNetwork on = tt::on(tiny, p);
                const ZonotopeBatch Y =
                    custom ? evaluate_zonotope_batch_custom(on, from_torch(cg), from_torch(Gg), {},
                                                            true)
                           : on.evaluate_zonotope_batch(from_torch(cg), from_torch(Gg));
                (to_torch(Y.c).sum() + to_torch(Y.G).sum()).backward();
                // the weights' and the set's gradients
                std::vector<torch::Tensor> g{cg.grad(), Gg.grad()};
                for (const torch::Tensor &q : p) g.push_back(q.grad());
                grads.push_back(g);
            }
            bool finite = true;
            double gap = 0.0;
            for (std::size_t k = 0; k < grads[1].size(); ++k) {
                finite = finite && torch::isfinite(grads[0][k]).all().item<bool>() &&
                         torch::isfinite(grads[1][k]).all().item<bool>();
                gap = std::max(gap, aux_max_diff(grads[0][k].to(torch::kDouble),
                                                 grads[1][k].to(torch::kDouble)));
            }
            check(finite,
                  "autograd and the exact custom pass: finite at an almost point set" + dt + at);
            if (!subnormal)
                check(gap < 1e-6,
                      "custom zonotope pass (exact): autograd's at an almost point set" + dt + at);
        }
    }
    return test::finish("train gradients (libtorch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
