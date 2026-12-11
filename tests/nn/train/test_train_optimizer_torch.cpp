// test_train_optimizer_torch - the optimizers are CORA's SGD and Adam updates on torch's
//
// A few steps of make_optimizer on a quadratic function agree with CORA's update formulas written
// out: nnSGDOptimizer (the velocity v = momentum v - lr g, w += v) and nnAdamOptimizer (the
// moments, the bias correction in the step size, amsgrad), each with the weight decay lambda w
// added to the gradient; clip_grad_norm scales the joint norm of the gradients to the threshold,
// and does nothing below it.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// PROPERTY: nn/optim/nnOptimizer.m:step
// CORA: nn/optim/nnOptimizer.m:step
// CORA: nn/optim/nnOptimizer.m:deleteGrad
// CORA: nn/optim/nnSGDOptimizer.m:nnSGDOptimizer
// CORA: nn/optim/nnAdamOptimizer.m:nnAdamOptimizer

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/train/optimizer.h"
#include "cora/nn/train/options/optimizer_options.h"
#include "testing.h"
#include "train_testing.h"

#include <cmath>
#include <cstdlib>
#include <string>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The gradient of 0.5 w' A w - b' w at w.
torch::Tensor aux_grad(const torch::Tensor &A, const torch::Tensor &b, const torch::Tensor &w) {
    return A.matmul(w) - b;
}

/// Five steps of the optimizer of `o` from w0, and of CORA's formulas by hand; the largest
/// difference.
double aux_gap(const OptimizerOptions &o, const std::string &device) {
    torch::manual_seed(5);
    const auto opt = torch::TensorOptions().dtype(torch::kDouble).device(torch::Device(device));
    const torch::Tensor M = torch::randn({4, 4}, opt), A = M.t().matmul(M) + torch::eye(4, opt);
    const torch::Tensor b = torch::randn({4}, opt), w0 = torch::randn({4}, opt);
    // torch's
    torch::Tensor w = w0.clone().set_requires_grad(true);
    const auto optimizer = make_optimizer({w}, o);
    for (int step = 0; step < 5; ++step) {
        optimizer->zero_grad();
        w.mutable_grad() = aux_grad(A, b, w.detach());
        optimizer->step();
    }
    // CORA's formulas (nnOptimizer/step, nnSGDOptimizer/updateParam, nnAdamOptimizer/updateParam)
    torch::Tensor v = torch::zeros_like(w0), m = torch::zeros_like(w0), s = torch::zeros_like(w0),
                  smax = torch::zeros_like(w0), r = w0.clone();
    for (int step = 1; step <= 5; ++step) {
        torch::Tensor g = aux_grad(A, b, r) + o.lambda * r;
        if (o.kind == OptimizerOptions::Kind::sgd) {
            v = o.momentum * v - o.lr * g;
            r = r + v;
        } else {
            m = m + (1 - o.beta1) * (g - m);
            // Adam's moments as CORA computes them
            s = o.beta2 * s + (1 - o.beta2) * g * g;
            torch::Tensor st = s;
            if (o.amsgrad) {
                smax = torch::max(st, smax);
                st = smax;
            }
            const double step_size = o.lr / (1 - std::pow(o.beta1, step));
            const torch::Tensor sqrt_vt = st.sqrt() / std::sqrt(1 - std::pow(o.beta2, step));
            r = r - step_size * (m / (sqrt_vt + o.epsilon));
        }
    }
    return (w.detach() - r).abs().max().item<double>();
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    for (const std::string &device : train_test::devices()) {
        const std::string at = " on " + device;
        check(aux_gap(OptimizerOptions::sgd(0.05, 0.9), device) < 1e-12,
              "SGD with momentum = CORA's" + at);
        check(aux_gap(OptimizerOptions::sgd(0.05, 0.0), device) < 1e-12,
              "SGD without momentum = CORA's" + at);
        check(aux_gap(OptimizerOptions::sgd(0.05, 0.9, 0.1), device) < 1e-12,
              "SGD with weight decay = CORA's" + at);
        check(aux_gap(OptimizerOptions::adam(0.05), device) < 1e-12, "Adam = CORA's" + at);
        check(aux_gap(OptimizerOptions::adam(0.05, 0.8, 0.9, 1e-6, 0.1), device) < 1e-12,
              "Adam with weight decay (coupled L2) = CORA's" + at);
        check(aux_gap(OptimizerOptions::adam(0.05, 0.9, 0.99, 1e-8, 0.0, true), device) < 1e-12,
              "Adam with amsgrad = CORA's" + at);

        // the clipping of the joint norm
        const auto opt = torch::TensorOptions().dtype(torch::kDouble).device(torch::Device(device));
        torch::Tensor a = torch::ones({2}, opt).set_requires_grad(true),
                      b = torch::ones({1}, opt).set_requires_grad(true);
        a.mutable_grad() = torch::tensor({3.0, 0.0}, opt);
        b.mutable_grad() = torch::tensor({4.0}, opt);
        clip_grad_norm({a, b}, 1.0);
        const double norm = std::sqrt(a.grad().square().sum().item<double>() +
                                      b.grad().square().sum().item<double>());
        check(std::abs(norm - 1.0) < 1e-5,
              "clip_grad_norm scales the joint norm to the threshold" + at);
        a.mutable_grad() = torch::tensor({0.3, 0.0}, opt);
        b.mutable_grad() = torch::tensor({0.4}, opt);
        clip_grad_norm({a, b}, 1.0);
        check(std::abs(a.grad()[0].item<double>() - 0.3) < 1e-12,
              "no clipping below the threshold" + at);
    }
    return test::finish("train optimizer (libtorch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
