// test_neural_network_evaluate_degenerate_torch - a point set has finite autograd gradients
//
// Through tanh and sigmoid a batch of zonotopes with zero generators (radius 0, also at the
// pre-activation 0 where the slope of the line is 1 or 1/4) has the loss of its output center and
// the size of its generators; autograd's gradient in the weights is finite and equal to
// float64 finite differences.
//
// CORA: nn/@neuralNetwork/evaluateZonotopeBatch.m
// CORA authors: Lukas Koller
// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#include "cora/global/backend/torch.h"
#include "cora/nn/neural_network/neural_network.h"
#include "testing.h"

#include <torch/torch.h>

#include <cmath>

using namespace cora;
using test::check;

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The loss of a layer W, b followed by the activation on the point sets (c, 0): the center and
/// the sizes of the generators (the line's error generator included).
torch::Tensor aux_loss(const torch::Tensor &W, const torch::Tensor &b, Activation act,
                       const torch::Tensor &c, const torch::Tensor &G) {
    const NeuralNetwork nn({{from_torch(W), from_torch(b)}}, {act});
    const ZonotopeBatch Y = nn.evaluate_zonotope_batch(from_torch(c), from_torch(G), {});
    return to_torch(Y.c).sum() + to_torch(Y.G).abs().sum();
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    const auto options = torch::TensorOptions().dtype(torch::kDouble);
    for (const Activation act : {Activation::tanh, Activation::sigmoid}) {
        // the pre-activations of the points: 0 (the slope at its extreme) and away from it
        const torch::Tensor c = torch::tensor({{0.0, 0.0}, {0.3, -0.2}, {1.0, 0.5}}, options);
        const torch::Tensor G = torch::zeros({3, 2, 2}, options);
        torch::Tensor W = torch::tensor({{0.5, -0.4}, {0.7, 0.2}}, options).set_requires_grad(true);
        torch::Tensor b = torch::tensor({0.0, 0.1}, options).set_requires_grad(true);
        // autograd's gradient of the loss in the weights
        const torch::Tensor loss = aux_loss(W, b, act, c, G);
        const auto grads = torch::autograd::grad({loss}, {W, b});
        double gap = 0.0;
        bool finite = true;
        for (std::size_t k = 0; k < 2; ++k) {
            torch::Tensor &p = k == 0 ? W : b;
            // central differences of the same loss, entry by entry
            const torch::Tensor flat = p.detach().view({-1}).clone();
            for (int64_t i = 0; i < flat.numel(); ++i) {
                const double h = 1e-6; // NOLINT(tolerance): the step of the finite differences
                torch::Tensor up = flat.clone(), down = flat.clone();
                up[i] += h;
                down[i] -= h;
                const auto at = [&](const torch::Tensor &v) {
                    const torch::Tensor w = k == 0 ? v.view(W.sizes()) : W.detach();
                    const torch::Tensor d = k == 1 ? v.view(b.sizes()) : b.detach();
                    return aux_loss(w, d, act, c, G).item<double>();
                };
                // the loss at the two perturbed weights
                const double fd = (at(up) - at(down)) / (2 * h);
                const double ad = grads[k].view({-1})[i].item<double>();
                finite = finite && std::isfinite(ad);
                gap = std::max(gap, std::abs(ad - fd));
                if (!std::isfinite(ad) || std::abs(ad - fd) > 1e-6)
                    std::printf("act %d param %zu entry %ld ad %g fd %g\n", int(act), k, long(i),
                                ad, fd);
            }
        }
        check(finite, "the gradient through a point set is finite");
        check(gap < 1e-6, "the gradient through a point set matches finite differences");
    }
    return test::finish("neuralNetwork evaluate degenerate sets");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
