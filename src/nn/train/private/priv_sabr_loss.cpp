// priv_sabr_loss - interval bounds around an adversarial point
//
// The objective of the worst-case logits of a small interval (radius lambda / 2 of the noise ball's
// width) around the end of a PGD attack from a random point of the ball, the center clamped so that
// the interval stays within a radius of the ball. Only the robust loss is minimized.
//
// Syntax:
//           auto loss = priv_sabr_loss(SabrOptions{});
//           LossValue v = (*loss)(net, x, t);
//
// See also: cora/nn/train/loss.h, priv_loss_common.h
//
// References:
//    [1] M. N. Mueller, F. Eckert, M. Fischer, M. Vechev. "Certified training: small boxes are all
//        you need", ICLR 2023.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/loss.h"
#include "cora/nn/train/options/sabr_options.h"
#include "nn/train/private/priv_loss_common.h"
#include "nn/train/private/priv_losses.h"

#include <memory>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

class SabrLoss final : public TorchLoss {
  public:
    explicit SabrLoss(const SabrOptions &options)
        : TorchLoss(options.objective, options.seed), o_(options) {}

    LossValue operator()(const NeuralNetwork &net, const Tensor &xt, const Tensor &tt) override {
        const torch::Tensor x = to_torch(xt), t = to_torch(tt);
        const double noise = o_.perturbation.noise * scale_;
        // without noise every method is the point loss (CORA)
        if (noise == 0.0) {
            return priv_point_value(objective_, net, xt, tt);
        }
        const auto [inf, sup] = priv_input_space(o_.perturbation, x);
        const torch::Tensor L = torch::max(inf, x - noise), U = torch::min(sup, x + noise);
        const torch::Tensor start = L + (U - L) * priv_uniform_like(generator_, x);
        const torch::Tensor r = o_.lambda / 2.0 * (U - L);
        torch::Tensor center = priv_pgd_attack(net, start, t, noise, o_.pgd, L, U);
        center = torch::min(U + r, torch::max(L - r, center));
        const auto [lower, upper] = priv_interval(net, o_.custom_backward, center - r, center + r);
        const torch::Tensor loss = priv_objective(objective_, t, priv_worst_case(t, lower, upper));
        return priv_value(loss, loss, torch::zeros({}, loss.options()));
    }

  private:
    SabrOptions o_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

std::unique_ptr<Loss> priv_sabr_loss(const SabrOptions &options) {
    // 1. the loss of the options
    return std::make_unique<SabrLoss>(options);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
