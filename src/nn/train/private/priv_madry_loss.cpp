// priv_madry_loss - PGD adversarial points
//
// The objective on the outputs at the points of a PGD attack inside the noise ball (cut to the
// input space), started at a random point of the ball; the attack records no gradient.
//
// Syntax:
//           auto loss = priv_madry_loss(MadryOptions{});
//           LossValue v = (*loss)(net, x, t);
//
// See also: cora/nn/train/loss.h, priv_loss_common.h
//
// References:
//    [1] A. Madry, A. Makelov, L. Schmidt, D. Tsipras, A. Vladu. "Towards deep learning models
//        resistant to adversarial attacks", ICLR 2018.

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
#include "cora/nn/train/options/madry_options.h"
#include "nn/train/private/priv_loss_common.h"
#include "nn/train/private/priv_losses.h"

#include <memory>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

class MadryLoss final : public TorchLoss {
  public:
    explicit MadryLoss(const MadryOptions &options)
        : TorchLoss(options.objective, options.seed), o_(options) {}

    LossValue operator()(const NeuralNetwork &net, const Tensor &xt, const Tensor &tt) override {
        const torch::Tensor x = to_torch(xt), t = to_torch(tt);
        const double noise = o_.perturbation.noise * scale_;
        // without noise every method is the point loss (CORA)
        if (noise == 0.0) {
            return priv_point_value(objective_, net, xt, tt);
        }
        const auto [l, u] = priv_input_box(o_.perturbation, x, noise);
        const torch::Tensor start = x + noise * (2.0 * priv_uniform_like(generator_, x) - 1.0);
        const torch::Tensor adversarial = priv_pgd_attack(net, start, t, noise, o_.pgd, l, u);
        const torch::Tensor loss = priv_objective(objective_, t, priv_outputs(net, adversarial));
        return priv_value(loss, loss, torch::zeros({}, loss.options()));
    }

  private:
    MadryOptions o_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

std::unique_ptr<Loss> priv_madry_loss(const MadryOptions &options) {
    // 1. the loss of the options
    return std::make_unique<MadryLoss>(options);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
