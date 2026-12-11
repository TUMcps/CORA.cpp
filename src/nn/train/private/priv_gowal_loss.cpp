// priv_gowal_loss - interval bound propagation
//
// kappa L(y) + (1 - kappa) L(z): the objective of the outputs and of the worst-case logits z of the
// interval bounds of the noise ball (evaluate_interval_batch), with kappa ramped from 1 to
// options.kappa over the noise's ramp-up. The backward pass is autograd's through the midpoint and
// the radius (the sign of W), or the manual interval backward pass (custom_backward).
//
// Syntax:
//           auto loss = priv_gowal_loss(GowalOptions{});
//           LossValue v = (*loss)(net, x, t);
//
// See also: cora/nn/train/loss.h, priv_loss_common.h
//
// References:
//    [1] S. Gowal et al. "Scalable verified training for provably robust image classification",
//        ICCV 2019.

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
#include "cora/nn/train/options/gowal_options.h"
#include "nn/train/private/priv_loss_common.h"
#include "nn/train/private/priv_losses.h"

#include <memory>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

class GowalLoss final : public TorchLoss {
  public:
    explicit GowalLoss(const GowalOptions &options)
        : TorchLoss(options.objective, 0), o_(options) {}

    LossValue operator()(const NeuralNetwork &net, const Tensor &xt, const Tensor &tt) override {
        const torch::Tensor x = to_torch(xt), t = to_torch(tt);
        const double noise = o_.perturbation.noise * scale_;
        // without noise every method is the point loss (CORA)
        if (noise == 0.0) {
            return priv_point_value(objective_, net, xt, tt);
        }
        const double kappa = o_.kappa + (1.0 - scale_) * (1.0 - o_.kappa);
        const torch::Tensor clean = priv_objective(objective_, t, priv_outputs(net, x));
        const auto [l, u] = priv_input_box(o_.perturbation, x, noise);
        const auto [lower, upper] = priv_interval(net, o_.custom_backward, l, u);
        const torch::Tensor robust =
            priv_objective(objective_, t, priv_worst_case(t, lower, upper));
        const torch::Tensor total = kappa * clean + (1.0 - kappa) * robust;
        return priv_value(total, total, torch::zeros({}, total.options()));
    }

  private:
    GowalOptions o_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

std::unique_ptr<Loss> priv_gowal_loss(const GowalOptions &options) {
    // 1. the loss of the options
    return std::make_unique<GowalLoss>(options);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
