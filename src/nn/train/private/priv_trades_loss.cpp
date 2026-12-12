// priv_trades_loss - the distance to an adversarial output
//
// L(y) + 1 / lambda L_rob: the objective of the outputs y plus that of the outputs z at the points
// of a PGD attack against the clean softmax(y) as the target; without lambda only the first. CORA
// takes softmax(y) as a constant target (detached; the original TRADES lets the gradient flow
// through it).
//
// Syntax:
//           auto loss = priv_trades_loss(TradesOptions{});
//           LossValue v = (*loss)(net, x, t);
//
// See also: cora/nn/train/loss.h, priv_loss_common.h
//
// References:
//    [1] H. Zhang, Y. Yu, J. Jiao, E. Xing, L. El Ghaoui, M. Jordan. "Theoretically principled
//        trade-off between robustness and accuracy", ICML 2019.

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
#include "cora/nn/train/options/trades_options.h"
#include "nn/train/private/priv_loss_common.h"
#include "nn/train/private/priv_losses.h"

#include <memory>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

class TradesLoss final : public TorchLoss {
  public:
    explicit TradesLoss(const TradesOptions &options)
        : TorchLoss(options.objective, options.seed), o_(options) {}

    LossValue operator()(const NeuralNetwork &net, const Tensor &xt, const Tensor &tt) override {
        const torch::Tensor x = to_torch(xt), t = to_torch(tt);
        const double noise = o_.perturbation.noise * scale_;
        // without noise every method is the point loss (CORA)
        if (noise == 0.0) {
            return priv_point_value(objective_, net, xt, tt);
        }
        const torch::Tensor y = priv_outputs(net, x);
        torch::Tensor total = priv_objective(objective_, t, y);
        if (o_.lambda > 0.0) {
            const auto [l, u] = priv_input_box(o_.perturbation, x, noise);
            const torch::Tensor start = x + noise * (2.0 * priv_uniform_like(generator_, x) - 1.0);
            const torch::Tensor adversarial = priv_pgd_attack(net, start, t, noise, o_.pgd, l, u);
            const torch::Tensor z = priv_outputs(net, adversarial);
            total = total + 1.0 / o_.lambda * priv_objective(objective_, y.softmax(1).detach(), z);
        }
        return priv_value(total, total, torch::zeros({}, total.options()));
    }

  private:
    TradesOptions o_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

std::unique_ptr<Loss> priv_trades_loss(const TradesOptions &options) {
    // 1. the loss of the options
    return std::make_unique<TradesLoss>(options);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
