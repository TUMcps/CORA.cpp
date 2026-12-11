// priv_point_loss - the loss of the outputs at the points
//
// The regular training: the objective of the network's outputs at the batch points, with the
// gradient of autograd through the network. Every method takes this path when the noise is 0, so
// the robust losses fall back on it.
//
// Syntax:
//           auto loss = priv_point_loss(PointOptions{});
//           LossValue v = (*loss)(net, x, t);
//
// See also: cora/nn/train/loss.h, priv_loss_common.h
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/loss.h"
#include "cora/nn/train/options/point_options.h"
#include "nn/train/private/priv_loss_common.h"
#include "nn/train/private/priv_losses.h"

#include <memory>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

class PointLoss final : public TorchLoss {
  public:
    explicit PointLoss(const PointOptions &options) : TorchLoss(options.objective, 0) {}

    LossValue operator()(const NeuralNetwork &net, const Tensor &x, const Tensor &t) override {
        return priv_point_value(objective_, net, x, t);
    }
};

} // namespace


// ===========================================  MAIN  =========================================== //

std::unique_ptr<Loss> priv_point_loss(const PointOptions &options) {
    // 1. the loss of the options
    return std::make_unique<PointLoss>(options);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
