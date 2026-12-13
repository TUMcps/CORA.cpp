// train - train a network on libtorch with the loss of a method (points, sets, PGD, bounds, ...)
//
// train() puts the network in a NeuralNetworkModule, the data in a torch dataset and DataLoader
// (torch's random sampler, seeded), the method's loss and torch's optimizer into fit() (trainer.h),
// and returns a new network and the losses; the network given is not changed. Each iteration takes
// a mini-batch (B, in), (B, out), computes the loss of the method (loss.h) at the current weights,
// backpropagates it by autograd, clips the gradients if asked, and steps the optimizer, so that the
// gradient flows into every W and b. The validation loss is the loss at points. Raises
// Error::not_supported if the data are not tensors of the torch backend or the build has no
// libtorch, and Error::dimension_mismatch if the data are not rows (N, in) and (N, out).
//
// Syntax:
//           r = train(nn, x, t, val_x, val_t);
//           r = train(nn, x, t, val_x, val_t, method);
//           r = train(nn, x, t, val_x, val_t, method, options);
//           r = train(nn, x, t, val_x, val_t, method, options, verbose);
//           ok = can_train();
//
// Inputs:
//           nn - a dense chain
//           x - the training inputs (N, in) on the torch backend
//           t - the training targets (N, out) on the torch backend
//           val_x - the validation inputs (M, in), undefined or empty for none
//           val_t - the validation targets (M, out)
//           method - the method and its options, one of PointOptions (default), SetOptions,
//             MadryOptions, GowalOptions, TradesOptions, SabrOptions
//           options - the trainer's: optimizer, epochs, batch size, schedules, see TrainOptions
//           verbose - whether the CORA table of the losses is printed every print_freq
//             iterations (default: false)
//
// Outputs:
//           r - r.network, the trained network (the dtype and device of nn); r.loss, the
//             TrainHistory
//           ok - whether this build can train (it has libtorch)
//
// See also: cora/nn/train/options.h, cora/nn/train/loss.h, cora/nn/train/trainer.h
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Set-based training for neural network verification",
//        Transactions on Machine Learning Research, 2025.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA:notSupported.
// CORA: nn/@neuralNetwork/train.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/options/method_options.h"
#include "cora/nn/train/options/point_options.h"
#include "cora/nn/train/options/train_options.h"

#include <cstdint>
#include <vector>

namespace cora::nn {

/// The losses of a training: the loss of each iteration (center: of the output's center, vol: the
/// set's size, train: total) and of each validation (at the iterations val_iter, 1-based).
struct TrainHistory {
    /// The loss of the center per iteration.
    std::vector<double> center;
    /// The loss of the volume per iteration.
    std::vector<double> vol;
    /// The loss of the training per iteration.
    std::vector<double> train;
    /// The scale of the iterations.
    std::vector<double> iter_scale;
    /// The validation loss of the center.
    std::vector<double> val_center;
    /// The validation loss of the volume.
    std::vector<double> val_vol;
    /// The total validation loss.
    std::vector<double> val_total;
    /// The iterations of the validation.
    std::vector<int64_t> val_iter;
    double train_time = 0.0; ///< seconds
    /// Whether the training stopped early.
    bool stopped_early = false;
};

/// The trained network and the losses.
struct TrainResult {
    /// The trained network.
    NeuralNetwork network;
    /// The loss history of the training.
    TrainHistory loss;
};

/// Trains `nn` on (x, t) with validation on (val_x, val_t) by the method of `method`; with
/// `verbose` the CORA table of the losses is printed every print_freq iterations.
TrainResult train(const NeuralNetwork &nn, const Tensor &x, const Tensor &t, const Tensor &val_x,
                  const Tensor &val_t, const MethodOptions &method = PointOptions{},
                  const TrainOptions &options = {}, bool verbose = false);

/// Whether this build can train (it has libtorch).
bool can_train();

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
