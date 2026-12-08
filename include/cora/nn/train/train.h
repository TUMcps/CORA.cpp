// train - train a network: CORA's neuralNetwork/train on libtorch
//
// train() is the convenience: it puts the network in a NeuralNetworkModule, the data in a torch
// dataset and DataLoader (torch's random sampler, seeded), the method's loss and torch's optimizer
// into fit() (trainer.h), and returns a new network and the losses; the network given is not
// changed. The losses of the methods (loss.h) and fit() are usable on their own. Needs the torch
// backend and a dense chain; a build without libtorch, or another backend, is the error
//
// Syntax:
//           TrainResult r = train(nn, x, t, val_x, val_t, SetOptions{...}, TrainOptions{});
//
// Inputs:
//           nn - a dense chain, x, t - the training inputs and targets (N, in), (N, out) on the
//           torch backend, val_x, val_t - the validation data (may be undefined), method - one of
//           the method options, options - the trainer's
//
// Outputs:
//           r.network - the trained network (the dtype and device of nn), r.loss - TrainHistory
//
// See also: cora/nn/train/options.h, cora/nn/train/loss.h, cora/nn/train/trainer.h
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA:notSupported.
// CORA: nn/@neuralNetwork/train.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/options.h"

#include <cstdint>
#include <ostream>
#include <vector>

namespace cora::nn {

/// CORA's loss struct: the loss of each iteration (center: of the output's center, vol: the set's
/// size, train: total) and of each validation (at the iterations val_iter, 1-based).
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

/// Trains `nn` on (x, t) with validation on (val_x, val_t) by the method of `method`; with `log`
/// the table of the losses is printed every print_freq iterations.
TrainResult train(const NeuralNetwork &nn, const Tensor &x, const Tensor &t, const Tensor &val_x,
                  const Tensor &val_t, const MethodOptions &method = PointOptions{},
                  const TrainOptions &options = {}, std::ostream *log = nullptr);

/// Whether this build can train (it has libtorch).
bool can_train();

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
