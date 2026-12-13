// priv_train - the training behind train(): with libtorch, or the error that there is none
//
// Syntax:
//           TrainResult r = priv_train(nn, x, t, val_x, val_t, method, options, verbose);
//
// See also: cora/nn/train/train.h, priv_train.cpp, priv_train_unavailable.cpp
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/train.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/options/method_options.h"
#include "cora/nn/train/options/train_options.h"
#include "cora/nn/train/train.h"


namespace cora::nn {

/// train() of validated options: libtorch's (priv_train.cpp) or CORA:notSupported (without it).
TrainResult priv_train(const NeuralNetwork &nn, const Tensor &x, const Tensor &t,
                       const Tensor &val_x, const Tensor &val_t, const MethodOptions &method,
                       const TrainOptions &options, bool verbose);

/// Whether this build has libtorch.
bool priv_can_train();

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
