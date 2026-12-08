// train - train a network: CORA's neuralNetwork/train on libtorch
//
// The entry point: it validates the options (CORA's validateNNoptions) and hands over to the
// training of priv_train.cpp, which builds the module, the data loader, the loss and the optimizer
// and runs fit; a build without libtorch has priv_train_unavailable.cpp instead, which says so
// (CORA:notSupported), and so does a tensor of another backend.
//
// Syntax:
//           TrainResult r = train(nn, x, t, val_x, val_t, SetOptions{}, TrainOptions{});
//
// See also: cora/nn/train/train.h, cora/nn/train/trainer.h
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Set-based training for neural network verification",
//        Transactions on Machine Learning Research, 2025.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/train/train.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/options.h"

#include "nn/train/private/priv_train.h"

#include <ostream>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

TrainResult train(const NeuralNetwork &nn, const Tensor &x, const Tensor &t, const Tensor &val_x,
                  const Tensor &val_t, const MethodOptions &method, const TrainOptions &options,
                  std::ostream *log) {
    // check inputs
    InputChecks checks;

    // 1. validate the options
    options.validate();
    // 2. validate the method
    validate(method);
    // 3. the training
    return priv_train(nn, x, t, val_x, val_t, method, options, log);
}

bool can_train() { return priv_can_train(); }

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
