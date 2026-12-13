// train - train a network on libtorch by a method: the entry point
//
// The entry point validates the options of the trainer and of the method (Error::wrong_value,
// Error::wrong_field_value or Error::not_supported for a value out of its range) and hands over to
// the training of priv_train.cpp, which builds the module, the data loader, the loss and the
// optimizer and runs fit. A build without libtorch has priv_train_unavailable.cpp instead, which
// raises Error::not_supported, and so does a tensor of another backend.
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
//           method - the method and its options (default PointOptions)
//           options - the trainer's options (default TrainOptions)
//           verbose - whether the CORA table of the losses is printed (default: false)
//
// Outputs:
//           r - the trained network (r.network) and the loss history (r.loss)
//           ok - whether this build can train
//
// See also: cora/nn/train/train.h, cora/nn/train/trainer.h
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Set-based training for neural network verification",
//        Transactions on Machine Learning Research, 2025.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   13-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/train/train.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/options/method_options.h"
#include "cora/nn/train/options/train_options.h"

#include "nn/train/private/priv_train.h"


namespace cora::nn {


// ===========================================  MAIN  =========================================== //

TrainResult train(const NeuralNetwork &nn, const Tensor &x, const Tensor &t, const Tensor &val_x,
                  const Tensor &val_t, const MethodOptions &method, const TrainOptions &options,
                  bool verbose) {
    // check inputs
    InputChecks checks;

    // 1. validate the options
    options.validate();
    // 2. validate the method
    validate(method);
    // 3. the training
    return priv_train(nn, x, t, val_x, val_t, method, options, verbose);
}

bool can_train() { return priv_can_train(); }

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
