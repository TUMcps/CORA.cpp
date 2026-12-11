// priv_train_unavailable - training in a build without libtorch: the error that says so
//
// Syntax:
//           TrainResult r = priv_train(nn, x, t, val_x, val_t, method, options, log);
//
// See also: cora/nn/train/train.h, priv_train.cpp
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/options/method_options.h"
#include "cora/nn/train/options/train_options.h"
#include "cora/nn/train/train.h"
#include "nn/train/private/priv_train.h"

#include <ostream>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

TrainResult priv_train(const NeuralNetwork &, const Tensor &, const Tensor &, const Tensor &,
                       const Tensor &, const MethodOptions &, const TrainOptions &,
                       std::ostream *) {
    // 1. refused: this build has no libtorch
    CORA_FAIL(Error::not_supported,
              "train: training needs libtorch (autograd); this build has none");
}

bool priv_can_train() {
    // 1. no training without libtorch
    return false;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
