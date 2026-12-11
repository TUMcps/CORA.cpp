// priv_randn - a helper of the functions of Agent that several files share
//
// See also: priv_randn.h

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "nn/rl/agent/private/priv_randn.h"

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

/// Normal values of a shape from the seeded CPU generator, on the device of `options`.
torch::Tensor priv_randn(c10::IntArrayRef shape, torch::Generator &generator,
                         const torch::TensorOptions &options) {
    // 1. normal values from the seeded CPU generator, moved to the device of the options
    return torch::randn(shape, generator, torch::TensorOptions().dtype(torch::kFloat64))
        .to(options);
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
