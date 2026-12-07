// priv_randn - a helper of the functions of Agent that several files share
//
// See also: priv_randn.cpp

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <torch/torch.h>

namespace cora::nn::rl {

/// Normal values of a shape from the seeded CPU generator, on the device of `options`.
torch::Tensor priv_randn(c10::IntArrayRef shape, torch::Generator &generator,
                         const torch::TensorOptions &options);

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
