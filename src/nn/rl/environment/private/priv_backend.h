// priv_backend - a helper of the functions of CtrlEnvironment that several files share
//
// See also: priv_backend.cpp

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <torch/torch.h>

#include <string>

namespace cora::nn::rl {

/// The name of the backend of tensors on the device ("torch:cpu", "torch:cuda:0").
std::string priv_backend(const torch::Device &device);

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
