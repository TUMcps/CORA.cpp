// priv_backend - a helper of the functions of CtrlEnvironment that several files share
//
// See also: priv_backend.h

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "nn/rl/environment/private/priv_backend.h"

#include <string>

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

/// The name of the backend of tensors on the device ("torch:cpu", "torch:cuda:0").
std::string priv_backend(const torch::Device &device) { return "torch:" + device.str(); }

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
