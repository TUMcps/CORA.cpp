// to - the to of Tensor
//
// Syntax:
//           res = T.to(device);
//           res = T.to(dtype);
//
// Inputs:
//           device - a std::string
//           dtype - a DType
//
// Outputs:
//           res - a Tensor
//
// See also: tensor

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include "cora/global/backend/eigen.h"
#include "cora/global/backend/lean.h"
#ifdef CORACPP_TORCH
#include "cora/global/backend/torch.h"
#endif

#include "cora/global/tensor/tolerance.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <ostream>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The device of a name: "cpu", "gpu" or "cuda" (device 0), "cuda:<index>".
Device aux_device(const std::string &name) {
    if (name.empty() || name == "cpu") {
        return {};
    }
    if (name == "gpu" || name == "cuda") {
        return {Device::Type::cuda, 0};
    }
    if (name.rfind("cuda:", 0) == 0) {
        return {Device::Type::cuda, static_cast<int8_t>(std::atoi(name.c_str() + 5))};
    }
    CORA_FAIL(Error::wrong_value,
              "CoraTensor: unknown device '" + name + "'; use cpu, gpu, cuda or cuda:<index>");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Tensor::to(const std::string &device) const { return Tensor(impl_->to(aux_device(device))); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
