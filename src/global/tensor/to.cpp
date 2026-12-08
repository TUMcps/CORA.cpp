// to - the same tensor on another device or in another dtype
//
// With a device name, moves the entries to the CPU ("cpu"; the empty string too) or to a CUDA
// device ("gpu" or "cuda" for device 0, "cuda:<index>"); an unknown name raises Error::wrong_value.
// A tensor already there is returned as it is. The eigen and lean backends run on the CPU only and
// raise Error::wrong_value for a CUDA device, so a CUDA device needs the torch backend. With a
// dtype, converts the entries to it (the same dtype returns the tensor as it is).
//
// Syntax:
//           R = T.to(device);
//           R = T.to(dtype);
//
// Inputs:
//           T - a tensor of any shape
//           device - the target device:
//             "cpu" (default)   the CPU; the empty string is the same
//             "gpu", "cuda"     CUDA device 0
//             "cuda:"           CUDA device i, the index after the colon: "cuda:1"
//           dtype - the number type of the result, DType::float64 or DType::float32; the lean
//             backend has float64 only and raises Error::not_supported for float32
//
// Outputs:
//           R - the tensor on the device or in the dtype (...), the shape of T, with its gradient
//             history
//
// See also: backend, tensor

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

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
