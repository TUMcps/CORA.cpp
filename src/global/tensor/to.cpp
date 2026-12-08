// to - the same tensor on another device or in another dtype
//
// With a device name, moves the entries to the CPU ("cpu"; the empty string too), to a CUDA
// device ("gpu" or "cuda" for device 0, "cuda:<index>") or to a device of a type that a backend
// made (device_type); an unknown name raises Error::wrong_value. A tensor already there is returned
// as it is. The eigen and lean backends run on the CPU only and raise Error::wrong_value for any
// other device, so a CUDA device needs the torch backend. With a dtype, converts the entries to it
// (the same dtype returns the tensor as it is).
//
// Syntax:
//           R = T.to(device);
//           R = T.to(dtype);
//
// Inputs:
//           T - a tensor of any shape
//           device - the target device; any string as parse_device reads it
//           dtype - the number type of the result, DType::float64 or DType::float32; the lean
//             backend has float64 only and raises Error::not_supported for float32
//
// Outputs:
//           R - the tensor on the device or in the dtype (...), the shape of T, with its gradient
//             history
//
// See also: parse_device, backend, tensor

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <string>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Tensor::to(const std::string &device) const {
    // 1. the device of the name, which the backend moves the entries to
    return Tensor(impl_->to(parse_device(device)));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
