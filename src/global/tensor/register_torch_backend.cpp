// register_torch_backend - registers torch's tensors in a build without libtorch
//
// A build without libtorch keeps torch's name and id 2 reserved. Torch's tensors can still come by
// another route: the Python package registers a backend written in Python on the torch of the
// environment (any version, CPU or CUDA). It takes the reserved name and id here, as a built-in
// backend, so that `backend("torch")` and $CORACPP_BACKEND=torch work as with libtorch. Where
// libtorch is built in, or torch was registered before, it raises Error::wrong_value: the
// compiled backend takes precedence.
//
// Syntax:
//           id = register_torch_backend(factory);
//           id = register_torch_backend(factory, doc);
//
// Inputs:
//           factory - makes the backend of a spec; it gets the device and the options
//           doc - a description, devices and options, for backends(); optional, default: none
//
// Outputs:
//           id - the id of torch, 2
//
// See also: register_backend, backends, backend

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the backends of Tensor replace MATLAB's matrices; registering them is new

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/backend_registry.h"
#include "global/tensor/private/priv_backend_registry.h"

#include <cstdint>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

uint8_t register_torch_backend(BackendFactory factory, const BackendDoc &doc) {
    // 1. the reserved entry of torch, filled once
    return priv_register_torch(std::move(factory), doc);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
