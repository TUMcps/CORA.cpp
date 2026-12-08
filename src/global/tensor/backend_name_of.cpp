// backend_name_of - the name that a backend id was registered under
//
// The error messages and Tensor::backend_name use it: "eigen" for backend_id::eigen, the name of a
// registered backend for its id. The backend of a replaced registration reads "<name> (replaced)",
// an id that nobody registered "unregistered backend". The text stays valid for the program.
//
// Syntax:
//           name = backend_name_of(id);
//
// Inputs:
//           id - the id of a backend, as a tensor carries it (Tensor::Impl::backend)
//
// Outputs:
//           name - the name of the registration
//
// See also: register_backend, backends, Tensor::backend_name

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the backends of Tensor replace MATLAB's matrices; registering them is new

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/backend_registry.h"
#include "global/tensor/private/priv_backend_registry.h"

#include <cstdint>

namespace cora {


// ===========================================  MAIN  =========================================== //

const char *backend_name_of(uint8_t id) {
    // 1. the name of the registration
    return priv_backend_name(id);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
