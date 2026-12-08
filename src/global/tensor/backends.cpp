// backends - the registered backends of Tensor
//
// Lists what register_backend and the library registered, in the order of the ids: name, id, what
// the backend is, its devices and options as far as it says, and whether it is built in. A backend
// that was replaced is left out. The list is a copy; a backend registered later is not in it.
//
// Syntax:
//           list = backends();
//
// Outputs:
//           list - one BackendInfo per registered name: name, id, description, devices, options,
//             built_in
//
// See also: register_backend, backend_name_of, backend

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the backends of Tensor replace MATLAB's matrices; registering them is new

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/backend_registry.h"
#include "global/tensor/private/priv_backend_registry.h"

#include <vector>

namespace cora {


// ===========================================  MAIN  =========================================== //

std::vector<BackendInfo> backends() {
    // 1. the live registrations
    return priv_backends();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
