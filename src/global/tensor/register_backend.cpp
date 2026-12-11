// register_backend - registers a backend of Tensor under a name
//
// Gives the factory a name and an id: from then on `backend("name")`, `BackendScope`,
// `set_default_backend` and $CORACPP_BACKEND find it, and every tensor of the backend carries the
// id. The name is made of letters, digits, '_', '-' and '.' and does not start with a digit. A
// taken name raises Error::wrong_value unless `replace` is set, and a built-in name (eigen, lean,
// torch) is never replaced. Replacing registers the name under a new id: tensors of the old backend
// keep working and do not mix with the new one's, and the backends that scopes and the default hold
// stay as they are.
//
// Syntax:
//           id = register_backend(name, factory);
//           id = register_backend(name, factory, doc);
//           id = register_backend(name, factory, doc, replace);
//
// Inputs:
//           name - the name of the backend: any string of letters, digits, '_', '-' and '.'
//           factory - makes the backend of a spec; it gets the device, the options and the id
//           doc - a description, devices and options, for backends(); optional, default: none
//           replace - whether a taken name is replaced; optional, default: false
//
// Outputs:
//           id - the id of the registration (0 to 255)
//
// See also: backends, backend_name_of, backend, BackendScope

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the backends of Tensor replace MATLAB's matrices; registering them is new

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/backend_registry.h"
#include "global/tensor/private/priv_backend_registry.h"

#include <cstdint>
#include <string>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

uint8_t register_backend(const std::string &name, BackendFactory factory, const BackendDoc &doc,
                         bool replace) {
    // 1. registered by a program, so not built in
    return priv_register_backend(name, std::move(factory), doc, replace);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
