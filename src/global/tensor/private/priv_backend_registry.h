// priv_backend_registry - a helper of the functions of Tensor that several files share
//
// See also: priv_backend_registry.cpp

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/backend_registry.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora {

/// What the registry may do to a Backend that nobody else may: set its name and id.
struct PrivBackendAccess {
    /// Gives the backend the name and id of its registration.
    static void identify(Tensor::Backend &backend, uint8_t id, const std::string &name) {
        backend.id_ = id;
        backend.name_ = name;
    }
};

/// Adds a backend to the registry; the checks of register_backend.
uint8_t priv_register_backend(const std::string &name, BackendFactory factory,
                              const BackendDoc &doc, bool replace);

/// Fills torch's reserved id 2 in a build without libtorch; the checks of register_torch_backend.
uint8_t priv_register_torch(BackendFactory factory, const BackendDoc &doc);

/// The backend `backend`, name[:device][,option]..., made by its factory on the first request of
/// that string and kept for the program.
const Tensor::Backend &priv_backend(const std::string &backend);

/// The live registrations in the order of their ids.
std::vector<BackendInfo> priv_backends();

/// The name of the registration of an id.
const char *priv_backend_name(uint8_t id);

/// Whether the backend of an id allows threads of the library (Backend::allows_threads).
bool priv_backend_threads(uint8_t id);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
