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

/// Adds a backend to the registry; the checks of register_backend.
uint8_t priv_register_backend(const std::string &name, BackendFactory factory,
                              const BackendDoc &doc, bool replace);

/// The backend of a spec name[:device][,option]..., made by its factory on the first request of
/// the spec and kept for the program.
const Tensor::Backend &priv_backend(const std::string &spec);

/// The live registrations in the order of their ids.
std::vector<BackendInfo> priv_backends();

/// The name of the registration of an id.
const char *priv_backend_name(uint8_t id);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
