// priv_backend_name - a helper of the functions of Tensor that several files share
//
// See also: priv_backend_name.cpp

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace cora {

/// The names of the backends by id.
const char *priv_backend_name(uint8_t id);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
