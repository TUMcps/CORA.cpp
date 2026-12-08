// priv_unit - a helper of the functions of Taylm that several files share
//
// See also: priv_unit.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/taylm/taylm.h"

#include <cstdint>

namespace cora::sets {

/// The monomial with exponent 1 at variable i and 0 elsewhere.
Taylm::Monomial priv_unit(int64_t vars, int64_t i);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
