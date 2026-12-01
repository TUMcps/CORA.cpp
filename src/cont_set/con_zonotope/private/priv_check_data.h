// priv_check_data - a helper of the functions of ConZonotope that several files share
//
// See also: priv_check_data.cpp

// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"

namespace cora {

/// Why the data are no constrained zonotope, if they are none.
void priv_check_data(const Tensor &c, const Tensor &G, const Tensor &A, const Tensor &b);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
