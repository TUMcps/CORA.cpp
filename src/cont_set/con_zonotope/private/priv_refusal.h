// priv_refusal - a helper of the functions of ConZonotope that several files share
//
// See also: priv_refusal.cpp

// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"

namespace cora {

/// Why the data are no constrained zonotope, if they are none.
detail::Refusal priv_refusal(const Tensor &c, const Tensor &G, const Tensor &A, const Tensor &b);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
