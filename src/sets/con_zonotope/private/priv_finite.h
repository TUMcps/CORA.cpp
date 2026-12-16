// priv_finite - a helper that the files of ConZonotope and ProbZonotope share
//
// See also: priv_finite.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"


namespace cora::sets {

/// Whether every entry of t is finite.
bool priv_finite(const Tensor &t);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
