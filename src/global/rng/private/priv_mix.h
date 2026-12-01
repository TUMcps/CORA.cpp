// priv_mix - a helper of the functions of Rng that several files share
//
// See also: priv_mix.cpp

// Authors:       Claude Sonnet 5.5
// Written:       29-September-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"

#include <algorithm>
#include <cmath>

namespace cora {

/// SplitMix64, to turn a counter into an uncorrelated seed.
std::uint64_t priv_mix(std::uint64_t z);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
