// priv_mix - the SplitMix64 mix of a counter into a seed
//
// See also: priv_mix.cpp

// Authors:       Claude Sonnet 5.5
// Written:       29-September-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include <cmath>
#include <cstdint>

namespace cora {

/// SplitMix64, to turn a counter into an uncorrelated seed.
std::uint64_t priv_mix(std::uint64_t z);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
