// priv_grain - a helper of the functions of Rng that several files share
//
// See also: priv_grain.cpp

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

// Below this many numbers a thread fan-out costs more than the work (read by the OpenMP pragma).
[[maybe_unused]] constexpr std::size_t kGrain = 1 << 14;

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
