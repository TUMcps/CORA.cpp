// priv_stream - a helper of the functions of Rng that several files share
//
// See also: priv_stream.cpp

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

// Numbers are drawn in chunks of this size, each from its own stream.
constexpr std::size_t kStream = 1 << 16;

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
