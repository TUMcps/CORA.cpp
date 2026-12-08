// rng - the generator Rng: its constructor and the home of its draws
//
// Rng holds a seed and the number of draws made so far; the constructor is inline in rng.h. The
// draws are the members uniform and normal, in uniform.cpp and normal.cpp.
//
// Syntax:
//           Rng rng(seed);
//
// Inputs:
//           seed - the seed of the streams of all draws (64-bit integer)
//
// Outputs:
//           rng - a generator that has made no draw
//
// See also: uniform, normal, rng.h

// Authors:       Claude Sonnet 5.5
// Written:       29-September-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB supplies rand and randn; the generator is part of the library.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"

#include <cmath>

namespace cora {


// ===========================================  MAIN  =========================================== //


} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
