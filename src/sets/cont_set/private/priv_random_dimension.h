// priv_random_dimension - the dimension of a random set when none is given
//
// Syntax:
//           int64_t n = priv_random_dimension(rng, maximum);
//           int64_t n = priv_random_dimension(rng);
//
// Inputs:
//           rng - random numbers
//           maximum - the largest dimension; optional, default: 10
//
// Outputs:
//           n - a uniform integer in 1..maximum
//
// See also: EmptySet::generate_random, Fullspace::generate_random

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's generateRandom calls randi inside each class

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"

#include <cstdint>

namespace cora::sets {

/// A dimension uniform in 1..maximum.
int64_t priv_random_dimension(Rng &rng, int64_t maximum = 10);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
