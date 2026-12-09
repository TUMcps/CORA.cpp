// empty_set - the class of the empty set of n dimensions
//
//           E = {} in R^n
//
// A set without points: its only data is the dimension n. Immutable: every operation returns a new
// set. It has no batch (it holds no tensor). Its center is NaN (n), as the empty interval's, and it
// has no random points: the shape is (0, n).
//
// Syntax:
//           EmptySet E(n);
//           EmptySet E = EmptySet::empty(n);
//           EmptySet E = EmptySet::generate_random(rng);
//           EmptySet E = EmptySet::generate_random(rng, n);
//
// Inputs:
//           n - the dimension, an integer >= 0
//           rng - the generator of the random numbers
//
// Outputs:
//           E - the empty set of n dimensions; a random one has the dimension n, or a random
//             integer in 1..10 if n is not given
//
// Operators:
//           M * E (linear_map), s * E
//
// See also: cora/cont_set/cont_set.h, cora/cont_set/interval/interval.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/dim.m
// CORA: contSet/@emptySet/emptySet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/dimension_set.h"

#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

EmptySet::EmptySet(int64_t n) : DimensionSet(kClassId, n) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
