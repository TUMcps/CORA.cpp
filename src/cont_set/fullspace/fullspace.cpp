// fullspace - the class of the whole space R^n
//
//           F = R^n
//
// A set that holds only its dimension n. Immutable: every operation returns a new set. n = 0 is
// allowed; the operations that need a point of R^0 raise Error::not_supported. A point p is the
// interval [p, p] wherever a set is an operand.
//
// Syntax:
//           Fullspace F(n);
//           Fullspace F = Fullspace::inf(n);
//           Fullspace F = Fullspace::enclose_points(points);
//           Fullspace F = Fullspace::generate_random(rng);
//           Fullspace F = Fullspace::generate_random(rng, n);
//
// Inputs:
//           n - the dimension, an integer >= 0
//           points - points (..., N, n)
//           rng - the generator of the random numbers
//
// Outputs:
//           F - the whole space of n dimensions; the one of the dimension of the points; a random
//             one has the dimension n, or a random integer in 1..10 if n is not given
//
// Operators:
//           M * F (linear_map), s * F, F * s
//
// See also: cora/cont_set/cont_set.h, cora/cont_set/interval/interval.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      01-December-2026 (Tobias Ladner)

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/dim.m
// CORA: contSet/@fullspace/fullspace.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/dimension_set.h"

#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Fullspace::Fullspace(int64_t n) : DimensionSet(kClassId, n) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
