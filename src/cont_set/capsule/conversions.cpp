// conversions - the constructors of a capsule from another set
//
// Each forwards to the member of the other set that computes the capsule.
//
// Syntax:
//           Capsule C(I);
//           Capsule C(Z);
//
// Inputs:
//           I - an interval of dimension n, not empty
//           Z - a zonotope of dimension n, not a batch
//
// Outputs:
//           C - a capsule that contains the interval I, or the zonotope Z
//
// See also: capsule, Interval::capsule, Zonotope::capsule

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the converting constructors only forward to the member of the other set

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Capsule::Capsule(const Interval &I) : Capsule(I.capsule()) {}

Capsule::Capsule(const Zonotope &Z) : Capsule(Z.capsule()) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
