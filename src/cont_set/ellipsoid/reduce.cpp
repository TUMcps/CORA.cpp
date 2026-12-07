// reduce - the order reduction of an ellipsoid
//
// An ellipsoid has no generators to reduce, so the result is the ellipsoid itself.
//
// Syntax:
//           Eres = E.reduce(order);
//
// Inputs:
//           E - ellipsoid
//           order - the target order, checked by the generic entry and otherwise ignored
//
// Outputs:
//           Eres - the same ellipsoid
//
// See also: Capsule::reduce

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "global/format.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set Ellipsoid::reduce_impl(int) const { return *this; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
