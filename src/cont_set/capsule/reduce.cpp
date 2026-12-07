// reduce - the order reduction of a capsule
//
// A capsule has one generator, so reducing it returns the same capsule.
//
// Syntax:
//           Cres = C.reduce(order);
//
// Inputs:
//           C - a capsule of dimension n
//           order - the target order, checked by the common entry
//
// Outputs:
//           Cres - the same capsule
//
// See also: Zonotope::reduce

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@capsule/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "global/format.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set Capsule::reduce_impl(int) const { return *this; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
