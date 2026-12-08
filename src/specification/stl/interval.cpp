// interval - the time window of a formula
//
// The window of a finally, globally, until or release; the point [a, a] of a next. The window of
// any other formula is the empty interval.
//
// Syntax:
//           I = phi.interval();
//
// Inputs:
//           phi - a formula
//
// Outputs:
//           I - the window (StlInterval)
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of Stl, split from stl.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "specification/stl/private/priv_node.h" // IWYU pragma: keep

#include <cmath>
#include <cstdio>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

const StlInterval &Stl::interval() const { return node_->interval; }

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
