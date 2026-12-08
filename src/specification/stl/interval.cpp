// interval - the interval of Stl
//
// Syntax:
//           res = S.interval();
//
// Inputs:
//           -
//
// Outputs:
//           res - a StlInterval
//
// See also: stl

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
