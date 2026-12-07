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

#include "specification/stl/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

const StlInterval &Stl::interval() const { return node_->interval; }

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
