// from - the from of Stl
//
// Syntax:
//           res = S.from();
//
// Inputs:
//           -
//
// Outputs:
//           res - a double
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

double Stl::from() const { return node_->interval.infimum().value; }

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
