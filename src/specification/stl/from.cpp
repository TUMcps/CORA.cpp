// from - the start of the time window of a formula
//
// The infimum of the window of a temporal operator (the delay of a next). A formula without a
// window (a comparison, a connective or a constant) has none: the result is NaN.
//
// Syntax:
//           t = phi.from();
//
// Inputs:
//           phi - a formula
//
// Outputs:
//           t - the lower bound of the window, NaN if there is none
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of Stl, split from stl.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"
#include "specification/stl/private/priv_node.h" // IWYU pragma: keep

#include <cmath>
#include <cstdio>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

double Stl::from() const { return node_->interval.infimum().value; }

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
