// stl_cmp_negate - the comparison that holds exactly where a comparison fails
//
// < and >= swap, <= and > swap; the sides stay.
//
// Syntax:
//           res = stl_cmp_negate(op);
//
// Inputs:
//           op - a comparison:
//             StlCmp::lt   <
//             StlCmp::le   <=
//             StlCmp::gt   >
//             StlCmp::ge   >=
//
// Outputs:
//           res - the comparison that fails where op holds
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Stl, split from stl.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/specification/stl.h"

#include <cmath>
#include <cstdio>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

StlCmp stl_cmp_negate(StlCmp op) {
    // 1. the comparison that holds where op fails
    switch (op) {
    case StlCmp::lt:
        return StlCmp::ge;
    case StlCmp::le:
        return StlCmp::gt;
    case StlCmp::gt:
        return StlCmp::le;
    case StlCmp::ge:
        return StlCmp::lt;
    }
    // 2. any other comparison is a bug
    CORA_FAIL(Error::report_to_dev, "stl_cmp_negate: an unknown comparison");
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
