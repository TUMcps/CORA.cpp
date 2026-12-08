// stl_cmp_dual - the comparison read from the other side
//
// a < b is b > a and a <= b is b >= a, so < and > swap and <= and >= swap.
//
// Syntax:
//           res = stl_cmp_dual(op);
//
// Inputs:
//           op - a comparison:
//             StlCmp::lt   <
//             StlCmp::le   <=
//             StlCmp::gt   >
//             StlCmp::ge   >=
//
// Outputs:
//           res - the comparison with the sides exchanged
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

StlCmp stl_cmp_dual(StlCmp op) {
    // 1. the dual comparison: < and > swap, <= and >= swap
    switch (op) {
    case StlCmp::lt:
        return StlCmp::gt;
    case StlCmp::le:
        return StlCmp::ge;
    case StlCmp::gt:
        return StlCmp::lt;
    case StlCmp::ge:
        return StlCmp::le;
    }
    // 2. any other comparison is a bug
    CORA_FAIL(Error::report_to_dev, "stl_cmp_dual: an unknown comparison");
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
