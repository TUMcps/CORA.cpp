// to_string - the text of a time interval, as CORA's display
//
// Syntax:
//           text = I.to_string();   std::cout << I;
//
// Inputs:
//           (none)
//
// Outputs:
//           text - the interval as "[lb, ub)"
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl_interval.h"

#include <ostream>
#include <sstream>

namespace cora {


// ===========================================  MAIN  =========================================== //

std::string StlInterval::to_string() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    if (empty_) return "{}";
    std::ostringstream os;
    os << (lc_ ? '[' : '(') << lower_ << ", " << upper_ << (rc_ ? ']' : ')');
    return os.str();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
