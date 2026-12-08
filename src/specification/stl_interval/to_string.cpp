// to_string - the text of a time interval
//
// The bounds in brackets, a square bracket for a closed end and a round one for an open end, as
// "[0, 2)"; the empty interval is "{}". The operator << of a stream writes the same text.
//
// Syntax:
//           text = I.to_string();
//           std::cout << I;
//
// Inputs:
//           I - a time interval
//
// Outputs:
//           text - the interval as text
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl_interval.h"

#include <ostream>
#include <sstream>
#include <string>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

std::string StlInterval::to_string() const {
    // check inputs
    InputChecks checks;

    // 1. the empty interval
    if (empty_) {
        return "{}";
    }
    // 2. a stream
    std::ostringstream os;
    // 3. bounds with brackets for closed or open ends
    os << (lc_ ? '[' : '(') << lower_ << ", " << upper_ << (rc_ ? ']' : ')');
    // 4. the text
    return os.str();
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
