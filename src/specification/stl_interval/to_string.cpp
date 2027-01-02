// to_string - the text of a time interval
//
// The bounds in brackets, a square bracket for a closed end and a round one for an open end, as
// "[0, 2)"; the empty interval is "{}". A bound has the fewest digits that read back as the
// number. The operator << of a stream writes the same text.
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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.6
// Written:       24-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl_interval.h"

#include <charconv>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The shortest text that reads back as the number: windows are told apart by their texts.
std::string aux_number(double x) {
    char buf[64];
    return {buf, std::to_chars(buf, buf + sizeof buf, x).ptr};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string StlInterval::to_string() const {
    // check inputs
    InputChecks checks;

    // 1. the empty interval
    if (empty_) {
        return "{}";
    }
    // 2. bounds with brackets for closed or open ends
    return (lc_ ? "[" : "(") + aux_number(lower_) + ", " + aux_number(upper_) + (rc_ ? "]" : ")");
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
