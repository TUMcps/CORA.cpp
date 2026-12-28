// operators - the stream operator of roads: their block
//
// Syntax:
//           out << R;
//
// Inputs:
//           R - a road
//
// Outputs:
//           out - the stream, with the block that display gives
//
// See also: display, cora/global/display.h

// CORA.cpp only: the operators print what display gives

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/road.h"
#include "cora/global/display.h"

#include <ostream>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //


// =======================================  operator<<  ======================================= //
// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

/// Writes the block of the road to the stream.
std::ostream &operator<<(std::ostream &out, const Road &R) {
    write_display(out, R.record());
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
