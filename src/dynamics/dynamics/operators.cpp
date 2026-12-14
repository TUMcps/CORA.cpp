// operators - the stream operator of a system: its block
//
// Syntax:
//           out << sys;
//
// Inputs:
//           sys - a system
//
// Outputs:
//           out - the stream, with the block that display gives (plain off a terminal)
//
// See also: display, cora/global/display.h

// CORA.cpp only: the operator prints what display gives

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/global/display.h"

#include <ostream>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// =======================================  operator<<  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

/// Writes the block of the system to the stream, plain off a terminal.
std::ostream &operator<<(std::ostream &out, const Dynamics &sys) {
    write_display(out, sys.record());
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
