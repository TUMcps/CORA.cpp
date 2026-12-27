// operators - the stream operator of partitions: its block
//
// Syntax:
//           out << C;
//
// Inputs:
//           C - a partition
//
// Outputs:
//           out - the stream, with the block that display gives (plain off a terminal)
//
// See also: display, cora/global/display.h

// CORA.cpp only: the operator prints what display gives

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/display.h"

#include <ostream>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// =======================================  operator<<  ======================================= //
// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// Writes the block of the partition to the stream, plain off a terminal.
std::ostream &operator<<(std::ostream &out, const Partition &C) {
    write_display(out, C.record());
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
