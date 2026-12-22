// operators - the stream operator of trajectories: its block
//
// Syntax:
//           out << traj;
//
// Inputs:
//           traj - trajectories
//
// Outputs:
//           out - the stream, with the block that display gives (plain off a terminal)
//
// See also: display, cora/global/display.h

// CORA.cpp only: the operator prints what display gives
// CORA.cpp: coracpp/global/trajectory_data

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/display.h"

#include <ostream>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// =======================================  operator<<  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

/// Writes the block of the trajectories to the stream, plain off a terminal.
std::ostream &operator<<(std::ostream &out, const Trajectory &traj) {
    write_display(out, traj.record());
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
