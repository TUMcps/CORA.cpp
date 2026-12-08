// operators - the stream operator of LinearSys
//
// The operator prints the text of display.
//
// See also: display, linear_sys

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"

#include <ostream>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// =======================================  operator<<  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

/// Prints the matrices of the linear system.
std::ostream &operator<<(std::ostream &out, const LinearSys &sys) { return out << sys.display(); }

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
