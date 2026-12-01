// operators - the operators of LinearSys
//
// See also: linear_sys

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

// =======================================  operator<<  ======================================= //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

std::ostream &operator<<(std::ostream &out, const LinearSys &sys) { return out << sys.display(); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
