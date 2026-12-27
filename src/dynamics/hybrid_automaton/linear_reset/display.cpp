// display - the record of a linear reset
//
// The reset x+ = A x + B u + c by its matrices; B and c only if it has them.
//
// Syntax:
//           reset.record();
//           std::cout << reset;
//
// Inputs:
//           reset - a linear reset
//
// Outputs:
//           -
//
// See also: cora/global/display.h

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA shows a reset inside its transition

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"

#include <string>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Record LinearReset::record() const {
    // 1. result: the matrices and the offset
    return Record{.type = "LinearReset",
                  .summary = counted(pre_state_dim(), "state") + " to " +
                             counted(post_state_dim(), "state") + ", " +
                             counted(input_dim(), "input"),
                  .fields = {{"A", A_}, {"B", optional_field(B_)}, {"c", optional_field(c_)}},
                  .variable = "reset",
                  .printable = false};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
