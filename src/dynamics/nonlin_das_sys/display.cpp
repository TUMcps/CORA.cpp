// display - the fields of a differential-algebraic system: its equation and its dimensions
//
// The equation x' = f(x, y, u), 0 = g(x, y, u) and the numbers in the summary. The functions are
// given as C++ or Python functions, which code cannot print: the system has no code.
//
// Syntax:
//           std::string text = sys.display();
//           std::cout << sys;
//           Record r = sys.record();
//
// Inputs:
//           sys - a nonlinear differential-algebraic system
//
// Outputs:
//           text - the block "NonlinDASys (2 states, 1 input, 2 outputs):" and the equation
//           r - the class, the summary and the fields equation and algebraic
//
// See also: Dynamics::display, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@nonlinDASys/display.m
// CORA: contDynamics/@nonlinDASys/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"

#include <string>


namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Record NonlinDASys::record_impl() const {
    // 1. result: the equation; no code builds the functions
    return Record{.type = "NonlinDASys",
                  .summary = dims_summary(),
                  .fields = {{"equation", std::string("x' = f(x, y, u), 0 = g(x, y, u)"),
                              RecordField::derived},
                             {"algebraic", constraint_dim(), RecordField::derived}},
                  .variable = "sys",
                  .printable = false};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
