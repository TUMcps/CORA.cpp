// display - the fields of a nonlinear system: its equation and its dimensions
//
// The equation x' = f(x, u) and the numbers in the summary. The functions are given as C++ or
// Python functions, which code cannot print: the system has no code.
//
// Syntax:
//           std::string text = sys.display();
//           std::cout << sys;
//           Record r = sys.record();
//
// Inputs:
//           sys - a nonlinear system
//
// Outputs:
//           text - the block "NonlinearSys (2 states, 1 input, 2 outputs):" and the equation
//           r - the class, the summary and the fields equation
//
// See also: Dynamics::display, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@nonlinearSys/display.m
// CORA: contDynamics/@nonlinearSys/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"

#include <string>


namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Record NonlinearSys::record_impl() const {
    // 1. result: the equation; no code builds the functions
    return Record{.type = "NonlinearSys",
                  .summary = dims_summary(),
                  .fields =
                      {
                          {"equation", std::string("x' = f(x, u)"), RecordField::derived},
                      },
                  .variable = "sys",
                  .printable = false};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
