// display - the fields of a nonlinear ARX model: its equation and its dimensions
//
// The equation y(k) = f(y(k-1), ..., y(k-p), u(k), ..., u(k-p)) and the numbers in the summary. The
// functions are given as C++ or Python functions, which code cannot print: the system has no code.
//
// Syntax:
//           std::string text = sys.display();
//           std::cout << sys;
//           Record r = sys.record();
//
// Inputs:
//           sys - a nonlinear ARX model
//
// Outputs:
//           text - the block "NonlinearARX (2 states, 1 input, 2 outputs):" and the equation
//           r - the class, the summary and the fields equation, order and time_step
//
// See also: Dynamics::display, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow, Tobias Ladner
// CORA: contDynamics/@nonlinearARX/display.m
// CORA: contDynamics/@nonlinearARX/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"

#include <string>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Record NonlinearARX::record_impl() const {
    // 1. result: the equation; no code builds the functions
    return Record{
        .type = "NonlinearARX",
        .summary = dims_summary(),
        .fields = {{"equation", std::string("y(k) = f(y(k-1), ..., y(k-p), u(k), ..., u(k-p))"),
                    RecordField::derived},
                   {"order", order(), RecordField::derived},
                   {"time_step", time_step(), RecordField::derived}},
        .variable = "sys",
        .printable = false};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
