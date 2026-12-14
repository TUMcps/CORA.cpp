// display - the fields of a discrete-time nonlinear system: its equation and its dimensions
//
// The equation x(k+1) = f(x(k), u(k)), y(k) = g(x(k), u(k)) and the numbers in the summary. The
// functions are given as C++ or Python functions, which code cannot print: the system has no code.
//
// Syntax:
//           std::string text = sys.display();
//           std::cout << sys;
//           Record r = sys.record();
//
// Inputs:
//           sys - a discrete-time nonlinear system
//
// Outputs:
//           text - the block "NonlinearSysDT (2 states, 1 input, 2 outputs):" and the equation
//           r - the class, the summary and the fields equation and time_step
//
// See also: Dynamics::display, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@nonlinearSysDT/display.m
// CORA: contDynamics/@nonlinearSysDT/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"

#include <string>


namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Record NonlinearSysDT::record_impl() const {
    // 1. result: the equation; no code builds the functions
    return Record{
        .type = "NonlinearSysDT",
        .summary = dims_summary(),
        .fields = {{"equation", std::string("x(k+1) = f(x(k), u(k)), y(k) = g(x(k), u(k))"),
                    RecordField::derived},
                   {"time_step", time_step(), RecordField::derived}},
        .variable = "sys",
        .printable = false};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
