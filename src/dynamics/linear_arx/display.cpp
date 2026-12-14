// display - the fields of a linear ARX model: its output and input matrices and its sampling time
//
// The model y(k) = sum_i A_i y(k-i) + sum_i B_i u(k-i) has the fields A_bar (p, q, q), the output
// matrices A_1..A_p, B_bar (p + 1, q, m), the input matrices B_0..B_p, and the sampling time, as
// LinearARX(A_bar, B_bar, time_step) takes them. MATLAB's linearARX takes cell arrays, which have
// no code here.
//
// Syntax:
//           std::string text = sys.display();
//           std::cout << sys;
//           Record r = sys.record();
//
// Inputs:
//           sys - a linear ARX model
//
// Outputs:
//           text - the block "LinearARX (4 states, 1 input, 2 outputs):" and the fields
//           r - the class, the summary and the fields A_bar, B_bar and time_step
//
// See also: Dynamics::display, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow, Tobias Ladner
// CORA: contDynamics/@linearARX/display.m
// CORA: contDynamics/@linearARX/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/linear_arx/linear_arx.h"

#include <string>


namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Record LinearARX::record_impl() const {
    // 1. result: the matrices stacked by their delay, then the sampling time
    return Record{.type = "LinearARX",
                  .summary = dims_summary() + ", order " + std::to_string(order()),
                  .fields = {{"A_bar", A_bar_}, {"B_bar", B_bar_}, {"time_step", time_step()}},
                  .variable = "sys"};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
