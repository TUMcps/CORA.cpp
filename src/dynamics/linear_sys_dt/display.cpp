// display - the fields of a discrete-time linear system: its matrices and its sampling time
//
// The system x(k+1) = A x(k) + B u(k) + c + E w(k), y(k) = C x(k) + D u(k) + k + F v(k) has the
// fields A, B, c, C, D, k, E and F (an absent one is empty) and the sampling time, as
// LinearSysDT(A, B, c, C, D, k, E, F, time_step) and MATLAB's linearSysDT(A, B, c, C, D, k, E, F,
// dt) take them.
//
// Syntax:
//           std::string text = sys.display();
//           std::cout << sys;
//           Record r = sys.record();
//
// Inputs:
//           sys - a discrete-time linear system
//
// Outputs:
//           text - the block "LinearSysDT (2 states, 1 input, 2 outputs):" and the fields
//           r - the class, the summary and the fields A, B, c, C, D, k, E, F and time_step
//
// See also: Dynamics::display, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@linearSysDT/display.m
// CORA: contDynamics/@linearSysDT/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"


namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Record LinearSysDT::record_impl() const {
    // 1. result: the matrices the system has, then the sampling time
    return Record{.type = "LinearSysDT",
                  .summary = dims_summary(),
                  .fields = {{"A", A_},
                             {"B", optional_field(B_)},
                             {"c", optional_field(c_)},
                             {"C", optional_field(C_)},
                             {"D", optional_field(D_)},
                             {"k", optional_field(k_)},
                             {"E", optional_field(E_)},
                             {"F", optional_field(F_)},
                             {"time_step", time_step()}},
                  .matlab = "linearSysDT",
                  .variable = "sys"};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
