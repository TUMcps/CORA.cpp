// display - the fields of a linear system: its matrices
//
// The system x' = A x + B u, y = C x has the fields A (n, n), B (n, m) and C (p, n), as
// LinearSys(A, B, C) takes them; B is absent for an autonomous system, C for the output y = x.
// MATLAB's linearSys(A, B, c, C) has the offset c between them, which a LinearSys does not have.
//
// Syntax:
//           std::string text = sys.display();
//           std::cout << sys;
//           Record r = sys.record();
//
// Inputs:
//           sys - a linear system
//
// Outputs:
//           text - the block "LinearSys (3 states, 1 input, 3 outputs):" and the matrices
//           r - the class, the summary and the fields A, B and C
//
// See also: Dynamics::display, cora/global/display.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@linearSys/display.m
// CORA: contDynamics/@linearSys/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/linear_sys/linear_sys.h"


namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Record LinearSys::record_impl() const {
    // 1. result: the matrices, B and C if the system has them; MATLAB's offset c is absent
    return Record{.type = "LinearSys",
                  .summary = dims_summary(),
                  .fields = {{"A", A()}, {"B", optional_field(B_)}, {"C", optional_field(C_)}},
                  .matlab = "linearSys",
                  .matlab_order = {"A", "B", "c", "C"},
                  .variable = "sys"};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
