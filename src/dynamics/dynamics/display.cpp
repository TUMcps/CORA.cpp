// display - the block that shows a system: its class, a summary and its fields
//
// Each class lists its fields once, in record() (its file display.cpp): a linear system its
// matrices, a nonlinear one its equation. The block, its JSON object and the code that builds the
// system again are all made from that list (cora/global/display.h), as MATLAB's display and
// printSystem read the properties that getPrintSystemInfo names. The operator << of a stream
// prints the block; with OutputFormat::json the JSON object.
//
// Syntax:
//           std::string text = sys.display();
//           std::cout << sys;
//
// Inputs:
//           sys - a system
//
// Outputs:
//           text - the block: "LinearSys (3 states, 1 input, 3 outputs):" and one line per field,
//             in the style of standard output; the JSON object with OutputFormat::json
//
// See also: LinearSys::record_impl, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@contDynamics/display.m
// CORA: contDynamics/@contDynamics/getPrintSystemInfo.m
// CORA: contDynamics/@contDynamics/printSystem.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/global/settings.h"

#include <string>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

std::string Dynamics::display() const {
    // check inputs
    InputChecks checks;

    // 1. the block of the fields of the class
    return cora::display(*this);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
