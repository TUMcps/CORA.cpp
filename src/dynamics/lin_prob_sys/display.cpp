// display - the text of a linear system driven by white noise
//
// The class, the sizes and the matrices A, B and C.
//
// Syntax:
//           std::cout << sys;
//           std::string s = sys.display();
//
// Inputs:
//           sys - a linear system driven by white noise
//
// Outputs:
//           s - the block of the system as text
//
// See also: LinearSys::display

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linProbSys/display.m
// CORA: contDynamics/@linProbSys/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"

#include <utility>
#include <vector>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Record LinProbSys::record_impl() const {
    // 1. the equation and the matrices, B only if there are inputs
    std::vector<RecordField> fields = {
        {"x'", B_ ? "A x + B u + C w" : "A x + C w", RecordField::derived | RecordField::equation},
        {"A", A_}};
    // 2. the input matrix
    if (B_) {
        fields.emplace_back("B", *B_);
    }
    // 3. the noise matrix
    fields.emplace_back("C", C_);
    // 4. the record, whose fields build the system again
    return Record{.type = "LinProbSys",
                  .summary = dims_summary(),
                  .fields = std::move(fields),
                  .variable = "sys"};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
