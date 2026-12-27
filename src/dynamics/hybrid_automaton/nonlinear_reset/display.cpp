// display - the record of a nonlinear reset
//
// The reset x+ = f(x, u) by its components.
//
// Syntax:
//           reset.record();
//           std::cout << reset;
//
// Inputs:
//           reset - a nonlinear reset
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
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The name of variable i: x1, ..., then u1, ...
std::string aux_variable(int i, int64_t n) {
    return i < n ? "x" + std::to_string(i + 1) : "u" + std::to_string(i - n + 1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Record NonlinearReset::record() const {
    // 1. one equation per state after the jump
    std::vector<RecordField> fields;
    fields.reserve(f_.size());
    // 2. every component as an equation
    for (std::size_t i = 0; i < f_.size(); ++i) {
        // the component as text
        fields.push_back({"x" + std::to_string(i + 1) + "+",
                          f_[i].to_string([this](int v) { return aux_variable(v, n_); }),
                          RecordField::derived | RecordField::equation});
    }
    // 3. result: the equations
    return Record{.type = "NonlinearReset",
                  .summary = counted(n_, "state") + " to " + counted(post_state_dim(), "state") +
                             ", " + counted(m_, "input"),
                  .fields = fields,
                  .variable = "reset",
                  .printable = false};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
