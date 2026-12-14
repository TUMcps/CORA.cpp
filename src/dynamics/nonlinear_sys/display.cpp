// display - the fields of a nonlinear system: its equations and its dimensions
//
// One line per state, in the order of the states: x1' and the right-hand side of f, written from
// its expression tree ("(1 - x1^2)*x2 - x1", the states x1, x2, ..., the inputs u1, u2, ...; y1,
// y2, ... for the components of an output equation); a long right-hand side is cut with "…", of
// more than 10 states the first and last 3 are shown. The numbers stand in the summary. The
// functions are given as C++ or Python functions, which code does not print: the system has no
// code.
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
#include "cora/global/expr.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The name of variable i of n states: x1, x2, ..., then the inputs u1, u2, ...
std::string aux_variable(int i, int64_t n) {
    return i < n ? "x" + std::to_string(i + 1) : "u" + std::to_string(i - n + 1);
}

/// The fields of the components: "x1'" (or "y1" with `prime` "") and the right-hand side.
std::vector<RecordField> aux_equations(const std::vector<tensor::Expr> &f, int64_t n,
                                       const std::string &prime) {
    std::vector<RecordField> fields;
    for (std::size_t i = 0; i < f.size(); ++i) {
        const std::string lhs = (prime.empty() ? "y" : "x") + std::to_string(i + 1) + prime;
        fields.push_back({lhs, f[i].to_string([n](int v) { return aux_variable(v, n); }),
                          RecordField::derived | RecordField::equation});
    }
    return fields;
}

/// Appends the output equation y = x of a system of states (`states`), whose outputs are its
/// states.
void aux_identity_output(std::vector<RecordField> &fields, bool states) {
    if (states) {
        fields.push_back({"y", "x", RecordField::derived | RecordField::equation});
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Record NonlinearSys::record_impl() const {
    // 1. the right-hand side of each component, x1' (y1 of an output equation)
    std::vector<RecordField> fields = aux_equations(f_, n_, r_ == n_ ? "'" : "");

    // 2. a system of states has no output function: its outputs are the states, y = x
    aux_identity_output(fields, r_ == n_);

    // 3. result: the equations; no code builds the functions
    return Record{.type = "NonlinearSys",
                  .summary = dims_summary(),
                  .fields = fields,
                  .variable = "sys",
                  .printable = false};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
