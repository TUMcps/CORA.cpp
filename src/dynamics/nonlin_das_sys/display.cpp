// display - the fields of a differential-algebraic system: its equation and its dimensions
//
// One line per state, x1' and the right-hand side of f, then one per constraint 0 = g, g1 and its
// right-hand side, both written from their expression trees (the states x1, x2, ..., the algebraic
// variables y1, y2, ..., the inputs u1, u2, ...); a long right-hand side is cut with "…", of more
// than 10 the first and last 3 are shown. The numbers stand in the summary. The functions are
// given as C++ or Python functions, which code does not print: the system has no code.
//
// Syntax:
//           std::string text = sys.display();
//           std::cout << sys;
//           Record r = sys.record();
//
// Inputs:
//           sys - a nonlinear differential-algebraic system
//
// Outputs:
//           text - the block "NonlinDASys (2 states, 1 input, 2 outputs):" and the equation
//           r - the class, the summary and the fields equation and algebraic
//
// See also: Dynamics::display, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@nonlinDASys/display.m
// CORA: contDynamics/@nonlinDASys/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/expr.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The name of variable i: the n states x1, x2, ..., the p algebraic variables y1, y2, ..., then
/// the inputs u1, u2, ...
std::string aux_variable(int i, int64_t n, int64_t p) {
    return i < n       ? "x" + std::to_string(i + 1)
           : i < n + p ? "y" + std::to_string(i - n + 1)
                       : "u" + std::to_string(i - n - p + 1);
}

/// The fields of the components: the name and its mark ("x" "'": x1') and the right-hand side.
std::vector<RecordField> aux_equations(const std::vector<tensor::Expr> &f, const std::string &name,
                                       const std::string &mark, int64_t n, int64_t p) {
    std::vector<RecordField> fields;
    fields.reserve(f.size());
    for (std::size_t i = 0; i < f.size(); ++i) {
        fields.push_back({name + std::to_string(i + 1) + mark,
                          f[i].to_string([n, p](int v) { return aux_variable(v, n, p); }),
                          RecordField::derived | RecordField::equation});
    }
    return fields;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Record NonlinDASys::record_impl() const {
    // 1. the right-hand sides of the states, x1', then those of the constraints, g1 (0 = g1)
    std::vector<RecordField> fields = aux_equations(f_, "x", "'", n_, p_);
    const std::vector<RecordField> constraints = aux_equations(g_, "g", "", n_, p_);
    fields.insert(fields.end(), constraints.begin(), constraints.end());
    // 2. the number of algebraic variables
    fields.push_back({"algebraic", constraint_dim(), RecordField::derived});

    // 3. result: the equations; no code builds the functions
    return Record{.type = "NonlinDASys",
                  .summary = dims_summary(),
                  .fields = fields,
                  .variable = "sys",
                  .printable = false};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
