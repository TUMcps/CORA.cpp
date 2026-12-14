// display - the fields of a nonlinear ARX model: its equation and its dimensions
//
// One line per output, y1(k) and the right-hand side of f written from its expression tree over
// the past outputs y1(k-1), ..., y1(k-p) and the inputs u1(k), ..., u1(k-p); a long right-hand side
// is cut with "…", of more than 10 the first and last 3 are shown. The numbers stand in the
// summary, the order and the sampling time after the equations. The functions are given as C++ or
// Python functions, which code does not print: the system has no code.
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
#include "cora/global/expr.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The name of variable i of f: the window of the p past outputs (q each, oldest first), then the
/// p + 1 latest inputs (m each, oldest first): y1(k-2), ..., u1(k).
std::string aux_variable(int i, int64_t q, int64_t m, int64_t p) {
    const bool output = i < p * q;
    const int64_t j = output ? i : i - p * q, width = output ? q : m;
    const int64_t lag = p - j / width;
    return (output ? "y" : "u") + std::to_string(j % width + 1) +
           (lag == 0 ? "(k)" : "(k-" + std::to_string(lag) + ")");
}

/// The fields of the q outputs: y1(k) and the right-hand side.
std::vector<RecordField> aux_equations(const std::vector<tensor::Expr> &f, int64_t q, int64_t m,
                                       int64_t p) {
    std::vector<RecordField> fields;
    fields.reserve(f.size());
    for (std::size_t i = 0; i < f.size(); ++i) {
        fields.push_back({"y" + std::to_string(i + 1) + "(k)",
                          f[i].to_string([q, m, p](int v) { return aux_variable(v, q, m, p); }),
                          RecordField::derived | RecordField::equation});
    }
    return fields;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Record NonlinearARX::record_impl() const {
    // 1. the right-hand side of each output, y1(k)
    std::vector<RecordField> fields = aux_equations(f_.expressions(), output_dim(), m_, p_);
    // 2. the order and the sampling time
    fields.push_back({"order", order(), RecordField::derived});
    fields.push_back({"time_step", time_step(), RecordField::derived});

    // 3. result: the equations, the order and the sampling time; no code builds the functions
    return Record{.type = "NonlinearARX",
                  .summary = dims_summary(),
                  .fields = fields,
                  .variable = "sys",
                  .printable = false};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
