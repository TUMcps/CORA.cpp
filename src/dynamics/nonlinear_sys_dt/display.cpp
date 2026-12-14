// display - the fields of a discrete-time nonlinear system: its equation and its dimensions
//
// One line per state, x1(k+1) and the right-hand side of f written from its expression tree (the
// states x1, x2, ..., the inputs u1, u2, ... at step k), then one per output, y1(k) and that of g,
// unless the output is the state; a long right-hand side is cut with "…", of more than 10 the
// first and last 3 are shown. The numbers stand in the summary, the sampling time after the
// equations. The functions are given as C++ or Python functions, which code does not print: the
// system has no code.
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

/// The fields of the components: the name and the step ("x" "(k+1)": x1(k+1)) and the right-hand
/// side over n states and the inputs.
std::vector<RecordField> aux_equations(const std::vector<tensor::Expr> &f, const std::string &name,
                                       const std::string &step, int64_t n) {
    std::vector<RecordField> fields;
    fields.reserve(f.size());
    for (std::size_t i = 0; i < f.size(); ++i) {
        fields.push_back({name + std::to_string(i + 1) + step,
                          f[i].to_string([n](int v) { return aux_variable(v, n); }),
                          RecordField::derived | RecordField::equation});
    }
    return fields;
}

/// Whether the outputs are the n states themselves, y = x.
bool aux_is_state(const std::vector<tensor::Expr> &g, int64_t n) {
    bool same = int64_t(g.size()) == n;
    for (std::size_t i = 0; same && i < g.size(); ++i) {
        const tensor::ExprView v = g[i].view();
        same = v.op == tensor::ExprOp::var && v.index == int(i);
    }
    return same;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Record NonlinearSysDT::record_impl() const {
    // 1. the right-hand sides of the states, x1(k+1)
    std::vector<RecordField> fields = aux_equations(state_.expressions(), "x", "(k+1)", dim());
    // 2. those of the outputs, y1(k), unless the output is the state
    if (!aux_is_state(output_.expressions(), dim())) {
        const std::vector<RecordField> outputs =
            aux_equations(output_.expressions(), "y", "(k)", dim());
        fields.insert(fields.end(), outputs.begin(), outputs.end());
    }
    // 3. the sampling time
    fields.push_back({"time_step", time_step(), RecordField::derived});

    // 4. result: the equations and the sampling time; no code builds the functions
    return Record{.type = "NonlinearSysDT",
                  .summary = dims_summary(),
                  .fields = fields,
                  .variable = "sys",
                  .printable = false};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
