// display - the text of a nonlinear system with uncertain parameters
//
// The class, the sizes, the dynamics written in x, u and p, and whether the parameters are
// constant.
//
// Syntax:
//           std::cout << sys;
//           std::string s = sys.display();
//
// Inputs:
//           sys - a nonlinear system with uncertain parameters
//
// Outputs:
//           s - the block of the system as text
//
// See also: NonlinearSys::display

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinParamSys/display.m
// CORA: contDynamics/@nonlinParamSys/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/global/expr.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The name of variable i of n states, m inputs and the parameters behind them.
std::string aux_name(int i, int64_t n, int64_t m) {
    if (i < n) {
        return "x" + std::to_string(i + 1);
    }
    return i < n + m ? "u" + std::to_string(i - n + 1) : "p" + std::to_string(i - n - m + 1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Record NonlinParamSys::record_impl() const {
    // 1. the right-hand side of each component, the variables named x, u and p
    std::vector<RecordField> fields;
    // 2. one equation per component
    for (const Expr &f : joint_.expressions()) {
        fields.push_back({"x" + std::to_string(fields.size() + 1) + "'",
                          f.to_string([this](int i) { return aux_name(i, n_, m_); }),
                          RecordField::derived | RecordField::equation});
    }
    // 3. whether the parameters are constant
    fields.push_back({"type", std::string(type_ == ParamType::constant ? "constant" : "varying"),
                      RecordField::derived});
    // 4. the record; no code builds the functions
    return Record{.type = "NonlinParamSys",
                  .summary = dims_summary() + ", " + counted(q_, "parameter"),
                  .fields = fields,
                  .variable = "sys",
                  .printable = false};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
