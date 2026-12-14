// display - the fields of a linear parametric system: its matrix set, input matrix and offset
//
// The system x' = A x + B u + c with A in a matrix zonotope has the fields A (the matrix zonotope),
// B (n, m) and c (n) (absent if it has none) and the type (constant or varying parameters), as
// LinParamSys(A, B, c) takes them. Code builds a system of constant parameters only (C++ names the
// type as an enum); MATLAB's linParamSys takes a matZonotope, which has no code here.
//
// Syntax:
//           std::string text = sys.display();
//           std::cout << sys;
//           Record r = sys.record();
//
// Inputs:
//           sys - a linear parametric system
//
// Outputs:
//           text - the block "LinParamSys (2 states, 1 input, 2 outputs):" and the fields
//           r - the class, the summary and the fields A, B, c and type
//
// See also: Dynamics::display, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@linParamSys/display.m
// CORA: contDynamics/@linParamSys/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"

#include <string>

#include <memory>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Record LinParamSys::record_impl() const {
    // 1. the matrix zonotope, then the matrices and the type
    const bool constant = type_ == ParamType::constant;
    // 2. result: code builds a system of constant parameters
    return Record{
        .type = "LinParamSys",
        .summary = dims_summary(),
        .fields = {{"A", std::make_shared<const Record>(A_.record())},
                   {"B", optional_field(B_)},
                   {"c", c_},
                   {"type", std::string(constant ? "constant" : "varying"), RecordField::derived}},
        .variable = "sys",
        .printable = constant};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
