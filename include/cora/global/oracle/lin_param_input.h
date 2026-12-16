// lin_param_input - lean::lin_param_input, CORALean's input solution of a linear parametric system
//
// Syntax:
//           lean::LinParamInputAnswer r = lean::lin_param_input(problem);
//
// Inputs:
//           problem - the system's B and c, the inputs, the series, the weights and the order
//
// Outputs:
//           r - the input solution, its constant part and the curvature of the constant input
//
// See also: lean/request.h, dynamics/lin_param_sys/private/priv_input_solution.cpp

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <optional>
#include <vector>

namespace cora::lean {

/// What the input solution of one step is computed from.
struct LinParamInputProblem {
    /// The input matrix, none for no input matrix, and the offset c (n).
    std::optional<cora::Tensor> B;
    cora::Tensor c;
    /// The centered input set and the constant input (m).
    cora::sets::Zonotope U;
    cora::Tensor u_trans;
    /// The series: the matrix-zonotope powers, the interval powers and the remainder.
    std::vector<cora::sets::Zonotope> zono_powers;
    std::vector<cora::sets::Interval> int_powers;
    cora::sets::Interval remainder;
    /// The step, the factorials (j + 1)!, the lower ends of the boxes, Liou's phi and the norm.
    double r;
    std::vector<double> fact, lowers;
    double phi, norm_A;
    /// Whether B U + c holds the origin, and the order of the input set.
    bool holds;
    int order;
};

/// The answer: the input solution, its constant part and the curvature of the constant input.
struct LinParamInputAnswer {
    /// The input solution.
    Zonotope input;
    /// Its constant part.
    Zonotope translation;
    /// The curvature of the constant input.
    Zonotope correction;
};

/// The input solution of one step of CORALean.
LinParamInputAnswer lin_param_input(const LinParamInputProblem &problem);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
