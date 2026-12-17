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
    /// The input matrix, none for no input matrix.
    std::optional<cora::Tensor> B;
    /// The offset (n).
    cora::Tensor c;
    /// The centered input set.
    cora::sets::Zonotope U;
    /// The constant input (m).
    cora::Tensor u_trans;
    /// The matrix-zonotope powers of the series.
    std::vector<cora::sets::Zonotope> zono_powers;
    /// The interval powers of the series.
    std::vector<cora::sets::Interval> int_powers;
    /// The remainder of the series.
    cora::sets::Interval remainder;
    /// The step.
    double r;
    /// The factorials (j + 1)!.
    std::vector<double> fact;
    /// The lower ends of the boxes.
    std::vector<double> lowers;
    /// Liou's phi.
    double phi;
    /// The norm of the system matrix.
    double norm_A;
    /// Whether B U + c holds the origin.
    bool holds;
    /// The order of the input set.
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
