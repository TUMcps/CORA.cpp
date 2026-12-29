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
// Last update:   25-December-2026
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <optional>
#include <vector>

namespace cora::lean {

/// What the input solution of one step is computed from, apart from the series.
struct LinParamInputs {
    /// The input matrix, none for no input matrix.
    std::optional<cora::Tensor> B;
    /// The offset (n).
    cora::Tensor c;
    /// The centered input set.
    cora::sets::Zonotope U;
    /// The constant input (m).
    cora::Tensor u_trans;
    /// The step.
    double r;
    /// The order of the input set.
    int order;
};

/// A matrix zonotope A with one generator, whose series CORALean computes (every dtype).
struct LinParamInputProblem {
    /// The inputs, the step and the order.
    LinParamInputs inputs;
    /// The system matrix.
    cora::sets::Zonotope A;
    /// The Taylor order of the series of A.
    int taylor_terms;
};

/// A matrix zonotope A with any number of generators, whose mixed series CORALean computes (every
/// dtype).
struct LinParamMixedProblem {
    /// The inputs, the step and the order.
    LinParamInputs inputs;
    /// The system matrix.
    cora::sets::Zonotope A;
    /// The Taylor order of the series of A.
    int taylor_terms;
    /// The number of matrix-zonotope powers.
    int intermediate_terms;
};

/// A series that is supplied (no guaranteed dtype).
struct LinParamSuppliedProblem {
    /// The inputs, the step and the order.
    LinParamInputs inputs;
    /// The matrix-zonotope powers.
    std::vector<cora::sets::Zonotope> zono_powers;
    /// The interval powers.
    std::vector<cora::sets::Interval> int_powers;
    /// The remainder.
    cora::sets::Interval remainder;
    /// The norm of the system matrix.
    double norm_A;
};

/// The answer: the input solution, its constant part, the curvature of the constant input and the
/// correction mapping F.
struct LinParamInputAnswer {
    /// The input solution.
    Zonotope input;
    /// Its constant part.
    Zonotope translation;
    /// The curvature of the constant input.
    Zonotope correction;
    /// The correction mapping.
    Interval F;
};

/// The input solution of one step of CORALean, the series computed from A.
LinParamInputAnswer lin_param_input(const LinParamInputProblem &problem);

/// The input solution of one step of CORALean for time-varying parameters.
LinParamInputAnswer lin_param_input_varying(const LinParamMixedProblem &problem);

/// The input solution of one step of CORALean for constant parameters.
LinParamInputAnswer lin_param_input_const(const LinParamMixedProblem &problem);

/// The input solution of one step of CORALean on a supplied series.
LinParamInputAnswer lin_param_input_supplied(const LinParamSuppliedProblem &problem);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
