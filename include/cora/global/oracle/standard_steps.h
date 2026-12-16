// standard_steps - lean::standard_steps, wrapping_free_steps and block_step of CORALean
//
// The steps of "standard" with an input, the steps of "wrapping_free" and one step of the blocks.
//
// Syntax:
//           lean::StepsProblem problem{X0, e_adt, F, input};
//           auto r = lean::standard_steps(problem, order, steps);
//           auto w = lean::wrapping_free_steps(problem, steps);
//           auto s = lean::block_step(block);
//
// Inputs:
//           problem - initial set, e^{A dt} (the backend's exponential), correction matrix and the
//             input solution of one step (PU, Pu (n), Cinput; none: no input)
//           order - order that bounds the sets
//           steps - number of steps
//           block - the sets, the step size and the matrices of one step on one block
//
// Outputs:
//           r - per step the set over the step and the set at its end
//           s - the eight sets of priv_one_step: at the end of the step, over it, the homogeneous
//             ones, the time-varying and the constant solution, the curvatures
//
// See also: lean/request.h, dynamics/linear_sys/private/priv_reach_standard.cpp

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
#include <utility>
#include <vector>

namespace cora::lean {

/// The sets of one step: the set over the step and the set at its end.
struct StandardStep {
    /// The set over the step.
    Zonotope interval;
    /// The set at the end of the step.
    Zonotope point;
};

/// The input solution of one step: the time-varying and the constant one, and the curvature.
struct StepInput {
    /// The time-varying input solution.
    cora::sets::Zonotope PU;
    /// The constant input solution (n).
    cora::Tensor Pu;
    /// The curvature of the input.
    cora::sets::Zonotope Cinput;
};

/// What the steps start from: the initial set, e^{A dt}, F and the input solution (none: no input).
struct StepsProblem {
    /// The initial set.
    cora::sets::Zonotope X0;
    /// The matrix exponential e^{A dt}.
    cora::Tensor e_adt;
    /// The correction matrix.
    cora::sets::Interval F;
    /// The input solution of one step.
    std::optional<StepInput> input;
};

/// The steps of "standard" with an input to the zonotope order.
std::vector<StandardStep> standard_steps(const StepsProblem &problem, int order, int steps);

/// The steps of "wrapping_free", with or without an input.
std::vector<StandardStep> wrapping_free_steps(const StepsProblem &problem, int steps);

/// The sets, the step size and the matrices of one step on one block.
struct BlockStepProblem {
    /// The state set, the input set and the constant input.
    cora::sets::Zonotope X, U, u;
    /// The step size.
    double dt;
    /// The matrix exponential e^{A dt}.
    cora::Tensor e_adt;
    /// The inverse of A, none for a singular A.
    std::optional<cora::Tensor> A_inv;
    /// A^i and its weight dt^(i+1)/(i+1)! for i = 1 to the Taylor order.
    std::vector<std::pair<cora::Tensor, double>> terms;
    /// The remainder of the exponential series and the correction matrices of state and input.
    cora::sets::Interval rem, F, G;
};

/// The eight sets of one step on one block, as CORA.cpp's priv_one_step lists them.
std::vector<Zonotope> block_step(const BlockStepProblem &block);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
