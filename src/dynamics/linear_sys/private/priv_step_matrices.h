// priv_step_matrices - the matrices and the input solution of the steps of a system
//
// What the steppers of "standard" and "wrapping_free" start from: e^{A dt}, the correction matrix,
// the number of steps and the input solution of one step.
//
// Syntax:
//           StepMatrices m = priv_step_matrices(sys, problem, options);
//
// Inputs:
//           sys - the system
//           problem - initial_set, input_set (none: no input) and t_final
//           options - time_step and taylor_terms of the algorithm
//
// Outputs:
//           m - e^{A dt}, the correction matrix, the number of steps and the input solution
//
// See also: priv_standard_stepper.h, priv_wrapping_free_steps.h

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the matrices the two steppers share; CORA computes them inline
// CORA.cpp: coracpp/linearSys/step_matrices

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "dynamics/linear_sys/private/priv.h"

#include <optional>

namespace cora::dynamics::alg {

/// The matrices of the steps: e^{A dt}, the correction matrix, the number of steps and the input
/// solution of one step (none: no input).
struct StepMatrices {
    Tensor e_adt;
    sets::Interval F;
    int steps;
    std::optional<InputSolution> in;
};

/// The matrices of the steps of the system for the problem and the options of the algorithm.
template <class S, class Options>
StepMatrices priv_step_matrices(const LinearSys &sys, const ReachProblem<S> &problem,
                                const Options &options) {
    // 1. e^{A dt}, the curvature matrix and the number of steps
    Tensor e_adt = (sys.A() * options.time_step).expm();
    sets::Interval F = sys.correction_matrix_state(options.time_step, options.taylor_terms);
    const int steps = priv_num_steps(problem.t_final, options.time_step);
    // 2. the input solution of one step, if there is an input set
    std::optional<InputSolution> in;
    if (problem.input_set) {
        in = sys.input_solution(*problem.input_set, options.time_step, options.taylor_terms);
    }
    // 3. the matrices
    return {std::move(e_adt), std::move(F), steps, std::move(in)};
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
