// correction_matrix_state - the interval matrix F of the curvature between two time points
//
//           x(t) in (1 - t/dt) x(0) + (t/dt) x(dt) + F x(0)   for t in [0, dt]
//
// Between two time points a trajectory of x' = A x leaves the chord of its end points; F X encloses
// that for the set X at the first. F sums the terms i = 2..taylor_terms of the Taylor series of
// e^{A dt}, the term i weighted by the extremal value of (t^i - t) on [0, dt], with the positive
// and the negative parts of A^i going to the upper and the lower bound; the remainder past
// taylor_terms is added as the symmetric box [-W, W], W = |e^{|A| dt} - sum_{i <= taylor_terms}
// |A|^i dt^i / i!|.
//
// For one matrix A (n, n) without gradient, F is computed by priv_taylor_corrections, which bounds
// e^{|A| dt} by scaling and squaring in rounding to nearest (docs/cora-differences.md). A batch of
// matrices, a matrix that needs a gradient and a stiff A whose powers overflow take the matrix
// exponential directly. The environment variable CORACPP_TAYLOR=entrywise takes the entrywise
// matrices at the admissible order instead.
//
// Syntax:
//           Interval F = sys.correction_matrix_state(time_step, taylor_terms);
//
// Inputs:
//           sys - a linear system with A (..., n, n)
//           time_step - the step size dt, positive
//           taylor_terms - the order of the Taylor series, at least 1
//
// Outputs:
//           F - the interval matrix (..., n, n)
//
// Errors:
//           Error::wrong_value - time_step <= 0 or taylor_terms < 1
//
// See also: correction_matrix_input, expm_remainder, homogeneous_solution

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/taylorMatrices.m
// CORALean: ContDynamics/LinearSys/Operations/TaylorMatricesFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv.h"
#include "cont_dynamics/linear_sys/private/priv_closed_form_step.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The elementwise bound W on the series past the last term: |e^{|A| dt} - series|.
Tensor aux_remainder(const Tensor &Aabs, double time_step, const Tensor &series) {
    return ((Aabs * time_step).expm() - series).abs();
}


/// The sums of the extremal terms of the series for the lower and the upper bound of F, and the
/// series of |A|.
struct Sums {
    Tensor Fneg, Fpos, series;
};
Sums aux_extremal_sums(const Tensor &A, const Tensor &Aabs, double time_step, int taylor_terms) {
    Tensor Ai = A, Aiabs = Aabs; // A^i and |A|^i
    Tensor Fneg = A.zeros_like(), Fpos = A.zeros_like();
    Tensor series = A.eye_like() + Aabs * time_step; // sum_i |A|^i dt^i / i!, up to i = 1
    double dt_over_fac = time_step;                  // dt^i / i!
    for (int i = 2; i <= taylor_terms; ++i) {
        Ai = Ai.matmul(A);
        Aiabs = Aiabs.matmul(Aabs);
        dt_over_fac *= time_step / i;
        series = series + Aiabs * dt_over_fac;
        // The weight is negative: the negative part of A^i bounds F from above.
        const double weight = priv_extremal_weight(i, dt_over_fac);
        Fpos = Fpos + Ai.minimum(0.0) * weight;
        Fneg = Fneg + Ai.maximum(0.0) * weight;
    }
    return {Fneg, Fpos, series};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::correction_matrix_state are wrong.
void aux_check_inputs(double time_step, int taylor_terms) {
    if (!(time_step > 0)) {
        CORA_FAIL(Error::wrong_value, "correction matrix: time_step must be positive, got " +
                                          std::to_string(time_step));
    }
    if (!(taylor_terms >= 1)) {
        CORA_FAIL(Error::wrong_value, "correction matrix: taylor_terms must be at least 1, got " +
                                          std::to_string(taylor_terms));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval LinearSys::correction_matrix_state(double time_step, int taylor_terms) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(time_step, taylor_terms);
    }

    // 1. the matrices by scaling and squaring (or the entrywise matrices when asked for)
    if (const auto c = priv_taylor_corrections(A(), time_step, taylor_terms)) {
        return c->F;
    }
    // 2. the absolute values of A
    const Tensor Aabs = A().abs();
    // 3. the sums of the extremal terms of the series
    const Sums s = aux_extremal_sums(A(), Aabs, time_step, taylor_terms);
    // 4. the bound on the series past the last term
    const Tensor W = aux_remainder(Aabs, time_step, s.series);
    // 5. the matrix as an interval matrix
    return Interval::matrix(s.Fneg - W, s.Fpos + W);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
