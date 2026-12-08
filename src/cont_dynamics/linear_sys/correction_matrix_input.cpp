// correction_matrix_input - the matrix G of the input's curvature enlargement
//
// Between two time points the effect of a constant input u curves away from the chord: G u
// encloses that. G sums the Taylor terms A^(i-1) dt^i / i! for i >= 2, each weighted by where
// t^i - t is extremal on [0, dt], and adds the remainder of the series past taylor_terms times dt.
//
// On an (n, n) matrix the remainder comes from e^{|A| dt} by scaling and squaring in the rounding
// of the backend (priv_taylor_corrections); CORACPP_TAYLOR=entrywise takes the entrywise G at the
// admissible order. Batches, gradients and a stiff A whose powers overflow use the matrix
// exponential of the backend instead. The difference to CORA is in docs/cora-differences.md.
//
// Syntax:
//           Interval G = sys.correction_matrix_input(time_step, taylor_terms);
//
// Inputs:
//           time_step - step size
//           taylor_terms - order of the Taylor series
//
// Outputs:
//           G - interval matrix (n, n)
//
// See also: correction_matrix_state, reach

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
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The sums of the extremal terms of the series: the lower and the upper bound of G.
std::pair<Tensor, Tensor> aux_extremal_sums(const Tensor &A, double time_step, int taylor_terms) {
    Tensor Ai = A; // A^(i-1)
    Tensor Gneg = A.zeros_like(), Gpos = A.zeros_like();
    double dt_over_fac = time_step; // dt^i / i!, after the update in the loop
    for (int i = 2; i <= taylor_terms + 1; ++i) {
        dt_over_fac *= time_step / i;
        // The weight is negative: the negative part of A^(i-1) bounds G from above.
        const double weight = priv_extremal_weight(i, dt_over_fac);
        Gpos = Gpos + Ai.minimum(0.0) * weight;
        Gneg = Gneg + Ai.maximum(0.0) * weight;
        Ai = Ai.matmul(A);
    }
    return {Gneg, Gpos};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::correction_matrix_input are wrong.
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

Interval LinearSys::correction_matrix_input(double time_step, int taylor_terms) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(time_step, taylor_terms);
    }

    // 1. CORALean's taylorMatricesFloat (or the entrywise matrices when asked for)
    if (const auto c = priv_taylor_corrections(A(), time_step, taylor_terms)) {
        return c->G;
    }
    // 2. the sums of the extremal terms of the series
    const auto [Gneg, Gpos] = aux_extremal_sums(A(), time_step, taylor_terms);
    // 3. the remainder of the series
    const Interval E = expm_remainder(time_step, taylor_terms);
    // 4. the matrix as an interval matrix
    return Interval::matrix(Gneg + E.inf() * time_step, Gpos + E.sup() * time_step);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
