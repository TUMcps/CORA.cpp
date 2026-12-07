// expm_remainder - the error of the truncated series of e^{A dt}, as CORA's priv_expmRemainder
//
// The series sum_{i=0}^{taylor_terms} |A|^i dt^i / i! is compared with e^{|A| dt}; the absolute
// value keeps the difference free of cancellation.
//
// On an (n, n) matrix W is CORALean's expRemainderSquaringFloat (priv_taylor_corrections, bit for
// bit at nearest): e^{|A| dt} by scaling and squaring, where CORA's expm is unsound by rounding.
// Batches, gradients and a stiff A whose powers overflow keep the expm below. A building block of
// reach.
//
// Syntax:
//           Interval E = sys.expm_remainder(time_step, taylor_terms);
//
// Inputs:
//           time_step - step size, positive
//           taylor_terms - order of the series, at least 1
//
// Outputs:
//           E - the box [-W, W] around zero with W = |e^{|A| dt} - series|
//
// See also: correction_matrix_input, input_solution

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_expmRemainder.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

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
/// The series of |A|^i dt^i / i! up to the order.
Tensor aux_series(const Tensor &Aabs, double time_step, int taylor_terms) {
    Tensor Ai = Aabs.eye_like(), series = Aabs.eye_like(); // |A|^i and the series up to i
    double dt_over_fac = 1.0;                              // dt^i / i!
    for (int i = 1; i <= taylor_terms; ++i) {
        Ai = Ai.matmul(Aabs);
        dt_over_fac *= time_step / i;
        series = series + Ai * dt_over_fac;
    }
    return series;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::expm_remainder are wrong.
void aux_check_inputs(double time_step, int taylor_terms) {
    if (!(time_step > 0 && taylor_terms >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "expm_remainder: needs time_step > 0 and taylor_terms >= 1, got " +
                      std::to_string(time_step) + " and " + std::to_string(taylor_terms));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval LinearSys::expm_remainder(double time_step, int taylor_terms) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(time_step, taylor_terms);
    }

    // 1. CORALean's remainder by scaling and squaring, at the order asked for
    if (const auto c = priv_taylor_corrections(A(), time_step, taylor_terms);
        c && c->order == taylor_terms) {
        return Interval::matrix(c->W * -1.0, c->W);
    }
    // 2. the absolute values of A
    const Tensor Aabs = A().abs();
    // 3. the series up to the order
    const Tensor series = aux_series(Aabs, time_step, taylor_terms);
    // 4. the remainder of the series
    const Tensor W = ((Aabs * time_step).expm() - series).abs();
    // 5. the symmetric interval matrix
    return Interval::matrix(W * -1.0, W);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
