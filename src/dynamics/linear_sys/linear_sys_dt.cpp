// linear_sys_dt - the linear system sampled with a time step, the input held over each step
//
//           x(k+1) = e^{A dt} x(k) + T (B u(k) + c + E w(k)),   T = integral_0^dt e^{A s} ds
//
// The matrices come from one matrix exponential, e^{[A M; 0 0] dt} = [e^{A dt} T M; 0 I] with
// M = [B c E] (Van Loan); the disturbance is held over a step as the input is. The terms C, D, k
// and F of the output are kept. Without B, c and E only e^{A dt} is formed. A single system, not a
// batch of matrices A. Raises Error::not_supported if A is a batch of matrices, Error::wrong_value
// if time_step is not positive and finite.
//
// Syntax:
//           LinearSysDT sys_dt = sys.linear_sys_dt(time_step);
//
// Inputs:
//           sys - a linear system, A a single matrix (n, n)
//           time_step - the sampling time dt, positive and finite
//
// Outputs:
//           sys_dt - the discrete-time system of e^{A dt} (n, n), T B (n, m), T c and T E, with the
//             same C, D, k and F
//
// See also: LinearSysDT::LinearSysDT, identify
//
// References:
//    [1] B. Schuermann, M. Althoff. "Guaranteeing constraints of disturbed nonlinear systems using
//        set-based optimal control in generator space", IFAC-PapersOnLine 50(1), 2017.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/linearSysDT.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/dynamics/private/priv_linear_terms.h"
#include "dynamics/linear_sys/private/priv_sampled_distance.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The first rows (n, n + q) of e^{[A M; 0 0] dt} for the matrix [A M] (n, n + q).
Tensor aux_first_rows(const Tensor &top, double time_step) {
    const int64_t n = top.shape()[0], size = top.shape()[1];
    const Tensor M = Tensor::concat({top, top.zeros_like(Shape{size - n, size})}, 0);
    return (M * time_step).expm().slice(0, 0, n);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::linear_sys_dt are wrong.
void aux_check_inputs(const LinearSys &self, double time_step) {
    if (!(self.A().ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("a single system, not a batch"));
    }
    if (!(time_step > 0 && std::isfinite(time_step))) {
        CORA_FAIL(Error::wrong_value, std::string("time_step must be positive"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearSysDT LinearSys::linear_sys_dt(double time_step) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, time_step);
    }

    // 1. the terms of the state [A B c E], which the integral maps
    const LinearTerms terms{B_, c_, C_, D_, k_, E_, F_};
    const Tensor top = priv_state_matrix(A(), terms);
    // 2. the matrix exponential of [A M; 0 0]: only its first rows are of use
    const bool only_A = top.shape()[1] == dim();
    const Tensor S = only_A ? (top * time_step).expm() : aux_first_rows(top, time_step);
    // proven within rounding errors of the exact ones while programs are checked
    priv_check_sampled(A(), top.slice(1, dim(), top.size(1)), time_step, S, "linear_sys_dt");
    // 3. the sampled terms
    const StateTerms sampled = priv_split_state_matrix(S, terms);
    // 4. the discrete-time system
    return LinearSysDT(sampled.A, sampled.B, sampled.c, C_, D_, k_, sampled.E, F_, time_step);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
