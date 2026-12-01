// linear_sys_dt - a linear system sampled with a time step, as CORA's linearSys.linearSysDT
//
// With the input held over each step, x(k+1) = e^{A dt} x(k) + T B u(k), T the integral of e^{A s}
// over the step. Both come from one exponential, e^{[A B; 0 0] dt} = [e^{A dt} T B; 0 I] (Van
// Loan), where CORA sums the series of T term by term up to a thousand terms; the exponential is
// exact to rounding and passes gradients. C is kept; the system has no offsets or disturbances.
//
// Syntax:
//           sysDT = sys.linear_sys_dt(0.1);
//
// Inputs:
//           sys - a single linear system, time_step - the sampling time
//
// Outputs:
//           sysDT - the discrete-time system
//
// See also: LinearSysDT, identify
//
// References:
//    [1] B. Schuermann, M. Althoff. "Guaranteeing constraints of disturbed nonlinear systems using
//        set-based optimal control in generator space", IFAC-PapersOnLine 50(1), 2017.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/linearSysDT.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cont_dynamics/linear_sys/private/priv.h"

#include <cmath>

namespace cora {


// ===========================================  MAIN  =========================================== //

LinearSysDT LinearSys::linear_sys_dt(double time_step) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(A().ndim() == 2, Error::not_supported,
               [] { return std::string("linear_sys_dt: a single system, not a batch"); });
    CORA_CHECK(time_step > 0 && std::isfinite(time_step), Error::wrong_value,
               [] { return std::string("linear_sys_dt: time_step must be positive"); });
    // end of input checks ---

    const Tensor &A = this->A();
    const int64_t n = A.shape()[0];
    if (!B_)
        return LinearSysDT((A * time_step).expm(), std::nullopt, std::nullopt, C_, std::nullopt,
                           std::nullopt, std::nullopt, std::nullopt, time_step);
    // e^{[A B; 0 0] dt}: the first n rows are [e^{A dt}, T B]
    const int64_t m = B_->shape()[1];
    const Tensor top = Tensor::concat({A, *B_}, 1);
    const Tensor M = Tensor::concat({top, A.zeros_like(Shape{m, n + m})}, 0);
    const Tensor E = (M * time_step).expm().slice(0, 0, n);
    return LinearSysDT(E.slice(1, 0, n), E.slice(1, n, n + m), std::nullopt, C_, std::nullopt,
                       std::nullopt, std::nullopt, std::nullopt, time_step);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
