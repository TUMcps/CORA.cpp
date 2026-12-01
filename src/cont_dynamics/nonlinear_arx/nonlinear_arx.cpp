// nonlinear_arx - the constructor of NonlinearARX and the evaluation of its equation
//
// f is differentiated once, as a NonlinearSys of the window of the p past outputs (p q states),
// the p + 1 latest inputs and q components. The sampling time is positive; p >= 1.
//
// Syntax:
//           NonlinearARX sys(f, q, m, p, dt);   Tensor y = sys.next_output(window, inputs);
//
// Inputs:
//           f - the equation, q, m, p - outputs, inputs, order, time_step
//
// Outputs:
//           sys - the model; y (N, q)
//
// See also: simulate, nonlinear_sys_dt

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearARX/nonlinearARX.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/global/error.h"

#include <cmath>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The checks of the sizes, before f is called.
int64_t aux_checked(int64_t q, int64_t m, int64_t p, double time_step) {
    detail::Entry entry;
    CORA_CHECK(q >= 1 && m >= 0 && p >= 1, Error::wrong_input_in_constructor, [] {
        return std::string("nonlinearARX: needs q >= 1 outputs, m >= 0 inputs and order p >= 1");
    });
    CORA_CHECK(time_step > 0 && std::isfinite(time_step), Error::wrong_input_in_constructor,
               [] { return std::string("nonlinearARX: the sampling time must be positive"); });
    return p * q;
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinearARX::NonlinearARX(const InputDynamics &f, int64_t q, int64_t m, int64_t p,
                           double time_step)
    : fun_(f), f_(f, aux_checked(q, m, p, time_step), (p + 1) * m, q), m_(m), p_(p),
      time_step_(time_step) {}

Tensor NonlinearARX::next_output(const Tensor &window, const std::optional<Tensor> &inputs) const {
    return f_.dynamics(window, m_ > 0 ? inputs : std::nullopt);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
