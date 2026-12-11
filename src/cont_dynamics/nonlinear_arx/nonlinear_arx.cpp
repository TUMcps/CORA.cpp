// nonlinear_arx - the constructor of the nonlinear ARX model
//
//           y(k) = f(y(k-p), ..., y(k-1), u(k-p), ..., u(k))
//
// f is differentiated once, as a NonlinearSys of the window of the p past outputs (p q states), the
// p + 1 latest inputs and q components. Raises Error::wrong_input_in_constructor if q < 1, m < 0, p
// < 1, or dt is not positive and finite.
//
// Syntax:
//           NonlinearARX sys(f, q, m, p, dt);
//
// Inputs:
//           f - the equation, written on symbolic expressions of the window of the p past outputs
//             (p q, oldest first) and the p + 1 latest inputs ((p + 1) m, oldest first), returning
//             the q outputs
//           q - the number of outputs
//           m - the number of inputs
//           p - the order: the number of past outputs, at least 1
//           dt - the sampling time, positive and finite
//
// Outputs:
//           sys - the nonlinear ARX model of order p with q outputs and m inputs
//
// See also: simulate, nonlinear_sys_dt

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearARX/nonlinearARX.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/cont_dynamics/dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cmath>
#include <cstdint>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of aux_checked are wrong.
void aux_check_inputs(int64_t q, int64_t m, int64_t p, double time_step) {
    if (!(q >= 1 && m >= 0 && p >= 1)) {
        CORA_FAIL(
            Error::wrong_input_in_constructor,
            std::string("nonlinearARX: needs q >= 1 outputs, m >= 0 inputs and order p >= 1"));
    }
    if (!(time_step > 0 && std::isfinite(time_step))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("nonlinearARX: the sampling time must be positive"));
    }
}

/// The checks of the sizes, before f is called.
int64_t aux_checked(int64_t q, int64_t m, int64_t p, double time_step) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(q, m, p, time_step);
    }

    return p * q;
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinearARX::NonlinearARX(const InputVectorField &f, int64_t q, int64_t m, int64_t p,
                           double time_step)
    : DiscDynamics("NonlinearARX", time_step), fun_(f),
      f_(f, aux_checked(q, m, p, time_step), (p + 1) * m, q), m_(m), p_(p) {}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
