// nonlinear_sys_dt - the constructors of NonlinearSysDT
//
// The step map f and the output equation g are two NonlinearSys (the second with r components), so
// their derivatives are those of the continuous class. Without an output equation, y = x.
//
// See also: cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h, reach.cpp

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Laura Luetzow
// CORA: contDynamics/@nonlinearSysDT/nonlinearSysDT.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of aux_checked_time_step are wrong.
void aux_check_inputs(double time_step) {
    if (!(time_step > 0 && time_step < 1e300)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "NonlinearSysDT: the sampling time must be positive and finite, got " +
                      std::to_string(time_step));
    }
}

/// The sampling time of a system: a positive finite number (CORA's inputArgsCheck of dt).
double aux_checked_time_step(double time_step) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(time_step);
    }

    return time_step;
}

/// The output equation y = x.
InputDynamics aux_identity() {
    return [](const std::vector<Expr> &x, const std::vector<Expr> &) { return x; };
}

/// f(x) as f(x, u) without inputs.
InputDynamics aux_without_inputs(const Dynamics &f) {
    return [f](const std::vector<Expr> &x, const std::vector<Expr> &) { return f(x); };
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinearSysDT::NonlinearSysDT(const Dynamics &f, int64_t n, double time_step)
    : NonlinearSysDT(aux_without_inputs(f), n, 0, time_step) {}

NonlinearSysDT::NonlinearSysDT(const InputDynamics &f, int64_t n, int64_t m, double time_step)
    : NonlinearSysDT(f, n, m, time_step, aux_identity(), n) {}

NonlinearSysDT::NonlinearSysDT(const InputDynamics &f, int64_t n, int64_t m, double time_step,
                               const InputDynamics &g, int64_t r)
    : state_(f, n, m), output_(g, n, m, r), time_step_(aux_checked_time_step(time_step)) {}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
