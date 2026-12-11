// nonlinear_sys_dt - the constructors of the discrete-time nonlinear system
//
//           x(k+1) = f(x(k), u(k)),   y(k) = g(x(k), u(k))
//
// The step map f and the output equation g are two NonlinearSys (the second with r components), so
// their derivatives are those of the continuous class. Without an output equation, y = x. Raises
// Error::wrong_input_in_constructor if dt is not positive and finite, and by the NonlinearSys
// constructors for the dimensions and the number of components of f and g.
//
// Syntax:
//           NonlinearSysDT sys(f, n, dt);
//           NonlinearSysDT sys(f, n, m, dt);
//           NonlinearSysDT sys(f, n, m, dt, g, r);
//
// Inputs:
//           f - the dynamics, written on symbolic states x[0..n-1] and inputs u[0..m-1]: f(x), or
//             f(x, u) returning one expression per state
//           n - the number of states
//           m - the number of inputs
//           dt - the sampling time, positive and finite
//           g - the output equation g(x, u), returning one expression per output
//           r - the number of outputs
//
// Outputs:
//           sys - the discrete-time nonlinear system x(k+1) = f(x(k), u(k)) with n states and m
//             inputs, the output y = x without g, and y = g(x, u) with r outputs with it
//
// See also: nonlinear_sys_dt.h, reach.cpp

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff, Niklas Kochdumper, Laura Luetzow
// CORA: contDynamics/@nonlinearSysDT/nonlinearSysDT.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/dynamics.h"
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

/// The sampling time of a system: a positive finite number.
double aux_checked_time_step(double time_step) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(time_step);
    }

    return time_step;
}

/// The output equation y = x.
InputVectorField aux_identity() {
    return [](const std::vector<Expr> &x, const std::vector<Expr> &) { return x; };
}

/// f(x) as f(x, u) without inputs.
InputVectorField aux_without_inputs(const VectorField &f) {
    return [f](const std::vector<Expr> &x, const std::vector<Expr> &) { return f(x); };
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinearSysDT::NonlinearSysDT(const VectorField &f, int64_t n, double time_step)
    : NonlinearSysDT(aux_without_inputs(f), n, 0, time_step) {}

NonlinearSysDT::NonlinearSysDT(const InputVectorField &f, int64_t n, int64_t m, double time_step)
    : NonlinearSysDT(f, n, m, time_step, aux_identity(), n) {}

NonlinearSysDT::NonlinearSysDT(const InputVectorField &f, int64_t n, int64_t m, double time_step,
                               const InputVectorField &g, int64_t r)
    : DiscDynamics("NonlinearSysDT", aux_checked_time_step(time_step)), state_(f, n, m),
      output_(g, n, m, r) {}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
