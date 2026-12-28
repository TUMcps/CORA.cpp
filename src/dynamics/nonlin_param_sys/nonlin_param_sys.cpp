// nonlin_param_sys - the constructors of a nonlinear system with uncertain parameters
//
//           x' = f(x, u, p), y = g(x, u, p), p in P
//
// f and g are functions of symbolic states, inputs and parameters and are called on them here; the
// derivatives are those of the system with the parameters as further inputs.
//
// Syntax:
//           NonlinParamSys sys(f, n, m, q);
//           NonlinParamSys sys(f, n, m, q, type);
//           NonlinParamSys sys(f, n, m, q, g, r);
//           NonlinParamSys sys(f, n, m, q, g, r, type);
//
// Inputs:
//           f - the dynamics, n expressions f(x, u, p)
//           n - the number of states, at least 1
//           m - the number of inputs, at least 0
//           q - the number of parameters, at least 1
//           g - the output equation, r expressions g(x, u, p); optional, default: y = x
//           r - the number of outputs, at least 1; optional, default: n
//           type - whether p is constant or varies in time; optional, default: constant
//
// Outputs:
//           sys - the system
//
// See also: nonlinear_sys, linearize, reach

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@nonlinParamSys/nonlinParamSys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "dynamics/nonlin_param_sys/private/priv.h"

#include <cstdint>
#include <string>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinParamSys::NonlinParamSys are wrong.
void aux_check_inputs(int64_t q, int64_t r) {
    if (!(q >= 1 && r >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "needs at least one parameter and one output, got q = " + std::to_string(q) +
                      ", r = " + std::to_string(r));
    }
}

/// The dynamics with the parameters as further inputs. The sizes are checked before f is called,
/// which reads its q parameters.
NonlinearSys aux_joint(const ParamVectorField &f, int64_t n, int64_t m, int64_t q, int64_t r) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(q, r);
    }

    // 1. f(x, (u, p))
    return NonlinearSys(priv_joint(f, m), n, m + q, n);
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinParamSys::NonlinParamSys(const ParamVectorField &f, int64_t n, int64_t m, int64_t q,
                               ParamType type)
    : NonlinParamSys(f, n, m, q, ParamVectorField(), n, type) {}

NonlinParamSys::NonlinParamSys(const ParamVectorField &f, int64_t n, int64_t m, int64_t q,
                               const ParamVectorField &g, int64_t r, ParamType type)
    : ContDynamics("NonlinParamSys"), n_(n), m_(m), q_(q), r_(r), type_(type), f_(f), g_(g),
      joint_(aux_joint(f, n, m, q, r)) {
    // 1. the output equation is evaluated once, so that a wrong one is refused here
    if (g_) {
        NonlinearSys(priv_joint(g_, m), n, m + q, r);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
