// at - the nonlinear system at given parameters
//
//           x' = f(x, u, p0)
//
// The system without parameters that this one is at p = p0. The right-hand side at given parameters
// is the dynamics of this system.
//
// Syntax:
//           NonlinearSys member = sys.at(p);
//
// Inputs:
//           sys - a nonlinear system with q parameters
//           p - the values of the parameters (q), finite
//
// Outputs:
//           member - the nonlinear system x' = f(x, u, p)
//
// Guarantee: exact
//
// See also: nonlinear_sys, simulate

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@nonlinParamSys/getfcn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinParamSys::at are wrong.
void aux_check_inputs(const Tensor &p, int64_t q) {
    if (!(p.ndim() == 1 && p.size(0) == q)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "p must be a vector of the " + std::to_string(q) + " parameters");
    }
    for (const double v : p.data()) {
        if (!std::isfinite(v)) {
            CORA_FAIL(Error::wrong_value, std::string("the parameters must be finite"));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinearSys NonlinParamSys::at(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p, q_);
    }

    // 1. the parameters as constants
    std::vector<Expr> values;
    // 2. one per entry
    for (const double v : p.data()) {
        values.emplace_back(v);
    }
    // 3. the system with them
    const ParamVectorField f = f_;
    return NonlinearSys([f, values](const std::vector<Expr> &x,
                                    const std::vector<Expr> &u) { return f(x, u, values); },
                        n_, m_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
