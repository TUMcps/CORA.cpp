// nonlinear_sys - the nonlinear system with the parameters as states or inputs
//
//           constant p: z = (x, p), z' = (f(x, u, p), 0);  varying p: x' = f(x, (u, p))
//
// A constant parameter is a state that does not move, a varying one an input. A run of the system
// with parameters is a run of this one, so a reachable set of it from X0 x P, or for the inputs U x
// P, encloses the system.
//
// Syntax:
//           NonlinearSys lifted = sys.nonlinear_sys();
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and q parameters
//
// Outputs:
//           lifted - n + q states and m inputs (constant), or n states and m + q inputs (varying)
//
// Guarantee: exact
//
// See also: reach, at

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA has no conversion of a nonlinParamSys

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"

#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

NonlinearSys NonlinParamSys::nonlinear_sys() const {
    // check inputs
    InputChecks checks;

    // 1. varying parameters are inputs
    if (type_ == ParamType::varying) {
        return joint_;
    }
    // 2. constant ones are states that do not move
    const ParamVectorField f = f_;
    const int64_t n = n_, q = q_;
    // 3. the system of the states (x, p)
    return NonlinearSys(
        [f, n, q](const std::vector<Expr> &z, const std::vector<Expr> &u) {
            const auto split = z.begin() + n;
            std::vector<Expr> dz =
                f(std::vector<Expr>(z.begin(), split), u, std::vector<Expr>(split, z.end()));
            dz.resize(dz.size() + std::size_t(q), Expr(0.0));
            return dz;
        },
        n + q, m_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
