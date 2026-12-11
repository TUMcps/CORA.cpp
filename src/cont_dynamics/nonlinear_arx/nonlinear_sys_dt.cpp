// nonlinear_sys_dt - a nonlinear ARX model as a discrete-time nonlinear system
//
// The state is the window of the p past outputs (oldest first), the input the p + 1 latest inputs;
// the step drops the oldest output and appends f(x, u). Two successive steps share p of their
// inputs, which this form does not know (reach uses a form that does).
//
// Syntax:
//           S = sys.nonlinear_sys_dt();
//
// Inputs:
//           sys - a nonlinear ARX model of order p with q outputs and m inputs
//
// Outputs:
//           S - the NonlinearSysDT with p q states and (p + 1) m inputs
//
// See also: reach

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearARX/nonlinearSysDT.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

NonlinearSysDT NonlinearARX::nonlinear_sys_dt() const {
    // check inputs
    InputChecks checks;

    // 1. the number of outputs
    const int64_t q = output_dim();
    // 2. the dynamics of the outputs
    const InputVectorField f = fun_;
    // 3. the state-space step: shift the window, append the new output
    const InputVectorField step = [f, q](const std::vector<Expr> &x, const std::vector<Expr> &u) {
        std::vector<Expr> next(x.begin() + q, x.end());
        const std::vector<Expr> y = f(x, u);
        next.insert(next.end(), y.begin(), y.end());
        return next;
    };
    // 4. the discrete-time system of the window
    return NonlinearSysDT(step, dim(), (p_ + 1) * m_, time_step());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
