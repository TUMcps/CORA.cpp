// jacobian_columns - the jacobian_columns of NonlinDASys
//
// Syntax:
//           res = N.jacobian_columns(x, y, u);
//
// Inputs:
//           x - a Tensor
//           y - a Tensor
//           u - a Tensor
//
// Outputs:
//           res - the Jacobians of f and of g (a pair)
//
// See also: nonlin_das_sys

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinDASys, split from nonlin_das_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlin_das_sys/private/priv_validate_points.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <utility>


using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinDASys::jacobian_columns are wrong.
void aux_check_inputs(const Tensor &x, const Tensor &y, const Tensor &u, int64_t n, int64_t p,
                      int64_t m) {
    priv_validate_points("jacobian", x, y, u, n, p, m, 1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The blocks of the Jacobian over z = (x, y, u): rows f then g, columns x, y, then u.
std::pair<Jacobians, Jacobians> NonlinDASys::jacobian_columns(const Tensor &x, const Tensor &y,
                                                              const Tensor &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(x, y, u, n_, p_, m_);
    }

    // 1. the number of variables
    const int64_t d = n_ + p_ + m_;
    // 2. the Jacobian of f then g
    // the rows of f and of g, then the blocks of each
    const Tensor J = Expr::eval_matrix(jacobian_, 0, n_ + p_, d, variables(x, y, u), x);
    // 3. the rows of f and the rows of g
    const Tensor Jf = J.slice(-2, 0, n_), Jg = J.slice(-2, n_, n_ + p_);
    // 4. the blocks by x, u and y of f and of g
    return {
        Jacobians{Jf.slice(-1, 0, n_), m_ == 0 ? x.zeros_like({n_, 0}) : Jf.slice(-1, n_ + p_, d),
                  Jf.slice(-1, n_, n_ + p_)},
        Jacobians{Jg.slice(-1, 0, n_), m_ == 0 ? x.zeros_like({p_, 0}) : Jg.slice(-1, n_ + p_, d),
                  Jg.slice(-1, n_, n_ + p_)}};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
