// newton_algebraic - Newton's method for the algebraic variables at one point as columns, unchecked
//
// Newton's method on g in y from y: delta_y solves F delta_y = -g with F = dg/dy at the current y.
// The loop ends at the first delta_y with a 2-norm below 1e-10, which is added only if add_last is
// set (consistent_initial_state does, linearize does not). After 100 steps without convergence it
// raises Error::not_converged. It is for one point: the Jacobian F of a point does not serve a
// second column (more than one raises Error::dimension_mismatch).
//
// Syntax:
//           y = sys.newton_algebraic(x, y, u, add_last);
//
// Inputs:
//           sys - a differential-algebraic system with n states, m inputs and p algebraic variables
//           x - the states as a column (n, 1)
//           y - the guess of the algebraic variables, a column (p, 1)
//           u - the inputs, a column (m, 1)
//           add_last - whether the last, converged step is added
//
// Outputs:
//           y - the algebraic variables with g(x, y, u) = 0, a column (p, 1)
//
// See also: consistent_initial_state, linearize

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   16-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinDASys, split from nonlin_das_sys.cpp
// CORA.cpp: coracpp/nonlinDASys/newton_algebraic

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <string>


namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The most Newton steps: a Newton method that has not converged by then does not.
constexpr int kMaxNewton = 100;

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor NonlinDASys::newton_algebraic(const Tensor &x, const Tensor &y, const Tensor &u,
                                     bool add_last) const {
    // 1. the algebraic variables, from the guess
    Tensor out = y;
    // 2. the Newton steps
    for (int i = 0; i < kMaxNewton; ++i) {
        // the step solves F delta_y = -g; the loop ends at the first step below the threshold
        const Tensor delta_y =
            jacobian_columns(x, out, u).second.y.solve(-constraints_columns(x, out, u));
        const bool converged =
            delta_y.vector_norm(Tensor::Norm::two, -2).item() < numerics::kNewtonStep;
        if (!converged || add_last) {
            out = out + delta_y;
        }
        if (converged) {
            return out;
        }
    }
    // 3. no convergence
    CORA_FAIL(Error::not_converged, "Newton's method for the algebraic variables did not converge "
                                    "in " +
                                        std::to_string(kMaxNewton) + " steps");
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
