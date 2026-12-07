// newton_algebraic - the newton_algebraic of NonlinDASys
//
// Syntax:
//           res = N.newton_algebraic(x, y, u, add_last);
//
// Inputs:
//           x - a Tensor
//           y - a Tensor
//           u - a Tensor
//           add_last - a bool
//
// Outputs:
//           res - a Tensor
//
// See also: nonlin_das_sys

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinDASys, split from nonlin_das_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <string>


namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The most Newton steps: CORA's loops are unbounded, and a Newton method that has not converged
/// by then does not.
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
