// affine_solution - the solution of x' = A x + u over one step, as CORA's affineSolution
//
// The set at the end of the step is e^{A dt} X plus the solution of the constant input u; the set
// over the step encloses X and that set, with the curvatures of the state and of the input.
//
// Syntax:
//           AffineSolution S = sys.affine_solution(X, u, time_step, taylor_terms);
//
// Inputs:
//           X - initial set of the step (zonotope of the dimension of A)
//           u - constant input in the state space (n)
//           time_step - step size, positive
//           taylor_terms - order of the series, at least 1
//
// Outputs:
//           S - time_point (Htp), constant (Pu), time_interval (Hti), state_curvature,
//             input_curvature
//
// See also: homogeneous_solution, particular_solution_constant, one_step

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/affineSolution.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv_block.h"
#include "cont_dynamics/linear_sys/private/priv_steps.h"
#include "cont_dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::affine_solution are wrong.
void aux_check_inputs(const LinearSys &self, const Zonotope &X, const Tensor &u, double time_step,
                      int taylor_terms) {
    self.validate_step("affine_solution", X, time_step, taylor_terms);
    if (!(u.shape() == std::vector<int64_t>({self.dim()}))) {
        CORA_FAIL(Error::dimension_mismatch, "affine_solution: u must be a vector (" +
                                                 std::to_string(self.dim()) + "), got " +
                                                 shape_text(u.shape()));
    }
    if (!(self.A().ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("affine_solution: it supports a single system, not a batch of "
                              "matrices A"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

AffineSolution LinearSys::affine_solution(const Zonotope &X, const Tensor &u, double time_step,
                                          int taylor_terms) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, X, u, time_step, taylor_terms);
    }

    // 1. the powers of A
    TaylorLinSys taylor(A());
    // 2. the whole state as one block
    const Blocks blocks = priv_one_block(dim());
    // 3. the start set as one block
    const BlockSets Xb{X};
    // 4. the constant input is a point of the state space
    const Zonotope point = Zonotope(u, u.zeros_like({0, dim()}));
    // 5. the solution of the constant input
    BlockConstant Pu =
        priv_particular_constant(*this, taylor, blocks, point, time_step, taylor_terms);
    // 6. the solution of the homogeneous part
    BlockHomogeneous H = priv_homogeneous(*this, taylor, blocks, Xb, time_step, taylor_terms);
    // 7. the sets at the end of the step
    const BlockSets Htp = priv_block_plus(H.time_point, Pu.time_point);
    // 8. the step is enclosed, then both curvatures are added together
    const BlockSets curvature = priv_block_plus(H.state_curvature, Pu.input_curvature);
    // 9. the enclosure of the step with the curvatures
    const BlockSets Hti = priv_block_plus(priv_block_enclose(Xb, Htp), curvature);
    // 10. the solution parts
    return {Htp[0], Pu.time_point[0], Hti[0], H.state_curvature[0], Pu.input_curvature[0]};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
