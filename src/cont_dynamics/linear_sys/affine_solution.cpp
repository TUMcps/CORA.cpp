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
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/affineSolution.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv_steps.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::affine_solution are wrong.
void aux_check_inputs(const LinearSys &self, const Tensor &u) {
    if (!(u.shape() == std::vector<int64_t>({self.dim()})))
        CORA_FAIL(Error::dimension_mismatch, "affine_solution: u must be a vector (" +
                                                 std::to_string(self.dim()) + "), got " +
                                                 shape_text(u.shape()));
    if (!(self.A().ndim() == 2))
        CORA_FAIL(Error::not_supported,
                  std::string("affine_solution: it supports a single system, not a batch of "
                              "matrices A"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

AffineSolution LinearSys::affine_solution(const Zonotope &X, const Tensor &u, double time_step,
                                          int taylor_terms) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) validate_step("affine_solution", X, time_step, taylor_terms);

    if (checks.on()) aux_check_inputs(*this, u);

    TaylorLinSys taylor(A());
    const Blocks blocks = priv_one_block(dim());
    const BlockSets Xb{X};
    // the constant input is a point of the state space
    const Zonotope point = Zonotope(u, u.zeros_like({0, dim()}));
    BlockConstant Pu =
        priv_particular_constant(*this, taylor, blocks, point, time_step, taylor_terms);
    BlockHomogeneous H = priv_homogeneous(*this, taylor, blocks, Xb, time_step, taylor_terms);
    const BlockSets Htp = priv_block_plus(H.time_point, Pu.time_point);
    // the step is enclosed, then both curvatures are added together
    const BlockSets curvature = priv_block_plus(H.state_curvature, Pu.input_curvature);
    const BlockSets Hti = priv_block_plus(priv_block_enclose(Xb, Htp), curvature);
    return {Htp[0], Pu.time_point[0], Hti[0], H.state_curvature[0], Pu.input_curvature[0]};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
