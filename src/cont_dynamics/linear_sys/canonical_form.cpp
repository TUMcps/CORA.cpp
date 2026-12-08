// canonical_form - the system and its input in canonical form, as CORA's canonicalForm
//
// The input matrix becomes the identity: x' = A x + u' with u' in B (U - c) and the constant
// input B (c + u_vec), where c is the center of U. Reach works on this form.
//
// Syntax:
//           CanonicalForm cf = sys.canonical_form(U);
//           sys.canonical_form(U, u_vec);
//
// Inputs:
//           U - input set (zonotope of the dimension m of the columns of B; needs B)
//           u_vec - constant input per step (m, steps), default: zero
//
// Outputs:
//           cf - sys (B = I, C unchanged), U (centered, in the state space), u (n, steps)
//
// See also: is_canonical_form, one_step, reach

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/canonicalForm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <optional>
#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::canonical_form are wrong.
void aux_check_inputs(const std::optional<Tensor> &B, const Zonotope &U,
                      const std::optional<Tensor> &u_vec) {
    if (!(B.has_value())) {
        CORA_FAIL(Error::wrong_value, std::string("canonical_form: needs B; use LinearSys(A, B)"));
    }
    if (!(U.dim() == B->shape().back())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "canonical_form: U must have the dimension " + std::to_string(B->shape().back()) +
                      " of the columns of B, got " + std::to_string(U.dim()));
    }
    if (!(!u_vec ||
          (u_vec->ndim() == 2 && u_vec->shape()[0] == U.dim() && u_vec->shape()[1] >= 1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "canonical_form: u_vec must be a matrix (m, steps) with m = " +
                      std::to_string(U.dim()) + " rows, got " + shape_text(u_vec->shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CanonicalForm LinearSys::canonical_form(const Zonotope &U,
                                        const std::optional<Tensor> &u_vec) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(B_, U, u_vec);
    }

    // 1. the input matrix
    const Tensor &B = *B_;
    // 2. the center of U (a column of the input) moves to the constant input, the rest stays
    const Tensor center = U.center().expand_dims(-1);
    // 3. the input signal, zero by default
    const Tensor u_input = u_vec ? *u_vec : center.zeros_like();
    // 4. the constant input
    const Tensor u = B.matmul(u_input) + B.matmul(center);
    // 5. the input set around the origin
    const Zonotope U_centered(U.center().zeros_like(), U.generators());
    // 6. the canonical system with its input set and constant input
    return {LinearSys(A(), A().eye_like(), C_), U_centered.linear_map(B), u};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
