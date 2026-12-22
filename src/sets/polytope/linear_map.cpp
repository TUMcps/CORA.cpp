// linear_map - the image of a polytope under a matrix
//
//                    M * P = {M x | x in P}
//
// The image is exact. A vertex set maps its vertices, also in a batch (a zero matrix gives the
// origin): CORALean's VPolytope.mtimes, bit for bit on lean. The image of halfspaces is computed in
// private/priv_halfspace_image.cpp.
//
// Syntax:
//           Pres = P.linear_map(M);
//           Pres = M * P;
//
// Inputs:
//           P - polytope of dimension n
//           M - matrix (..., m, n)
//
// Outputs:
//           Pres - the image, of dimension m
//
// See also: Polytope::plus, Polytope::project

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "global/format.h"
#include "sets/polytope/private/priv.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::linear_map are wrong.
void aux_check_inputs(const Polytope &self, const Tensor &M) {
    if (!(M.defined() && M.ndim() >= 2 && M.shape().back() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the matrix needs " + std::to_string(self.dim()) +
                      " columns (the dimension of the set), got the shape " +
                      shape_text(M.defined() ? M.shape() : Shape{}));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M);
    }

    // 1. halfspaces: their own image
    if (!is_v_rep()) {
        return priv_halfspace_image(*this, M);
    }
    // 2. a zero matrix maps every vertex to the origin
    if (M.detach().abs().max().item() == 0.0) {
        return origin(M.shape()[M.ndim() - 2]);
    }
    // 3. the vertices map on columns, a fixed order of the product
    return Polytope(M.matmul(V_.matrix_transpose()).matrix_transpose());
}

Set Polytope::linear_map_impl(const Tensor &M) const { return linear_map(M); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
