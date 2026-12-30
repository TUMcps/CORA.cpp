// linear_map - the image of an ellipsoid under a matrix
//
//                    M E = {M x | x in E}: center M q, shape matrix M Q M' (symmetrized)
//
// The image is exact. The empty ellipsoid stays empty, with the rows of M as its dimension.
//
// Syntax:
//           Eres = E.linear_map(M);
//
// Inputs:
//           E - ellipsoid of dimension n
//           M - matrix (..., m, n)
//
// Outputs:
//           Eres - the ellipsoid M E of dimension m
//
// See also: project, Zonotope::linear_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/set.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/ellipsoid/private/priv.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::linear_map are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tensor &M) {
    if (!(M.defined() && M.ndim() >= 2 && M.size(-1) == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the matrix needs " + std::to_string(self.dim()) +
                                                 " columns (the dimension of E), got the shape " +
                                                 shape_text(M.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid Ellipsoid::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M);
        priv_check_range({q_, Q_.abs().sqrt(), M});
    }

    // 1. empty
    if (priv_is_empty(*this)) {
        return Ellipsoid::empty(M.size(-2));
    }
    // 2. the image
    return {M.matmul(q_.expand_dims(-1)).squeeze(-1), priv_congruence(M, Q_), tol_};
}

Set Ellipsoid::linear_map_impl(const Tensor &M) const { return linear_map(M); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
