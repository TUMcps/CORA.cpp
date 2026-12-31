// linear_map - the image of a set under a matrix
//
// The class maps its data: the image is exact for a zonotope, an ellipsoid, a polytope, a
// constrained zonotope and a polygon, the smallest interval of the image for an interval, and an
// enclosure for a capsule (the radius grows by the Frobenius norm of M) and for a bundle (member by
// member). The result has m dimensions. Error::dimension_mismatch if M has fewer than two axes or
// its last axis
// is not n;  Error::noops for a class without linear_map_impl.
//
//           R = M S = {M x | x in S}
//
// Syntax:
//           R = S.linear_map(M);
//
// Inputs:
//           S - a set of dimension n
//           M - the matrix (..., m, n)
//
// Outputs:
//           R - the image of dimension m, in the class of S
//
// See also: Interval::linear_map, Zonotope::linear_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_noops.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::linear_map are wrong.
void aux_check_inputs(const ContSet &self, const Tensor &M) {
    if (self.tensor_shape().size() > 1) {
        return; // the class checks a product of its elements
    }
    if (!(M.ndim() >= 2 && M.size(-1) == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the matrix needs " + std::to_string(self.dim()) +
                      " columns, the dimension of the set, got the shape " + shape_text(M.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set ContSet::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return linear_map_impl(M);
}

Set ContSet::linear_map_impl(const Tensor &) const { priv_noops("linear_map", *this); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
