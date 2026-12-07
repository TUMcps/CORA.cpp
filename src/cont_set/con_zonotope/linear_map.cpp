// linear_map - the linear map M * cz of a constrained zonotope, as CORA's mtimes
//
// The constraints stay (the factors are the same).
//
// Syntax:
//           cZres = cz.linear_map(M);
//           cZres = M * cz;
//
// Inputs:
//           M - a matrix (..., m, n) with the dimension n of cz as its columns
//
// Outputs:
//           cZres - exact, of dimension m: the center and the generators map
//
// See also: plus, Zonotope::linear_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::linear_map are wrong.
void aux_check_inputs(const ConZonotope &self, const Tensor &M) {
    if (!(M.ndim() >= 2 && M.shape().back() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "linear_map: the matrix needs " + std::to_string(self.dim()) +
                      " columns (the dimension of the set), got the shape " +
                      shape_text(M.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope ConZonotope::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M);
    }

    // 1. the image
    return priv_affine_image(*this, M, std::nullopt);
}

Set ConZonotope::linear_map_impl(const Tensor &M) const {
    // 1. the image
    return priv_affine_image(*this, M, std::nullopt);
}

// -cz is (-1) * cz in CORA's uminus: no matrix is needed
Set ConZonotope::uminus_impl() const { return ConZonotope(c_ * -1.0, G_ * -1.0, F_); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
