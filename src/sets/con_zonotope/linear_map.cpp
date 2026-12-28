// linear_map - the image of a constrained zonotope under a matrix
//
//                    M * cz = {M x | x in cz}
//
// The image is exact: the center and the generators map and the constraints stay, as the factors
// are the same. An interval matrix [M] gives an enclosure: the image of the zonotope without the
// constraints (Zonotope::linear_map), whose new generators no constraint reads.
//
// Syntax:
//           cZres = cz.linear_map(M);
//           cZres = M * cz;
//           cZres = cz.linear_map(I);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           M - matrix (..., m, n)
//           I - an interval matrix: an Interval with bounds (m, n)
//
// Outputs:
//           cZres - the image, of dimension m; for an interval matrix a set that contains it
//
// See also: plus, Zonotope::linear_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/con_zonotope/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::linear_map are wrong.
void aux_check_inputs(const ConZonotope &self, const Tensor &M) {
    if (!(M.ndim() >= 2 && M.shape().back() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the matrix needs " + std::to_string(self.dim()) +
                      " columns (the dimension of the set), got the shape " +
                      shape_text(M.shape()));
    }
}

/// Raises if an interval matrix is to map a batch; Zonotope::linear_map checks its size.
void aux_check_interval_map(const Tensor &c) {
    if (c.ndim() != 1) {
        CORA_FAIL(Error::not_supported, "an interval matrix maps a single set, not a batch");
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

ConZonotope ConZonotope::linear_map(const Interval &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_interval_map(c_);
    }

    // 1. the zonotope without the constraints
    const Zonotope Z = Zonotope(c_, G_).linear_map(M);
    // 2. the constraints read none of the generators that the radius of M adds
    const int64_t added = Z.nr_generators() - nr_generators(), p = A().shape()[0];
    const Tensor A0 = Tensor::concat({A(), A().zeros_like({p, added})}, -1);
    // 3. the image
    return {Z.center(), Z.generators(), Polytope::equalities(A0, b())};
}

Set ConZonotope::linear_map_impl(const Tensor &M) const {
    // 1. the image
    return priv_affine_image(*this, M, std::nullopt);
}

// -cz is (-1) * cz: no matrix is needed
Set ConZonotope::uminus_impl() const { return ConZonotope(c_ * -1.0, G_ * -1.0, F_); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
