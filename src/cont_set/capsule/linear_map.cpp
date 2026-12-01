// linear_map - the image of a capsule under a matrix, as CORA's capsule.mtimes
//
// The Frobenius norm bounds the operator norm, so the image is enclosed. CORA scales the radius
// by max(eig(M M')), the square of the operator norm, which is too small for a map that shrinks
// (docs/cora-differences.md). The empty capsule stays empty.
//
// Syntax:
//           Cres = C.linear_map(M);   Cres = M * C;
//
// Inputs:
//           M - matrix (..., m, n)
//
// Outputs:
//           Cres - the capsule of M c, M g and the radius r |M|_F
//
// See also: lift, Zonotope::linear_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       06-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@capsule/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Capsule Capsule::linear_map(const Tensor &M) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(M.defined() && M.ndim() >= 2 && M.size(-1) == dim(), Error::dimension_mismatch, [&] {
        return "linear_map: the matrix needs " + std::to_string(dim()) +
               " columns (the dimension of C), got the shape " + shape_text(M.shape());
    });
    // end of input checks ---

    // c M' and g M' of the vectors, g as a generator row
    const auto [c, g] = Tensor::zonotope_linear_map(M, c_, g_.expand_dims(-2));
    const Tensor scaled = rc().multiply(M.matrix_norm(Tensor::Norm::fro));
    return {Unchecked{}, c.expand_dims(-1), g.matrix_transpose(), scaled, empty_};
}

Set Capsule::linear_map_impl(const Tensor &M) const { return linear_map(M); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
