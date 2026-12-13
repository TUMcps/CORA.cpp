// linear_map - the image of a capsule under a matrix
//
// Center and generator are mapped. The radius is scaled by the Frobenius norm of M, which bounds
// its operator norm, so the capsule of the image contains it (docs/cora-differences.md). The empty
// capsule stays empty.
//
// Syntax:
//           Cres = C.linear_map(M);
//           Cres = M * C;
//
// Inputs:
//           C - a capsule of dimension n
//           M - matrix (..., m, n)
//
// Outputs:
//           Cres - the capsule with center M c, generator M g and radius r |M|_F, of dimension m
//
// See also: lift, Zonotope::linear_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@capsule/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::linear_map are wrong.
void aux_check_inputs(const Capsule &self, const Tensor &M) {
    if (!(M.defined() && M.ndim() >= 2 && M.size(-1) == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the matrix needs " + std::to_string(self.dim()) +
                                                 " columns (the dimension of C), got the shape " +
                                                 shape_text(M.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Capsule Capsule::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M);
    }

    // 1. center and generator: mapped, the generator as a generator row
    const auto [c, g] = Tensor::zonotope_linear_map(M, c_, g_.expand_dims(-2));
    // 2. radius: scaled by the Frobenius norm
    const Tensor scaled = rc().multiply(M.matrix_norm(Tensor::Norm::fro));
    // 3. capsule
    return {Unchecked{}, c.expand_dims(-1), g.matrix_transpose(), scaled, empty_};
}

Set Capsule::linear_map_impl(const Tensor &M) const { return linear_map(M); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
