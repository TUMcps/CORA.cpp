// linear_map - the image of a polynomial zonotope under a matrix or an interval matrix
//
// A matrix M maps the center and the generators and keeps the factors: the image is exact. An
// interval matrix [M] = Mc + [-R, R] maps the center and the generators by Mc, the center of its
// bounds (an infinite bound stays infinite), and adds the independent generators diag(R s), where s
// is |center| + radius of the interval enclosure of the set per coordinate: the image is an
// enclosure.
//
// Syntax:
//           S = pZ.linear_map(M);
//           S = pZ.linear_map(Mint);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           M - a matrix (k, n); Error::dimension_mismatch if it has not n columns
//           Mint - an interval matrix with bounds (k, n); Error::dimension_mismatch otherwise
//
// Outputs:
//           S - the image, of dimension k: exact for M, an enclosure for Mint
//
// See also: plus, enclose

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::linear_map are wrong.
void aux_check_inputs(const PolyZonotope &self, const Tensor &M) {
    if (!(M.ndim() == 2 && M.shape()[1] == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the matrix needs " + std::to_string(self.dim()) +
                                                 " columns, got the shape " +
                                                 shape_text(M.shape()));
    }
}

/// Raises if the inputs of PolyZonotope::linear_map are wrong.
void aux_check_inputs(const PolyZonotope &self, const Interval &M) {
    if (!(M.elem_rank() == 2 && M.inf().ndim() == 2 && M.inf().shape()[1] == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the interval matrix needs " +
                                                 std::to_string(self.dim()) + " columns, got " +
                                                 shape_text(M.inf().shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M);
    }

    // 1. on the rows: c M' and G M', GI M'
    const auto [c, G] = Tensor::zonotope_linear_map(M, c_, G_);
    // 2. the image
    return {c, G, GI_.matmul(M.matrix_transpose()), E_, id_, detail::Normalized{}};
}

PolyZonotope PolyZonotope::linear_map(const Interval &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M);
    }

    // 1. center and radius of the matrix; largest |x| of the set, |center| + rad of its enclosure
    const Tensor Mc = (M.sup() + M.inf()) * 0.5, R = M.half_width();
    // 2. the interval enclosure of the set
    const Interval box = interval();
    // 3. largest magnitude per coordinate
    const Tensor S = (box.center().abs() + box.half_width()).expand_dims(-1);
    // 4. independent generators
    const Tensor GI = Tensor::concat({GI_.matmul(Mc.matrix_transpose()), R.matmul(S).diag()}, -2);
    // 5. center and generators
    const auto [c, G] = Tensor::zonotope_linear_map(Mc, c_, G_);
    // 6. the image
    return {c, G, GI, E_, id_, detail::Normalized{}};
}

Set PolyZonotope::linear_map_impl(const Tensor &M) const { return linear_map(M); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
