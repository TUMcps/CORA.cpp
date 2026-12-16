// rescale_cols - the polytope in the coordinates of an interval
//
// The coordinates are x = mid + diag(rad) y: the rows become A diag(rad) (scale_cols) and the
// offsets b - A mid, the equalities likewise. A polytope in vertex form is converted to halfspaces
// first (not a batch). The empty-set flag is kept. The rounding of the nearest values is not
// bounded.
//
// Syntax:
//           Pres = P.rescale_cols(mid, rad);
//
// Inputs:
//           P - polytope of dimension n
//           mid - center of the interval (..., n)
//           rad - radius of the interval (..., n)
//
// Outputs:
//           Pres - {y | mid + diag(rad) y in P}, in halfspace form
//
// See also: scale_cols, ConZonotope::rescale

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the factor rows of a constrained zonotope
// CORA.cpp: coracpp/polytope/factor_rows
// CORALean: ContSet/HPolytope/Float/Operations/RescaleCols.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "global/format.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The offsets o - M mid of the rows M (..., rows, n) at the point mid (..., n).
Tensor aux_offsets(const Tensor &M, const Tensor &o, const Tensor &mid) {
    return o - M.matmul(mid.expand_dims(-1)).squeeze(-1);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::rescale_cols are wrong.
void aux_check_inputs(const Polytope &self, const Tensor &mid, const Tensor &rad) {
    const int64_t n = self.dim();
    if (!(mid.defined() && rad.defined() && is_vector(mid, n) && is_vector(rad, n))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the center and the radius must be vectors (..., " + std::to_string(n) +
                      "), got the shapes " +
                      (mid.defined() ? shape_text(mid.shape()) : std::string("()")) + " and " +
                      (rad.defined() ? shape_text(rad.shape()) : std::string("()")));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::rescale_cols(const Tensor &mid, const Tensor &rad) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, mid, rad);
    }

    // 1. the halfspaces
    const Constraints C = constraints();
    // 2. the scaled set
    const Polytope scaled = scale_cols(rad);
    // 3. the rescaled set
    return Polytope(Parts{scaled.A_, aux_offsets(C.A, C.b, mid), scaled.Ae_,
                          aux_offsets(C.Ae, C.be, mid), Tensor(), empty_});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
