// scale_cols - the polytope in coordinates scaled one by one
//
// Column j of every row is multiplied by d_j, the offsets stay: {y | diag(d) y in P}. A polytope
// in vertex form is converted by constraints first (not a batch). The empty-set flag is kept.
//
// Syntax:
//           Pres = P.scale_cols(d);
//
// Inputs:
//           P - polytope of dimension n
//           d - the scales (..., n), of the batch shape of P or broadcast to it
//
// Outputs:
//           Pres - {y | diag(d) y in P}, in halfspace form
//
// See also: rescale_cols, select_cols

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the scaling step of rescale_cols
// CORA.cpp: coracpp/polytope/factor_rows
// CORALean: ContSet/HPolytope/Float/Operations/RescaleCols.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::scale_cols are wrong.
void aux_check_inputs(const Polytope &self, const Tensor &d) {
    if (!(d.defined() && is_vector(d, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the scales must be a vector (..., " + std::to_string(self.dim()) +
                      "), got the shape " +
                      (d.defined() ? shape_text(d.shape()) : std::string("()")));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::scale_cols(const Tensor &d) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, d);
    }

    // 1. the halfspaces
    const Constraints C = constraints();
    // 2. the scales as a row, one per column
    const Tensor row = d.expand_dims(-2);
    // 3. the scaled set
    return Polytope(Parts{C.A.multiply(row), C.b, C.Ae.multiply(row), C.be, Tensor(), empty_});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
