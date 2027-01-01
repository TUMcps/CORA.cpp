// reshape - a matrix zonotope with its entries in another shape
//
// The center and every generator read column by column and written column by column, as MATLAB's
// reshape: the same set of stacked entries. Exact.
//
// Syntax:
//           B = A.reshape(rows, cols);
//
// Inputs:
//           A - a matrix zonotope with center (batch..., r, c)
//           rows - the new number of rows
//           cols - the new number of columns, rows * cols = r c
//
// Outputs:
//           B - the matrix zonotope with center (batch..., rows, cols)
//
// See also: Zonotope::stacked, Zonotope::matrix

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matZonotope/reshape.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"
#include "sets/zonotope/private/priv_stacking.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reshape are wrong.
void aux_check_inputs(const Zonotope &self, int64_t rows, int64_t cols) {
    if (!(self.elem_rank() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("a matrix zonotope (Zonotope::matrix)"));
    }
    if (!(rows >= 0 && cols >= 0 && rows * cols == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the shape must hold the " + std::to_string(self.dim()) + " entries, got " +
                      std::to_string(rows) + " x " + std::to_string(cols));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reshape(int64_t rows, int64_t cols) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, rows, cols);
    }

    // 1. the center and the generators as columns of entries, then as the new matrices
    const Tensor C = priv_stack_columns(c_).squeeze(-1);
    const Tensor G = priv_stack_columns(G_).squeeze(-1);
    return priv_keep_ids(matrix(priv_unstack_columns(C, rows), priv_unstack_columns(G, rows)),
                         *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
