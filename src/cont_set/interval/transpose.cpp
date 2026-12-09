// transpose - the transpose of an interval matrix
//
// An interval is the column (n, 1), so its transpose is the row, an interval matrix. Nothing
// rounds.
//
// Syntax:
//           R = I.transpose();
//
// Inputs:
//           I - an interval matrix with bounds (batch..., r, c), or an interval (batch..., n)
//
// Outputs:
//           R - the interval matrix with the bounds transposed (batch..., c, r)
//
// See also: ctranspose, Tensor::matrix_transpose

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@interval/transpose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::transpose() const {
    // check inputs
    InputChecks checks;

    // 1. an interval is a column, its transpose a row
    return {inf_matrix().matrix_transpose(), sup_matrix().matrix_transpose(), 2, empty_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
