// transpose - the transpose of an interval matrix, as CORA's interval.transpose
//
// Syntax:
//           Interval R = I.transpose();
//
// Inputs:
//           -
//
// Outputs:
//           R - the bounds transposed; nothing rounds
//
// See also: ctranspose, Tensor::matrix_transpose

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@interval/transpose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Interval Interval::transpose() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    // a box is a column, its transpose a row
    return {inf_matrix().matrix_transpose(), sup_matrix().matrix_transpose(), 2, empty_};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
