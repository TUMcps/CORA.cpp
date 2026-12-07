// dim - the number of rows or columns of an interval matrix, as CORA's intervalMatrix.dim(rc)
//
// Syntax:
//           int64_t rows = A.dim(1);
//           int64_t cols = A.dim(2);
//
// Inputs:
//           rc - 1 for the rows, 2 for the columns (CORA's second argument)
//
// Outputs:
//           n - the size of each matrix; a batch has the same size in every member
//
// See also: ContSet::dim (the rows, as CORA's dim(A, 1))

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: matrixSet/@intervalMatrix/dim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::dim are wrong.
void aux_check_inputs(int rc) {
    if (!(rc == 1 || rc == 2)) {
        CORA_FAIL(Error::wrong_value,
                  "dim: rc must be 1 (rows) or 2 (columns), got " + std::to_string(rc));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int64_t Interval::dim(int rc) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(rc);
    }

    // 1. a box is a column
    if (elem_rank_ == 1) {
        return rc == 1 ? inf_.size(-1) : 1;
    }
    // 2. the length
    return inf_.size(rc == 1 ? -2 : -1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
