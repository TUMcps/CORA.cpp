// dim - the number of rows or columns of an interval matrix
//
// An interval of dimension n is the column (n, 1). Every member of a batch has the same size.
//
// Syntax:
//           rows = A.dim(1);
//           cols = A.dim(2);
//
// Inputs:
//           A - an interval matrix with bounds (batch..., r, c), or an interval (batch..., n)
//           rc - the dimension asked for: 1 the rows, 2 the columns; any other value is
//             Error::wrong_value
//
// Outputs:
//           n - the number of rows r (rc = 1) or of columns c (rc = 2)
//
// See also: ContSet::dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: matrixSet/@intervalMatrix/dim.m
// CORA: matrixSet/@intervalMatrix/size.m
// CORA: matrixSet/@intervalMatrix/isempty.m
// CORA: contSet/@interval/dim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::dim are wrong.
void aux_check_inputs(int rc) {
    if (!(rc == 1 || rc == 2)) {
        CORA_FAIL(Error::wrong_value,
                  "rc must be 1 (rows) or 2 (columns), got " + std::to_string(rc));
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

    // 1. an interval is a column
    if (elem_rank_ == 1) {
        return rc == 1 ? inf_.size(-1) : 1;
    }
    // 2. the length
    return inf_.size(rc == 1 ? -2 : -1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
