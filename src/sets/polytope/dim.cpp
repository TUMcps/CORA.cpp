// dim - the dimension of a polytope, the shape of its elements
//
// The dimension is the number of columns of the rows A, or of the vertices V. The elements of a
// matrix polytope are matrices (r, c) with r c = dim(); a vector is a column (n, 1).
//
// Syntax:
//           n = P.dim();
//           k = P.dim(rc);
//           shape = P.elem_shape();
//
// Inputs:
//           P - polytope
//           rc - 1 for the rows, 2 for the columns of the elements
//
// Outputs:
//           n - the dimension of the space
//           k - the number of rows or columns
//           shape - the dimension (n), or the shape (r, c) of a matrix polytope
//
// See also: ContSet::dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/dim.m
// CORA: matrixSet/@matPolytope/dim.m
// CORA: matrixSet/@matPolytope/size.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/polytope/polytope.h"

#include <cstdint>
#include <string>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if rc of Polytope::dim is neither 1 nor 2.
void aux_check_inputs(int rc) {
    if (!(rc == 1 || rc == 2)) {
        CORA_FAIL(Error::wrong_value, std::string("rc must be 1 (rows) or 2 (columns)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int64_t Polytope::dim_impl() const { return is_h_rep() ? A_.shape().back() : V_.shape().back(); }

Shape Polytope::elem_shape() const {
    // check inputs
    InputChecks checks;

    // 1. the dimension, or the rows and columns of the matrices
    const int64_t n = dim();
    return elem_rank_ == 2 ? Shape{rows_, n / rows_} : Shape{n};
}

int64_t Polytope::dim(int rc) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(rc);
    }

    // 1. rows or columns; a polytope of vectors has one column
    return rc == 1 ? (elem_rank_ == 2 ? rows_ : dim()) : (elem_rank_ == 2 ? dim() / rows_ : 1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
