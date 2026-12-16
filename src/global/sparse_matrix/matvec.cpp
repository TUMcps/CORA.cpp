// matvec - the product of a sparse matrix and a vector
//
// y = A x, row by row: the products of the row's stored entries with x, added in the order of the
// columns from left to right, starting at 0. The output must not overlap the input; there is no
// check of the lengths.
//
// Syntax:
//           A.matvec(x, y);
//
// Inputs:
//           A - a sparse matrix (rows, cols)
//           x - the vector, cols numbers on the host
//           y - the output, rows numbers on the host, overwritten
//
// Outputs:
//           y - the product A x, rows numbers
//
// See also: matvec_down, sparse_matrix

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of SparseMatrix, split from sparse_matrix.cpp
// CORA.cpp: coracpp/global/sparse_matrix

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/sparse_matrix.h"

#include <cstddef>
#include <cstdint>


namespace cora {


// ===========================================  MAIN  =========================================== //

void SparseMatrix::matvec(const double *x, double *y) const {
    // 1. row by row: the sum of its entries times x
    for (int64_t r = 0; r < rows_; ++r) {
        double sum = 0.0;
        for (int64_t k = row_start_[size_t(r)]; k < row_start_[size_t(r) + 1]; ++k) {
            sum += values_[size_t(k)] * x[columns_[size_t(k)]];
        }
        y[r] = sum;
    }
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
