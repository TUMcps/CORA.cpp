// matvec - the matvec of SparseMatrix
//
// Syntax:
//           S.matvec(x, y);
//
// Inputs:
//           x - a double
//           y - a double
//
// Outputs:
//           -
//
// See also: sparse_matrix

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of SparseMatrix, split from sparse_matrix.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"

#include <algorithm>
#include <numeric>
#include <string>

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
