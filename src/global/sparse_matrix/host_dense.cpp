// host_dense - the host_dense of SparseMatrix
//
// Syntax:
//           res = S.host_dense();
//
// Inputs:
//           -
//
// Outputs:
//           res - a std::vector<double>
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

std::vector<double> SparseMatrix::host_dense() const {
    // 1. the dense matrix, zero
    std::vector<double> data(size_t(rows_ * cols_), 0.0);
    // 2. the entries of each row
    for (int64_t r = 0; r < rows_; ++r) {
        for (int64_t k = row_start_[size_t(r)]; k < row_start_[size_t(r) + 1]; ++k) {
            data[size_t(r * cols_ + columns_[size_t(k)])] = values_[size_t(k)];
        }
    }
    // 3. result
    return data;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
