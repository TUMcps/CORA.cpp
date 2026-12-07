// transpose - the transpose of SparseMatrix
//
// Syntax:
//           res = S.transpose();
//
// Inputs:
//           -
//
// Outputs:
//           res - a SparseMatrix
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

SparseMatrix SparseMatrix::transpose() const {
    // 1. the coordinates of the entries
    std::vector<int64_t> i, j;
    // 2. room for them
    i.reserve(values_.size());
    // 3. room for them
    j.reserve(values_.size());
    // 4. each entry (r, c) becomes (c, r)
    for (int64_t r = 0; r < rows_; ++r) {
        for (int64_t k = row_start_[size_t(r)]; k < row_start_[size_t(r) + 1]; ++k) {
            i.push_back(columns_[size_t(k)]);
            j.push_back(r);
        }
    }
    // 5. the transposed matrix
    return {cols_, rows_, i, j, values_};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
