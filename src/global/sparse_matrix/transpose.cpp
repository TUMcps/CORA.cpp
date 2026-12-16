// transpose - the transpose of a sparse matrix
//
// Entry (r, c) becomes entry (c, r); the entries of each row are sorted by column again.
//
// Syntax:
//           At = A.transpose();
//
// Inputs:
//           A - a sparse matrix (rows, cols)
//
// Outputs:
//           At - the transposed matrix (cols, rows)
//
// See also: sparse_matrix, quad_bound_up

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
#include <vector>


namespace cora {


// ===========================================  MAIN  =========================================== //

SparseMatrix SparseMatrix::transpose() const {
    // 1. the coordinates of the entries, with room for all of them
    std::vector<int64_t> i, j;
    i.reserve(values_.size());
    j.reserve(values_.size());
    // 2. each entry (r, c) becomes (c, r)
    for (int64_t r = 0; r < rows_; ++r) {
        for (int64_t k = row_start_[size_t(r)]; k < row_start_[size_t(r) + 1]; ++k) {
            i.push_back(columns_[size_t(k)]);
            j.push_back(r);
        }
    }
    // 3. the transposed matrix
    return {cols_, rows_, i, j, values_};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
