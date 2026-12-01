// augment_column - the augment_column of SparseMatrix
//
// Syntax:
//           res = S.augment_column(u);
//
// Inputs:
//           u - a std::vector<double>
//
// Outputs:
//           res - a SparseMatrix
//
// See also: sparse_matrix

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   ---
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

SparseMatrix SparseMatrix::augment_column(const std::vector<double> &u) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(rows_ == cols_ && int64_t(u.size()) == rows_, Error::dimension_mismatch, [&] {
        return "SparseMatrix::augment_column: a square matrix and a column of its size are needed";
    });
    // end of input checks ---

    SparseMatrix out(0, 0, {}, {}, {});
    out.rows_ = out.cols_ = rows_ + 1;
    out.row_start_.assign(size_t(rows_) + 2, 0);
    // each row keeps its entries and gets the last column's entry (the largest column) after them
    for (int64_t r = 0; r < rows_; ++r) {
        for (int64_t k = row_start_[size_t(r)]; k < row_start_[size_t(r) + 1]; ++k) {
            out.columns_.push_back(columns_[size_t(k)]);
            out.values_.push_back(values_[size_t(k)]);
        }
        if (u[size_t(r)] != 0.0) {
            out.columns_.push_back(rows_);
            out.values_.push_back(u[size_t(r)]);
        }
        out.row_start_[size_t(r) + 1] = int64_t(out.values_.size());
    }
    out.row_start_[size_t(rows_) + 1] = int64_t(out.values_.size());
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
