// augment_column - the square matrix with a column appended and a zero row
//
//            [A u]
//            [0 0]
//
// The matrix of dimension n + 1 that holds A in its first n rows and columns, the column u (the
// entries that are not 0) as its last column and a last row without entries, as the Krylov method
// of linear systems with an input needs it: the state and the constant input as one state. A matrix
// that is not square, or a column of another length than the rows raises Error::dimension_mismatch.
//
// Syntax:
//           B = A.augment_column(u);
//
// Inputs:
//           A - a square matrix (n, n)
//           u - the column, n entries
//
// Outputs:
//           B - the matrix (n + 1, n + 1)
//
// See also: sparse_matrix, matvec

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of SparseMatrix, split from sparse_matrix.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of SparseMatrix::augment_column are wrong.
void aux_check_inputs(int64_t rows, int64_t cols, const std::vector<double> &u) {
    if (!(rows == cols && int64_t(u.size()) == rows)) {
        CORA_FAIL(
            Error::dimension_mismatch,
            "SparseMatrix::augment_column: a square matrix and a column of its size are needed");
    }
}


// Steps -------------------------------------------------------------------------------------------

/// The compressed rows (row_start, columns, values) of M with the column u appended: each row keeps
/// its entries and gets the entry of u (the largest column) after them.
std::tuple<std::vector<int64_t>, std::vector<int64_t>, std::vector<double>>
aux_append_column(const SparseMatrix &M, const std::vector<double> &u) {
    const int64_t rows = M.rows();
    std::vector<int64_t> row_start(size_t(rows) + 2, 0), columns;
    std::vector<double> values;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t k = M.row_start()[size_t(r)]; k < M.row_start()[size_t(r) + 1]; ++k) {
            columns.push_back(M.columns()[size_t(k)]);
            values.push_back(M.values()[size_t(k)]);
        }
        if (u[size_t(r)] != 0.0) {
            columns.push_back(rows);
            values.push_back(u[size_t(r)]);
        }
        row_start[size_t(r) + 1] = int64_t(values.size());
    }
    row_start[size_t(rows) + 1] = int64_t(values.size());
    return {std::move(row_start), std::move(columns), std::move(values)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

SparseMatrix SparseMatrix::augment_column(const std::vector<double> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(rows_, cols_, u);
    }

    // 1. the matrix of the size one more
    SparseMatrix out(0, 0, {}, {}, {});
    // 2. its size
    out.rows_ = out.cols_ = rows_ + 1;
    // 3. each row keeps its entries and gets the last column's entry after them
    std::tie(out.row_start_, out.columns_, out.values_) = aux_append_column(*this, u);
    // 4. result
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
