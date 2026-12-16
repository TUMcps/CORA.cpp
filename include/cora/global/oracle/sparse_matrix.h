// sparse_matrix - lean::sparse_matrix_ops, CORALean's sparse matrix (`sparseMatrix.ops`)
//
// Syntax:
//           lean::SparseMatrixAnswer r = lean::sparse_matrix_ops(rows, cols, i, j, v, x, u);
//
// Inputs:
//           rows - the number of rows
//           cols - the number of columns
//           i - the row of each entry
//           j - the column of each entry
//           v - the value of each entry
//           x - a vector of cols entries for the products
//           u - a column of rows entries to append, for a square matrix
//
// Outputs:
//           r - the compressed rows, the dense matrix, the products, the transpose, the matrix with
//             the column and the bound of the quadratic form
//
// See also: lean/request.h, global/sparse_matrix.h

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::lean {

/// A matrix in compressed rows.
struct CompressedRows {
    /// Where each row starts.
    std::vector<int64_t> row_start;
    /// The column of each entry.
    std::vector<int64_t> columns;
    /// The value of each entry.
    std::vector<double> values;
};

/// What the oracle computes of a sparse matrix.
struct SparseMatrixAnswer {
    /// The matrix and its transpose.
    CompressedRows matrix, transpose;
    /// The dense matrix, row by row.
    std::vector<double> dense;
    /// The products with x, summed from the first and from the last entry.
    std::vector<double> matvec, matvec_down;
    /// The matrix with the column u appended, for a square matrix.
    std::optional<CompressedRows> augmented;
    /// The bound of the quadratic form, for a square matrix.
    std::optional<double> quad_bound_up;
};

/// The sparse matrix of the coordinates and what is computed of it.
SparseMatrixAnswer sparse_matrix_ops(int64_t rows, int64_t cols, const std::vector<int64_t> &i,
                                     const std::vector<int64_t> &j, const std::vector<double> &v,
                                     const std::vector<double> &x, const std::vector<double> &u);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
