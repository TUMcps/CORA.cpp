// sparse_matrix - the constructors of a sparse matrix, checked
//
//           A(r, c) = the sum of v[k] over the entries k with i[k] = r and j[k] = c
//
// A matrix of doubles on the host, stored by compressed rows: the entries sorted by row, then
// column. The coordinates are sorted by a stable sort, so repeated coordinates are summed in their
// given order; a sum of zero stays stored, where MATLAB's sparse drops it, which changes no
// product. From a dense matrix, the entries that are not 0 are kept (a NaN too). A size below 0,
// coordinates and values of different lengths or a coordinate outside the size raises
// Error::wrong_input_in_constructor; a dense matrix with other than two axes raises
// Error::dimension_mismatch.
//
// Syntax:
//           SparseMatrix A(rows, cols, i, j, v);
//           SparseMatrix A = SparseMatrix::from_dense(M);
//
// Inputs:
//           rows - the number of rows, nonnegative
//           cols - the number of columns, nonnegative
//           i - the row of each entry, 0-based, at least 0 and below rows
//           j - the column of each entry, 0-based, at least 0 and below cols; as many as i
//           v - the value of each entry; as many as i
//           M - the dense matrix (rows, cols), a single one (no batch), read on the host
//
// Outputs:
//           A - the sparse matrix
//
// See also: matvec, dense, transpose

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   02-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA.cpp only: MATLAB's sparse matrices, as compressed rows.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/sparse_matrix.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of SparseMatrix::SparseMatrix are wrong.
void aux_check_inputs(int64_t rows, int64_t cols, const std::vector<int64_t> &i,
                      const std::vector<int64_t> &j, const std::vector<double> &v) {
    if (!(rows >= 0 && cols >= 0 && i.size() == j.size() && i.size() == v.size())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "SparseMatrix: the size must be nonnegative and i, j, v of one length, "
                  "got " +
                      std::to_string(i.size()) + ", " + std::to_string(j.size()) + ", " +
                      std::to_string(v.size()));
    }
    for (size_t k = 0; k < i.size(); ++k) {
        if (!(i[k] >= 0 && i[k] < rows && j[k] >= 0 && j[k] < cols)) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "SparseMatrix: the entry " + std::to_string(k) + " at (" +
                          std::to_string(i[k]) + ", " + std::to_string(j[k]) +
                          ") is outside the size (" + std::to_string(rows) + ", " +
                          std::to_string(cols) + ")");
        }
    }
}

/// Raises if the inputs of SparseMatrix::from_dense are wrong.
void aux_check_inputs(const Tensor &M) {
    // a single matrix, read on the host
    if (!(M.ndim() == 2)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "SparseMatrix::from_dense: a single matrix is needed, got " +
                      std::to_string(M.ndim()) + " dimensions");
    }
}


// Steps -------------------------------------------------------------------------------------------

/// The entries by row, then column; equal coordinates keep their order.
std::vector<size_t> aux_sorted_order(const std::vector<int64_t> &i, const std::vector<int64_t> &j) {
    std::vector<size_t> order(i.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return i[a] != i[b] ? i[a] < i[b] : j[a] < j[b]; });
    return order;
}

/// The compressed rows (row_start, columns, values) of the entries in the given order; equal
/// coordinates are summed.
std::tuple<std::vector<int64_t>, std::vector<int64_t>, std::vector<double>>
aux_compress(int64_t rows, const std::vector<int64_t> &i, const std::vector<int64_t> &j,
             const std::vector<double> &v, const std::vector<size_t> &order) {
    std::vector<int64_t> row_start(size_t(rows) + 1, 0), columns;
    std::vector<double> values;
    for (size_t k = 0; k < order.size(); ++k) {
        const size_t e = order[k];
        if (k > 0 && i[e] == i[order[k - 1]] && j[e] == j[order[k - 1]]) {
            values.back() += v[e];
            continue;
        }
        columns.push_back(j[e]);
        values.push_back(v[e]);
        ++row_start[size_t(i[e]) + 1];
    }
    std::partial_sum(row_start.begin(), row_start.end(), row_start.begin());
    return {std::move(row_start), std::move(columns), std::move(values)};
}

/// The coordinates and values of the entries of the dense matrix that are not zero.
std::tuple<std::vector<int64_t>, std::vector<int64_t>, std::vector<double>>
aux_nonzeros(const Tensor &M, int64_t rows, int64_t cols) {
    const std::vector<double> data = M.data();
    std::vector<int64_t> i, j;
    std::vector<double> v;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            if (data[size_t(r * cols + c)] != 0.0) {
                i.push_back(r);
                j.push_back(c);
                v.push_back(data[size_t(r * cols + c)]);
            }
        }
    }
    return {std::move(i), std::move(j), std::move(v)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

SparseMatrix::SparseMatrix(int64_t rows, int64_t cols, const std::vector<int64_t> &i,
                           const std::vector<int64_t> &j, const std::vector<double> &v)
    : rows_(rows), cols_(cols) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(rows, cols, i, j, v);
    }

    // 1. the entries by row, then column; equal coordinates keep their order
    const std::vector<size_t> order = aux_sorted_order(i, j);
    // 2. equal coordinates are summed
    std::tie(row_start_, columns_, values_) = aux_compress(rows, i, j, v, order);
}

SparseMatrix SparseMatrix::from_dense(const Tensor &M) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(M);
    }

    // 1. the size
    const int64_t rows = M.shape()[0], cols = M.shape()[1];
    // 2. the nonzero entries
    const auto [i, j, v] = aux_nonzeros(M, rows, cols);
    // 3. the matrix of the entries
    return {rows, cols, i, j, v};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
