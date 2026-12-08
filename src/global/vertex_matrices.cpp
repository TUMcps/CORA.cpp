// vertex_matrices - the distinct matrices among corner points, in lexicographic order
//
// The corners are rows (..., K, n) of stacked matrices (column by column); each batch member keeps
// its distinct rows in ascending lexicographic order (MATLAB's unique) and reads them as rows x
// cols matrices.
//
// Syntax:
//           std::vector<Tensor> V = vertex_matrices(corners, rows, cols);
//
// Inputs:
//           corners - stacked matrices as rows (..., K, rows * cols), each matrix column by column
//           rows - the number of rows of a matrix
//           cols - the number of columns of a matrix
//
// Outputs:
//           V - one tensor (K', rows, cols) per batch member (the batch flattened), K' <= K
//
// See also: Interval::vertex_matrices, Zonotope::vertex_matrices

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the vertices of the matrix sets share MATLAB's unique and vec2mat

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/vertex_matrices.h"
#include "cora/global/tensor/tensor.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows of the (K, n) host values without repetition, in ascending lexicographic order: the
/// index of the first of each.
std::vector<int64_t> aux_unique_rows(const double *values, int64_t K, int64_t n) {
    std::vector<int64_t> order(K);
    std::iota(order.begin(), order.end(), 0);
    const auto row_less = [&](int64_t a, int64_t b) {
        return std::lexicographical_compare(values + a * n, values + (a + 1) * n, values + b * n,
                                            values + (b + 1) * n);
    };
    std::stable_sort(order.begin(), order.end(), row_less);
    std::vector<int64_t> keep;
    for (const int64_t c : order) {
        if (keep.empty() || row_less(keep.back(), c)) {
            keep.push_back(c);
        }
    }
    return keep;
}

/// The number of batch members: the product of the dimensions before the last two.
int64_t aux_batch_members(const Tensor &corners) {
    int64_t members = 1;
    for (int64_t d = 0; d + 2 < corners.ndim(); ++d) {
        members *= corners.shape()[std::size_t(d)];
    }
    return members;
}

/// The matrices of the distinct corners of member b, each row of a corner a matrix read column by
/// column.
Tensor aux_member_matrices(const Tensor &flat, const std::vector<double> &values, int64_t b,
                           int64_t K, int64_t n, int64_t rows, int64_t cols) {
    const std::vector<int64_t> keep = aux_unique_rows(values.data() + b * K * n, K, n);
    const Tensor rows_kept = flat.slice(0, b, b + 1).squeeze(0).take(keep, 0); // (K', n)
    return rows_kept.reshape({int64_t(keep.size()), cols, rows}).matrix_transpose();
}

/// The vertex matrices of every member.
std::vector<Tensor> aux_matrices(const Tensor &flat, const std::vector<double> &values,
                                 int64_t members, int64_t K, int64_t n, int64_t rows,
                                 int64_t cols) {
    std::vector<Tensor> out;
    out.reserve(std::size_t(members));
    for (int64_t b = 0; b < members; ++b) {
        out.push_back(aux_member_matrices(flat, values, b, K, n, rows, cols));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Tensor> vertex_matrices(const Tensor &corners, int64_t rows, int64_t cols) {
    // 1. the number of corners and the entries of a matrix
    const int64_t K = corners.size(-2), n = rows * cols;
    // 2. the number of batch members
    const int64_t members = aux_batch_members(corners);
    // 3. the corners of each member, as rows
    const Tensor flat = corners.reshape({members, K, n});
    // 4. the same on the host
    const std::vector<double> values = flat.data();
    // 5. the vertex matrices of each member, without repeated corners
    return aux_matrices(flat, values, members, K, n, rows, cols);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
