// diag - the diagonal matrix of a vector, or the diagonal of a matrix, as CORA's interval.diag
//
// The matrix has [0, 0] elsewhere; the k-th diagonal of a matrix is a column (an error if that
// diagonal is empty). Nothing rounds.
//
// Syntax:
//           Interval R = I.diag();   Interval R = I.diag(k);
//
// Inputs:
//           k - the diagonal, 0 the main one (default), k > 0 above it, k < 0 below it
//
// Outputs:
//           R - the matrix with a vector on the k-th diagonal; for a matrix, its k-th diagonal
//
// See also: ctranspose

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: contSet/@interval/diag.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Zeros of the shape of `like` with its last two dimensions replaced.
Tensor aux_zeros(const Tensor &like, int64_t rows, int64_t cols) {
    std::vector<int64_t> shape = like.shape();
    shape[shape.size() - 2] = rows;
    shape.back() = cols;
    return like.zeros_like(shape);
}

/// The vector (a column, or a row) on the k-th diagonal of a square matrix.
Tensor aux_diagonal_matrix(const Tensor &v, int64_t k) {
    const Tensor column = v.size(-1) == 1 ? v : v.matrix_transpose();
    const Tensor D = column.diag();
    const int64_t n = D.size(-1), m = k < 0 ? -k : k;
    if (k == 0) return D;
    if (k > 0) {
        const Tensor wide = Tensor::concat({aux_zeros(D, n, m), D}, -1);
        return Tensor::concat({wide, aux_zeros(D, m, n + m)}, -2);
    }
    const Tensor tall = Tensor::concat({aux_zeros(D, m, n), D}, -2);
    return Tensor::concat({tall, aux_zeros(D, n + m, m)}, -1);
}

/// The k-th diagonal of a matrix as a column.
Tensor aux_diagonal_column(const Tensor &A, int64_t k) {
    if (k > 0) return A.slice(-1, k, A.size(-1)).diagonal();
    if (k < 0) return A.slice(-2, -k, A.size(-2)).diagonal();
    return A.diagonal();
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::diag(int64_t k) const {
    detail::InputChecks checks; // ---
    const Tensor lo = inf_matrix(), hi = sup_matrix();
    const int64_t rows = lo.size(-2), cols = lo.size(-1);
    const bool vector = rows == 1 || cols == 1;
    CORA_CHECK(vector || (k < cols && -k < rows), Error::not_supported, [&] {
        return "diag: the " + std::to_string(k) + "-th diagonal of the bounds " +
               shape_text(inf_.shape()) + " is empty";
    });
    // end of input checks ---

    // a vector gives the matrix, a matrix the box of its diagonal
    if (vector) return {aux_diagonal_matrix(lo, k), aux_diagonal_matrix(hi, k), 2, empty_};
    return {aux_diagonal_column(lo, k).squeeze(-1), aux_diagonal_column(hi, k).squeeze(-1), 1,
            empty_};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
