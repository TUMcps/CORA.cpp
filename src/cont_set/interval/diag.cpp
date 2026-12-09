// diag - the diagonal matrix of a vector interval, or the diagonal of an interval matrix
//
// An interval, or a matrix with one row or one column, is placed on the k-th diagonal of a square
// matrix of size n + |k|; the other entries are [0, 0]. A matrix with more than one row and column
// gives the interval of its k-th diagonal. If that diagonal does not exist the function raises
// Error::not_supported.
//
// Syntax:
//           R = I.diag();
//           R = I.diag(k);
//
// Inputs:
//           I - an interval (batch..., n), or an interval matrix with bounds (batch..., r, c)
//           k - the diagonal: 0 the main one (default), k > 0 above it, k < 0 below it; optional
//
// Outputs:
//           R - the interval matrix (batch..., n + |k|, n + |k|) for a vector; the interval
//             enclosure of the diagonal (batch..., d) for a matrix
//
// See also: ctranspose

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: contSet/@interval/diag.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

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
    if (k == 0) {
        return D;
    }
    if (k > 0) {
        const Tensor wide = Tensor::concat({aux_zeros(D, n, m), D}, -1);
        return Tensor::concat({wide, aux_zeros(D, m, n + m)}, -2);
    }
    const Tensor tall = Tensor::concat({aux_zeros(D, m, n), D}, -2);
    return Tensor::concat({tall, aux_zeros(D, n + m, m)}, -1);
}

/// The k-th diagonal of a matrix as a column.
Tensor aux_diagonal_column(const Tensor &A, int64_t k) {
    if (k > 0) {
        return A.slice(-1, k, A.size(-1)).diagonal();
    }
    if (k < 0) {
        return A.slice(-2, -k, A.size(-2)).diagonal();
    }
    return A.diagonal();
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::diag are wrong.
void aux_check_inputs(const Interval &self, int64_t k) {
    const int64_t rows = self.dim(1), cols = self.dim(2);
    const bool vector = rows == 1 || cols == 1;
    if (!(vector || (k < cols && -k < rows))) {
        CORA_FAIL(Error::not_supported, "diag: the " + std::to_string(k) +
                                            "-th diagonal of the bounds " +
                                            shape_text(self.inf().shape()) + " is empty");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::diag(int64_t k) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, k);
    }

    // 1. the bound matrices
    const Tensor lo = inf_matrix(), hi = sup_matrix();
    // 2. rows and columns
    const int64_t rows = lo.size(-2), cols = lo.size(-1);
    // 3. vector or matrix
    const bool vector = rows == 1 || cols == 1;

    // 4. a vector gives the matrix, a matrix the interval of its diagonal
    if (vector) {
        return {aux_diagonal_matrix(lo, k), aux_diagonal_matrix(hi, k), 2, empty_};
    }
    // 5. the diagonal
    return {aux_diagonal_column(lo, k).squeeze(-1), aux_diagonal_column(hi, k).squeeze(-1), 1,
            empty_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
