// matvec_down - the product of a sparse matrix and a vector, rounded and summed from the last entry
//
// y = A x with every product rounded to nearest on its own (no fused multiply-add) and the sum of a
// row nesting to the right from 0: p_1 + (p_2 + (... + (p_last + 0))), the last stored entry first.
// This is the order of the float Arnoldi iteration, so the result is bit for bit the one of the
// oracle. The output must not overlap the input; there is no check of the lengths.
//
// Syntax:
//           A.matvec_down(x, y);
//
// Inputs:
//           A - a sparse matrix (rows, cols)
//           x - the vector, cols numbers on the host
//           y - the output, rows numbers on the host, overwritten
//
// Outputs:
//           y - the product A x, rows numbers
//
// See also: matvec, quad_bound_up

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of SparseMatrix, split from sparse_matrix.cpp
// CORA.cpp: coracpp/global/sparse_matrix
// CORALean: Global/Float/FloatOps.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/sparse_matrix.h"

#include <cstddef>
#include <cstdint>


namespace cora {


// ===========================================  MAIN  =========================================== //

void SparseMatrix::matvec_down(const double *x, double *y) const {
    // 1. row by row: the sum of its entries times x, summed from the last entry
    for (int64_t r = 0; r < rows_; ++r) {
        double sum = 0.0;
        for (int64_t k = row_start_[size_t(r) + 1]; k-- > row_start_[size_t(r)];) {
            const double product = values_[size_t(k)] * x[columns_[size_t(k)]];
            sum = product + sum;
        }
        y[r] = sum;
    }
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
