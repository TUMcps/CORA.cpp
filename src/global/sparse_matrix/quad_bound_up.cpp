// quad_bound_up - the quad_bound_up of SparseMatrix
//
// Syntax:
//           res = S.quad_bound_up();
//
// Inputs:
//           -
//
// Outputs:
//           res - a double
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

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORALean's `absolute`: `maximum a (-a)`, so that |0| is -0.
double aux_absolute(double a) { return a <= -a ? -a : a; }


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of SparseMatrix::quad_bound_up are wrong.
void aux_check_inputs(int64_t rows, int64_t cols) {
    if (!(rows == cols))
        CORA_FAIL(Error::dimension_mismatch,
                  "SparseMatrix::quad_bound_up: a square matrix is needed, got " +
                      std::to_string(rows) + " x " + std::to_string(cols));
}

} // namespace


// ===========================================  MAIN  =========================================== //

double SparseMatrix::quad_bound_up() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(rows_, cols_);

    const SparseMatrix T = transpose();
    double bound = 0.0;
    for (int64_t i = rows_; i-- > 0;) {
        // the diagonal and the sum over the other columns, merging row i of M and of M' by column
        double diagonal = 0.0, sum = 0.0;
        int64_t a = row_start_[size_t(i) + 1], b = T.row_start_[size_t(i) + 1];
        const int64_t a0 = row_start_[size_t(i)], b0 = T.row_start_[size_t(i)];
        while (a > a0 || b > b0) {
            const int64_t ja = a > a0 ? columns_[size_t(a) - 1] : -1;
            const int64_t jb = b > b0 ? T.columns_[size_t(b) - 1] : -1;
            const int64_t j = std::max(ja, jb);
            const double mij = ja == j ? values_[size_t(a) - 1] : 0.0;
            const double mji = jb == j ? T.values_[size_t(b) - 1] : 0.0;
            if (ja == j) --a;
            if (jb == j) --b;
            if (j == i) {
                diagonal = mij;
                continue;
            }
            sum = (aux_absolute(mij) + aux_absolute(mji)) + sum;
        }
        const double row = diagonal + sum * 0.5;
        // the maximum, seeded at the last row: maximum(row, bound) = row <= bound ? bound : row
        bound = i == rows_ - 1 ? row : (row <= bound ? bound : (bound < row ? row : row + bound));
    }
    return rows_ == 0 ? 0.0 : bound;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
