// quad_bound_up - a bound of the quadratic form of a square sparse matrix
//
// The largest over the rows i of the Gershgorin bound
//
//           M_ii + (sum over j != i of |M_ij| + |M_ji|) / 2
//
// so that x' M x <= bound |x|^2 for all x, up to the rounding. The row's entries and those of its
// transpose are merged by column; the sum runs from the last column to the first, the maximum from
// the last row to the first, each nested to the right as in the oracle. Rounding is to nearest. The
// empty matrix has bound 0. A matrix that is not square raises Error::dimension_mismatch.
//
// Syntax:
//           b = A.quad_bound_up();
//
// Inputs:
//           A - a square sparse matrix (n, n)
//
// Outputs:
//           b - the bound, a number
//
// See also: matvec_down, transpose

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of SparseMatrix, split from sparse_matrix.cpp
// CORA.cpp: coracpp/global/sparse_matrix
// CORALean: ContDynamics/LinearSys/Krylov/Operations/QuadBoundUp.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The larger of a and -a, so that |0| is -0.
double aux_absolute(double a) { return a <= -a ? -a : a; }


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of SparseMatrix::quad_bound_up are wrong.
void aux_check_inputs(int64_t rows, int64_t cols) {
    if (!(rows == cols)) {
        CORA_FAIL(Error::dimension_mismatch, "a square matrix is needed, got " +
                                                 std::to_string(rows) + " x " +
                                                 std::to_string(cols));
    }
}


// Steps -------------------------------------------------------------------------------------------

/// The bound of row i: the diagonal and half the sum over the other columns, merging row i of M and
/// of M' by column.
double aux_row_bound(const SparseMatrix &M, const SparseMatrix &T, int64_t i) {
    double diagonal = 0.0, sum = 0.0;
    int64_t a = M.row_start()[size_t(i) + 1], b = T.row_start()[size_t(i) + 1];
    const int64_t a0 = M.row_start()[size_t(i)], b0 = T.row_start()[size_t(i)];
    while (a > a0 || b > b0) {
        const int64_t ja = a > a0 ? M.columns()[size_t(a) - 1] : -1;
        const int64_t jb = b > b0 ? T.columns()[size_t(b) - 1] : -1;
        const int64_t j = std::max(ja, jb);
        const double mij = ja == j ? M.values()[size_t(a) - 1] : 0.0;
        const double mji = jb == j ? T.values()[size_t(b) - 1] : 0.0;
        if (ja == j) {
            --a;
        }
        if (jb == j) {
            --b;
        }
        if (j == i) {
            diagonal = mij;
            continue;
        }
        sum = (aux_absolute(mij) + aux_absolute(mji)) + sum;
    }
    return diagonal + sum * 0.5;
}

} // namespace


// ===========================================  MAIN  =========================================== //

double SparseMatrix::quad_bound_up() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(rows_, cols_);
    }

    // 1. the transpose, to merge the rows of M and of M'
    const SparseMatrix T = transpose();
    // 2. the maximum over the rows
    double bound = 0.0;
    // 3. row by row, from the last
    for (int64_t i = rows_; i-- > 0;) {
        const double row = aux_row_bound(*this, T, i);
        // the maximum, seeded at the last row: maximum(row, bound) = row <= bound ? bound : row
        bound = i == rows_ - 1 ? row : (row <= bound ? bound : (bound < row ? row : row + bound));
    }
    // 4. the empty matrix has bound 0
    return rows_ == 0 ? 0.0 : bound;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
