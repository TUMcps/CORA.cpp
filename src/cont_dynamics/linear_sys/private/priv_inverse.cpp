// priv_inverse - the inverse of a square matrix, empty if it is singular (MATLAB's rank test)
//
// Gauss-Jordan elimination with partial pivoting on the host; a pivot below size * eps * max|A|
// counts as zero, which is the tolerance scale of MATLAB's rank.
//
// Syntax:
//           std::optional<Tensor> Ainv = priv_inverse(A);
//
// Inputs:
//           A - matrix (n, n)
//
// Outputs:
//           Ainv - the inverse, or empty if A is (numerically) singular
//
// See also: priv_verify_ra_support_function, priv_reach_adaptive

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB's inv and rank, which the linear verification calls.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv_verify.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The identity (n, n) on the host, row by row.
std::vector<double> aux_identity(int64_t n) {
    std::vector<double> inv(n * n, 0.0);
    for (int64_t i = 0; i < n; ++i) {
        inv[i * n + i] = 1;
    }
    return inv;
}

/// A pivot below this counts as zero: n eps max|M|, the tolerance scale of MATLAB's rank.
double aux_pivot_tolerance(const std::vector<double> &M, int64_t n) {
    double max_abs = 0;
    for (double v : M) {
        max_abs = std::max(max_abs, std::abs(v));
    }
    return double(n) * machine_eps() * max_abs;
}

/// The row of the largest entry of column j on and below the diagonal.
int64_t aux_pivot_row(const std::vector<double> &M, int64_t n, int64_t j) {
    int64_t piv = j;
    for (int64_t i = j + 1; i < n; ++i) {
        if (std::abs(M[i * n + j]) > std::abs(M[piv * n + j])) {
            piv = i;
        }
    }
    return piv;
}

/// Exchanges the rows j and piv of M and of inv.
void aux_swap_rows(std::vector<double> &M, std::vector<double> &inv, int64_t n, int64_t j,
                   int64_t piv) {
    if (piv != j) {
        std::swap_ranges(M.begin() + j * n, M.begin() + (j + 1) * n, M.begin() + piv * n);
        std::swap_ranges(inv.begin() + j * n, inv.begin() + (j + 1) * n, inv.begin() + piv * n);
    }
}

/// Divides row j of M and of inv by the pivot M(j, j).
void aux_scale_pivot_row(std::vector<double> &M, std::vector<double> &inv, int64_t n, int64_t j) {
    const double d = M[j * n + j];
    for (int64_t c = 0; c < n; ++c) {
        M[j * n + c] /= d;
        inv[j * n + c] /= d;
    }
}

/// Subtracts the multiple of the pivot row j that clears column j from every other row.
void aux_clear_column(std::vector<double> &M, std::vector<double> &inv, int64_t n, int64_t j) {
    for (int64_t i = 0; i < n; ++i) {
        const double f = M[i * n + j];
        if (i == j || f == 0) {
            continue;
        }
        for (int64_t c = j; c < n; ++c) {
            M[i * n + c] -= f * M[j * n + c];
        }
        for (int64_t c = 0; c < n; ++c) {
            inv[i * n + c] -= f * inv[j * n + c];
        }
    }
}

/// Gauss-Jordan elimination: M becomes the identity and inv, started as the identity, the inverse;
/// false if a pivot is not above the tolerance.
bool aux_gauss_jordan(std::vector<double> &M, std::vector<double> &inv, int64_t n, double tol) {
    for (int64_t j = 0; j < n; ++j) {
        const int64_t piv = aux_pivot_row(M, n, j);
        if (std::abs(M[piv * n + j]) <= tol) {
            return false;
        }
        aux_swap_rows(M, inv, n, j, piv);
        aux_scale_pivot_row(M, inv, n, j);
        aux_clear_column(M, inv, n, j);
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<Tensor> priv_inverse(const Tensor &A) {
    // 1. the number of rows
    const int64_t n = A.shape()[0];
    // 2. the matrix on the host, and the identity that becomes the inverse
    std::vector<double> M = A.data(), inv = aux_identity(n);
    // 3. a pivot below size * eps * max|A| counts as zero
    const double tol = aux_pivot_tolerance(M, n);
    // 4. Gauss-Jordan elimination with partial pivoting; empty if A is singular
    if (!aux_gauss_jordan(M, inv, n, tol)) {
        return std::nullopt;
    }
    // 5. the inverse as a tensor of the shape of A
    const Tensor X = Tensor::like(A, inv, {n, n});
    // 6. without autograd the inverse is the result
    if (!A.requires_grad()) {
        return X;
    }
    // 7. the host hides A from autograd: its value as a constant
    const Tensor A0 = Tensor::like(A, A.data(), {n, n});
    // 8. X - X (A - A0) X has the value X and the derivative -X dA X
    return X - X.matmul((A - A0).matmul(X));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
