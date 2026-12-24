// priv_basis_inverse - the inverse of a square matrix, a candidate for a certificate
//
// Gauss-Jordan elimination without pivoting, rounded and not checked; a caller checks the residual
// of the result. A zero pivot gives entries that are not finite, which no check passes.
//
// Syntax:
//           B = priv_basis_inverse(A);
//
// Inputs:
//           A - a matrix (n x n), by rows
//
// Outputs:
//           B - its inverse (n x n), by rows
//
// See also: PolyZonotope::is_full_dim, ZonoBundle::shrink

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA inverts with MATLAB's pinv.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/zonotope/private/priv.h"

#include <cstddef>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Row k of A to a unit pivot, then cleared from every other row; the same operations on B.
void aux_eliminate(std::vector<std::vector<double>> &A, std::vector<std::vector<double>> &B,
                   std::size_t k) {
    const std::size_t n = A.size();
    const double p = A[k][k];
    std::vector<double> row_a(n), row_b(n), f(n);
    for (std::size_t j = 0; j < n; ++j) {
        row_a[j] = A[k][j] / p;
        row_b[j] = B[k][j] / p;
        f[j] = A[j][k];
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            A[i][j] = i == k ? row_a[j] : A[i][j] - f[i] * row_a[j];
            B[i][j] = i == k ? row_b[j] : B[i][j] - f[i] * row_b[j];
        }
    }
}

/// The n x n identity.
std::vector<std::vector<double>> aux_identity(std::size_t n) {
    std::vector<std::vector<double>> I(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        I[i][i] = 1.0;
    }
    return I;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<double>> priv_basis_inverse(std::vector<std::vector<double>> A) {
    // 1. the identity, which the steps turn into the inverse
    std::vector<std::vector<double>> B = aux_identity(A.size());
    // 2. one elimination per column
    for (std::size_t k = 0; k < A.size(); ++k) {
        aux_eliminate(A, B, k);
    }
    // 3. the inverse
    return B;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
