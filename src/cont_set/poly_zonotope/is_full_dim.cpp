// is_full_dim - whether a polynomial zonotope has a nonempty interior, shown by a certificate
//
// The rank of [G GI] being n is necessary and not sufficient: (a, a^2) has rank 2 and no interior.
// So the independent generators GI (n x q after the transpose) must have a right inverse H, the
// candidate GI' (GI GI')^-1 by Gauss-Jordan elimination without pivoting, for which a ball
// certificate holds: an interval of positive radius lies inside the zonotope of GI. Only true is a
// proof. A set that is full dimensional through its dependent generators alone gives false
// (docs/cora-differences.md). Dimension 0 gives true, a set without independent generators false.
//
// Syntax:
//           res = pZ.is_full_dim();
//           res = pZ.is_full_dim(tol);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           tol - checked and unused (the certificate has no tolerance); optional, default: the
//             repository tolerance (docs/architecture.md)
//
// Outputs:
//           res - true if the certificate holds
//
// See also: is_bounded, compact

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Matrix = std::vector<std::vector<double>>;


// The inverse ------------------------------------------------------------------------------------

/// The inverse of A (n x n) by Gauss-Jordan elimination without pivoting.
Matrix aux_basis_inverse(Matrix A) {
    const std::size_t n = A.size();
    Matrix B(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        B[i][i] = 1.0;
    }
    for (std::size_t k = 0; k < n; ++k) {
        // row k to a unit pivot, then cleared from every other row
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
    return B;
}


// The certificate --------------------------------------------------------------------------------

/// The sum of the products of two vectors, from the first entry to the last.
double aux_dot(std::size_t m, const std::function<double(std::size_t)> &a,
               const std::function<double(std::size_t)> &b) {
    double sum = 0.0;
    for (std::size_t l = 0; l < m; ++l) {
        sum += a(l) * b(l);
    }
    return sum;
}


// The steps ---------------------------------------------------------------------------------------

/// Entry (i, l) of G = GI' (n x q), from the generators stored as rows.
double aux_entry(const std::vector<double> &gi, std::size_t n, std::size_t i, std::size_t l) {
    return gi[l * n + i];
}

/// The candidate right inverse H = G' (G G')^-1 (q x n).
Matrix aux_right_inverse(const std::vector<double> &gi, std::size_t n, std::size_t q) {
    const auto G = [&](std::size_t i, std::size_t l) { return aux_entry(gi, n, i, l); };
    Matrix gram(n, std::vector<double>(n));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            gram[i][j] = aux_dot(
                q, [&](std::size_t l) { return G(i, l); }, [&](std::size_t l) { return G(j, l); });
        }
    }
    const Matrix inverse = aux_basis_inverse(gram);
    Matrix H(q, std::vector<double>(n));
    for (std::size_t j = 0; j < q; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            H[j][i] = aux_dot(
                n, [&](std::size_t l) { return G(l, j); },
                [&](std::size_t l) { return inverse[l][i]; });
        }
    }
    return H;
}

/// The absolute row sums of H and the radius B of the interval: a quarter of 1 over the largest
/// one.
struct Radius {
    std::vector<double> row_sum;
    double B = 0.0;
};

/// The radius of the interval enclosure of the right inverse.
Radius aux_radius(const Matrix &H, std::size_t n) {
    Radius r;
    r.row_sum.assign(H.size(), 0.0);
    double largest = 0.0;
    for (std::size_t j = 0; j < H.size(); ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            r.row_sum[j] += std::abs(H[j][i]);
        }
        largest = j == 0 ? r.row_sum[j] : std::max(largest, r.row_sum[j]);
    }
    r.B = 1.0 / ((largest + largest) + (largest + largest));
    return r;
}

/// ballCert: 0 < B, the residual of G H at most 1/2, and 2 B |H_j| at most 1 for every row.
bool aux_ball_cert(const std::vector<double> &gi, std::size_t n, std::size_t q, const Matrix &H,
                   const Radius &R) {
    const auto G = [&](std::size_t i, std::size_t l) { return aux_entry(gi, n, i, l); };
    if (!(0.0 < R.B)) {
        return false;
    }
    double residual = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double row = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            row += std::abs((i == j ? 1.0 : 0.0) - aux_dot(
                                                       q, [&](std::size_t l) { return G(i, l); },
                                                       [&](std::size_t l) { return H[l][j]; }));
        }
        residual = i == 0 ? row : std::max(residual, row);
    }
    if (!(residual <= 0.5)) {
        return false;
    }
    for (std::size_t j = 0; j < q; ++j) {
        if (!((R.B + R.B) * R.row_sum[j] <= 1.0)) {
            return false;
        }
    }
    return true;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::is_full_dim are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &c) {
    check_tol(tol_arg, c.dtype(), "is_full_dim");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool PolyZonotope::is_full_dim(Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, c_);
    }

    // 1. a set without generators is full-dimensional only in dimension 0
    const std::size_t n = std::size_t(dim()), q = std::size_t(GI_.shape()[0]);
    // 2. degenerate sizes
    if (q == 0 || n == 0) {
        return n == 0;
    }

    // 3. the candidate right inverse H of G = GI' and the radius of the interval enclosure of it
    const std::vector<double> gi = GI_.data();
    // 4. right inverse
    const Matrix H = aux_right_inverse(gi, n, q);
    // 5. radius
    const Radius R = aux_radius(H, n);

    // 6. the ball certificate
    return aux_ball_cert(gi, n, q, H, R);
}

bool PolyZonotope::is_full_dim_impl(Tol tol) const { return is_full_dim(tol); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
