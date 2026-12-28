// con_poly_zono - the constrained polynomial zonotope of an ellipsoid
//
// The columns of a factor G of the shape matrix each depend on a factor of their own, and the
// constraint holds the factors in the unit ball: with the extra factor beta = alpha_{n+1} in
// [-1, 1] the equation  sum_j alpha_j^2 - beta / 2 = 1 / 2  gives sum_j alpha_j^2 = (1 + beta) / 2
// in [0, 1]. No stored factor has G G' = Q exactly, and one below Q loses points of the ellipsoid.
// G is the Cholesky factor of Q with its diagonal raised by 2^-28 of itself, and G G' - Q is
// checked to be positive semidefinite: the set is wider by about 2e-9 of itself, by up to 6e-5
// across a flat ellipsoid. Without this certificate the set is the ellipsoid's box.
//
// Syntax:
//           ConPolyZono cPZ = E.con_poly_zono();
//           ConPolyZono cPZ(E);
//
// Inputs:
//           E - ellipsoid of dimension n, single and not empty
//
// Outputs:
//           cPZ - the constrained polynomial zonotope with n + 1 factors
//
// Guarantee: outer
//
// See also: poly_zonotope, interval

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/ellipsoid/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Data --------------------------------------------------------------------------------------------

/// The exponents of the n generators over n + 1 factors: one factor each, the last unused.
Exponents aux_generator_exponents(int64_t n) {
    Exponents E(std::size_t(n), std::vector<int>(std::size_t(n) + 1, 0));
    for (std::size_t j = 0; j < std::size_t(n); ++j) {
        E[j][j] = 1;
    }
    return E;
}

/// The exponents of the monomials alpha_1^2, ..., alpha_n^2, beta of the constraint.
Exponents aux_constraint_exponents(int64_t n) {
    Exponents EC(std::size_t(n) + 1, std::vector<int>(std::size_t(n) + 1, 0));
    for (std::size_t j = 0; j < std::size_t(n); ++j) {
        EC[j][j] = 2;
    }
    EC[std::size_t(n)][std::size_t(n)] = 1;
    return EC;
}

/// The coefficients (1, n + 1) of the constraint sum alpha_j^2 - beta / 2 = 1 / 2.
Tensor aux_constraint_coefficients(const Tensor &like, int64_t n) {
    std::vector<double> a(std::size_t(n) + 1, 1.0);
    a[std::size_t(n)] = -0.5;
    return Tensor::like(like, a, {1, n + 1});
}


// The factor --------------------------------------------------------------------------------------

/// A square matrix, row by row.
struct Matrix {
    std::size_t n;            ///< the number of rows
    std::vector<double> data; ///< the entries

    /// The entry i, j.
    double &at(std::size_t i, std::size_t j) { return data[i * n + j]; }
    /// The entry i, j.
    double at(std::size_t i, std::size_t j) const { return data[i * n + j]; }
};

/// The product of the rows i and j of L over the first m columns, summed from the last on.
double aux_rows(const Matrix &L, std::size_t i, std::size_t j, std::size_t m) {
    double sum = 0.0;
    for (std::size_t k = m; k-- > 0;) {
        sum = L.at(i, k) * L.at(j, k) + sum;
    }
    return sum;
}

/// The Cholesky factor of Q with the diagonal raised by 2^-28 of itself, each pivot lowered by
/// 2^-30 of its entry; a column without a positive pivot is 0.
Matrix aux_outer_factor(const Matrix &Q) {
    Matrix L{Q.n, std::vector<double>(Q.data.size(), 0.0)};
    for (std::size_t j = 0; j < Q.n; ++j) {
        // the pivot, its root as x / sqrt(x)
        const double q = Q.at(j, j) + std::ldexp(std::abs(Q.at(j, j)), -28);
        const double x = q - std::ldexp(std::abs(q), -30) - aux_rows(L, j, j, j);
        if (!(x > 0.0)) {
            continue;
        }
        const double d = x / std::sqrt(x);
        // the entries below
        for (std::size_t i = j + 1; i < Q.n; ++i) {
            L.at(i, j) = (Q.at(i, j) - aux_rows(L, i, j, j)) / d;
        }
        L.at(j, j) = d;
    }
    return L;
}

/// Whether G G' - Q is diagonally dominant with a symmetric Q, so that the ellipsoid of G holds
/// that of Q.
bool aux_is_outer_factor(const Matrix &Q, const Matrix &G) {
    for (std::size_t i = 0; i < Q.n; ++i) {
        double rest = 0.0;
        for (std::size_t j = Q.n; j-- > 0;) {
            if (Q.at(i, j) != Q.at(j, i)) {
                return false;
            }
            rest = (j == i ? 0.0 : std::abs(aux_rows(G, i, j, Q.n) - Q.at(i, j))) + rest;
        }
        if (!(rest <= aux_rows(G, i, i, Q.n) - Q.at(i, i))) {
            return false;
        }
    }
    return true;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::con_poly_zono are wrong.
void aux_check_inputs(const Ellipsoid &self) {
    if (!(!priv_is_empty(self))) {
        CORA_FAIL(Error::empty_set, std::string("the ellipsoid is empty"));
    }
    priv_check_unbatched(self);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono Ellipsoid::con_poly_zono() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. a factor of the shape matrix from above
    const int64_t n = dim();
    const Matrix Q{std::size_t(n), Q_.data()}, F = aux_outer_factor(Q);
    // 2. without its certificate the set of the box
    if (!aux_is_outer_factor(Q, F)) {
        return interval().con_poly_zono();
    }
    // 3. the generators, one per row, each on a factor of its own
    const Tensor G = Tensor::like(Q_, F.data, {n, n}).matrix_transpose();
    // 4. the constraint: sum alpha_j^2 - beta / 2 = 1 / 2
    const Tensor A = aux_constraint_coefficients(Q_, n), b = Tensor::like(Q_, {0.5}, {1});
    // 5. the set
    return ConPolyZono(q_, G, aux_generator_exponents(n), A, b, aux_constraint_exponents(n),
                       Q_.zeros_like({0, n}), PolyZonotope::fresh_ids(n + 1));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
