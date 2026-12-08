// level_set - the rows of a constraint system as a level set
//
//           f_i(x) = sum_k A(i, k) prod_j x_j^R[k][j] - b_i == 0,  i = 1..m
//
// The level set has the p factors as states and one '==' constraint for each row; the box [-1, 1]^p
// is not part of it.
//
// Syntax:
//           L = S.level_set();
//
// Inputs:
//           S - a constraint system on p factors with m rows
//
// Outputs:
//           L - the level set of the m rows on p states
//
// See also: contains, LevelSet

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: an operation on the constraints of conPolyZono (CORA's fields A, b and EC)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/level_set/level_set.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/expr.h"

#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The row i of the level set: sum_k A(i, k) prod_j x_j^R[k][j] - b_i, with the q monomials per
/// row and the exponents R of the p variables.
Expr aux_row(const std::vector<double> &a, double b_i, int64_t i, int64_t q, int64_t p,
             const Exponents &R) {
    Expr f(-b_i);
    for (int64_t k = 0; k < q; ++k) {
        Expr mono(a[std::size_t(i * q + k)]);
        for (int64_t j = 0; j < p; ++j) {
            if (const int e = R[std::size_t(k)][std::size_t(j)]; e > 0) {
                mono = mono * pow(Expr::var(int(j)), e);
            }
        }
        f = f + mono;
    }
    return f;
}

/// The rows of all m level-set expressions.
std::vector<Expr> aux_rows(const std::vector<double> &a, const std::vector<double> &b, int64_t m,
                           int64_t q, int64_t p, const Exponents &R) {
    std::vector<Expr> rows;
    rows.reserve(std::size_t(m));
    for (int64_t i = 0; i < m; ++i) {
        rows.push_back(aux_row(a, b[std::size_t(i)], i, q, p, R));
    }
    return rows;
}

} // namespace


// ===========================================  MAIN  =========================================== //

LevelSet PolyLevelSet::level_set() const {
    // 1. the coefficients and the offsets
    const std::vector<double> a = A_.data(), b = b_.data();
    // 2. numbers of rows and monomials
    const int64_t m = num_rows(), q = num_monomials();
    // 3. one expression per row
    const std::vector<Expr> rows = aux_rows(a, b, m, q, p_, R_);
    // 4. the level set
    return {rows, p_, std::vector<CompOp>(std::size_t(m), CompOp::eq)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
