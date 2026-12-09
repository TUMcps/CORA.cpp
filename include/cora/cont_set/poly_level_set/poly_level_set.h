// poly_level_set - the class of polynomial equality constraints on factors
//
//           P = { x in [-1, 1]^p | A mu_R(x) = b },  mu_R(x)_k = prod_i x_i^R[k][i]
//
// The rows A mu_R(x) = b on the box [-1, 1]^p: A (m, q) holds the coefficient of each of the q
// monomials in each of the m rows, R the exponents (one column of p entries per monomial) and b (m)
// the right-hand sides. It is the constraint of a constrained polynomial zonotope (ConPolyZono).
// The polynomial A mu_R(x) - b of the rows is a polynomial zonotope over the factors (lhs), which
// carries the operations on monomials; a point is tested by the level set of the rows (level_set).
// Not a ContSet: a set of factors, with no center, interval or plot.
//
// Syntax:
//           PolyLevelSet P(A, b, R, p);
//           PolyLevelSet P = PolyLevelSet::none(like, p);
//
// Inputs:
//           A - the coefficients of the monomials (m, q), one row per equation
//           b - the right-hand sides (m)
//           R - the exponents, one column of p entries for each of the q monomials
//           p - the number of factors
//           like - a tensor of the backend and dtype of the result
//
// Outputs:
//           P - the constraint system with the rows A mu_R(x) = b on p factors; the one without
//             rows
//
// See also: cora/cont_set/con_poly_zono/con_poly_zono.h, cora/cont_set/level_set/level_set.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA.cpp only: the constraints of conPolyZono (CORA's fields A, b and EC)
// CORALean: ContSet/PolyLevelSet/Float/PolyLevelSet.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/level_set/level_set.h"
#include "cora/cont_set/mask.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::sets {

/// The polynomial equalities A mu_R(x) = b on factors.
class PolyLevelSet {
  private:
    // Data ----------------------------------------------------------------------------------------

    Tensor A_;    ///< the coefficients of the monomials (m, q), one row per equation
    Tensor b_;    ///< the right-hand sides (m)
    Exponents R_; ///< the exponents of the monomials, one column of p entries each
    int64_t p_;   ///< the number of factors

  public:
    // Construction --------------------------------------------------------------------------------

    /// The rows A mu_R(x) = b of p factors: A (m, q), b (m), R one exponent column per monomial.
    PolyLevelSet(Tensor A, Tensor b, Exponents R, int64_t p);

    /// No rows on p factors; the tensors are of the backend and dtype of `like`.
    static PolyLevelSet none(const Tensor &like, int64_t p);


    // Basic ---------------------------------------------------------------------------------------

    /// The matrix A of the constraints A x^R = b.
    const Tensor &A() const noexcept { return A_; }

    /// The offset b of the equalities.
    const Tensor &b() const noexcept { return b_; }

    /// The exponent matrix R of the monomials.
    const Exponents &exponents() const noexcept { return R_; }

    /// The rows m, the monomials q and the factors p.
    int64_t num_rows() const noexcept { return A_.shape()[0]; }

    /// The number of monomials.
    int64_t num_monomials() const noexcept { return int64_t(R_.size()); }

    /// The number of variables.
    int64_t num_vars() const noexcept { return p_; }


    // Conversions ---------------------------------------------------------------------------------

    /// The rows as a level set of the p factors, each row an equation.
    LevelSet level_set() const;


    // Operations ----------------------------------------------------------------------------------

    /// The rows of P below these, on the same factors, over both monomial lists.
    PolyLevelSet and_rows(const PolyLevelSet &P) const;

    /// Both systems, each on its own block of factors.
    PolyLevelSet cart_prod(const PolyLevelSet &P) const;

    /// The monomials of equal exponents merged into the one of the least index, each sum from the
    /// last to the first (PolyZonotope::compact_gens of lhs).
    PolyLevelSet compact() const;

    /// Whether each point of x (..., N, p), or the one point (p), is in the interval and meets
    /// every row within tol (the test of LevelSet): a mask (..., N).
    Mask contains(const Tensor &x, Tol tol = std::nullopt) const;

    /// `a` copies of the rows, copy j on the j-th block of factors.
    PolyLevelSet copies(int64_t a) const;

    /// The rows at x_k = cen + rad x_k: every monomial expanded binomially in x_k, one column per
    /// power of each monomial, nothing merged.
    PolyLevelSet get_subset(int64_t k, double cen, double rad) const;

    /// The polynomial A mu_R(x) - b as a polynomial zonotope of the m rows over the factors ids:
    /// center -b, one dependent generator per monomial (a column of A), nothing merged.
    PolyZonotope lhs(const std::vector<int64_t> &ids) const;

    /// The same rows over p + r factors, the last r read by none.
    PolyLevelSet pad_vars(int64_t r) const;

    /// The rows over the factors f: factor k is this system's factor f[k].
    PolyLevelSet reindex_vars(const std::vector<int64_t> &f) const;
};

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
