// priv_fit - a polynomial that is small on one side of points, fitted by linear programs
//
// The level sets that enclose points or a polynomial zonotope: the exponents of the monomials up to
// a degree, their values at points about a center, the coefficients by linear programs and the
// polynomial as an expression.
//
// Syntax:
//           std::vector<std::vector<int>> E = priv_exponents(n, order);
//           std::vector<double> D = priv_monomials(points, center, E);
//           std::vector<double> coeff = priv_fit_normalized(D, k, tight);
//           tensor::Expr f = priv_polynomial(coeff, E, center);
//
// See also: priv_fit.cpp, LevelSet::enclose_points, PolyZonotope::level_set

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the parts that CORA repeats in levelSet/enclosePoints and polyZonotope/levelSet

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"

#include <cstddef>
#include <vector>

namespace cora::sets {

/// Every vector of n exponents whose sum is at most order, the last one changing fastest.
std::vector<std::vector<int>> priv_exponents(int n, int order);

/// The monomials of E at the points (N, n, row-major) minus the center, one row (size E) a point.
std::vector<double> priv_monomials(const std::vector<double> &points,
                                   const std::vector<double> &center,
                                   const std::vector<std::vector<int>> &E);

/// The coefficients c (k = size of a row of D) with D c <= 0 in every row and sum(c) = 1 or -1
/// (the better of the two) whose largest -D c over the first `tight` rows is least.
std::vector<double> priv_fit_normalized(const std::vector<double> &D, std::size_t k,
                                        std::size_t tight);

/// The same without the sum but with c_i >= 0.1 for the columns in `positive`, over every row.
std::vector<double> priv_fit_positive(const std::vector<double> &D, std::size_t k,
                                      const std::vector<std::size_t> &positive);

/// sum_i coeff_i prod_d (x_d - center_d)^E_id.
tensor::Expr priv_polynomial(const std::vector<double> &coeff,
                             const std::vector<std::vector<int>> &E,
                             const std::vector<double> &center);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
