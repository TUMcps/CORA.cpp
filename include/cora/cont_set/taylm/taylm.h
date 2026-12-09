// taylm - the class of Taylor models
//
//           T = {sum_m c_m a^m + r | a_i in [-1, 1], r in [rl, ru]}
//
// A scalar model is a polynomial sum_m c_m a^m, a^m = prod_i a_i^m_i, of degree at most max_order
// in variables a_i that range over [-1, 1], plus a remainder interval [rl, ru] that holds the rest.
// The sum, the product and the integer power of models are enclosures. The range of a model bounds
// every monomial by [0, 1] (even exponents) or [-1, 1] and adds the bounds. An expression is
// evaluated on models with Taylm::evaluate: sums, products and integer powers stay polynomial,
// every other operation is replaced by the interval of its operand's range (sound, but the
// dependency on the variables is lost there). The bounds of branch and bound, Bernstein polynomials
// and linear-quadratic forms, the expansions of sin, cos, exp and log, and the matrix functions are
// not available (docs/cora-differences.md).
//
// Syntax:
//           Taylm T = Taylm::constant(c, vars);
//           Taylm T = Taylm::constant(c, vars, max_order);
//           Taylm T = Taylm::from_range(lo, hi, vars);
//           Taylm T = Taylm::from_range(lo, hi, vars, max_order);
//           x = Taylm::from_interval(I);
//           x = Taylm::from_interval(I, max_order);
//           x = Taylm::from_zonotope(Z);
//           x = Taylm::from_zonotope(Z, max_order);
//           x = Taylm::from_zonotope_and_box(Z, U);
//           x = Taylm::from_zonotope_and_box(Z, U, max_order);
//
// Inputs:
//           c - the constant value
//           lo - the lower end of the range of from_range
//           hi - the upper end of the range of from_range, not below lo (Error::wrong_value)
//           vars - the number of variables a_1, ..., a_vars, nonnegative (Error::wrong_value)
//           I - a bounded interval of dimension n, not empty and not a batch (Error::wrong_value)
//           Z - a zonotope of dimension n with p generators, not a batch (Error::wrong_value)
//           U - a bounded interval of dimension m, as I
//           max_order - the highest degree of the polynomial part, at least 1 (Error::wrong_value);
//             default 6
//
// Outputs:
//           T - the model of the constant c, or the model of the range [lo, hi]: the midpoint as
//             the constant and the half-width as the remainder, without dependency on the variables
//           x - one model per coordinate: the center and the radius times a variable for an
//             interval (one variable per coordinate), the center and the generators times their
//             variables for a zonotope (one variable per generator); with U, the models of Z
//             followed by those of U over the p + m variables
//
// Operators:
//           A + B, A - B, -A, A * B and s * A
//
// See also: cora/global/expr.h, cora/cont_set/interval/interval.h
//
// References:
//    [1] K. Makino, M. Berz. "Taylor models and other validated functional inclusion methods",
//        International Journal of Pure and Applied Mathematics, 2003.
//    [2] M. Althoff, D. Grebenyuk, N. Kochdumper. "Implementation of Taylor models in CORA 2018",
//        ARCH18.

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@taylm/taylm.m
// CORA: contSet/@taylm/dim.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/expr.h"

#include <array>
#include <cstdint>
#include <map>
#include <vector>

namespace cora::sets {
// Taylor models -----------------------------------------------------------------------------------

/// A Taylor model: a polynomial in variables on the box [-1, 1]^vars, plus a remainder interval.
class Taylm {
  public:
    /// The exponents of the variables of one monomial.
    using Monomial = std::vector<int>;

  private:
    // Data ----------------------------------------------------------------------------------------

    int64_t vars_;                     ///< the number of variables a_1..a_k
    int max_order_;                    ///< the highest degree of the polynomial
    std::map<Monomial, double> terms_; ///< the coefficient of every monomial
    double rem_lo_ = 0.0;              ///< the lower bound of the remainder interval
    double rem_hi_ = 0.0;              ///< the upper bound of the remainder interval

  public:
    /// The default degree of the polynomial part.
    static constexpr int kDefaultMaxOrder = 6;


    // Construction --------------------------------------------------------------------------------

    /// The constant c in `vars` variables.
    static Taylm constant(double c, int64_t vars, int max_order = kDefaultMaxOrder);

    /// A model with no dependency on the variables that holds the interval [lo, hi]: the midpoint
    /// as the constant, the half-width as the remainder.
    static Taylm from_range(double lo, double hi, int64_t vars, int max_order = kDefaultMaxOrder);


    // Basic ---------------------------------------------------------------------------------------

    /// The number of variables.
    int64_t num_vars() const noexcept { return vars_; }

    /// The largest order of a term.
    int max_order() const noexcept { return max_order_; }

    /// The polynomial part: the coefficient of every monomial that has one.
    const std::map<Monomial, double> &coefficients() const noexcept { return terms_; }

    /// The remainder [lo, hi] that the polynomial part leaves.
    std::array<double, 2> remainder() const noexcept { return {rem_lo_, rem_hi_}; }

    /// The model itself.
    Taylm uplus() const { return *this; }


    // Conversions ---------------------------------------------------------------------------------

    /// The bounds of the model over its variables: the remainder plus the bounds of the monomials.
    std::array<double, 2> bounds() const;

    /// The same bounds as an interval of one dimension.
    Interval interval() const;


    // Operations ----------------------------------------------------------------------------------

    /// The value of the expression f on the models x (one per variable of f): an enclosure of
    /// its range over the variables' box, where the dependency stays as far as f is
    /// polynomial.
    static Taylm evaluate(const tensor::Expr &f, const std::vector<Taylm> &x);

    /// The models x_i = mid + rad a_i of the coordinates of the interval (finite bounds, one
    /// variable per coordinate).
    static std::vector<Taylm> from_interval(const Interval &I, int max_order = kDefaultMaxOrder);

    /// The models c_i + G(i, :) a of the coordinates of the zonotope (one variable per
    /// generator).
    static std::vector<Taylm> from_zonotope(const Zonotope &Z, int max_order = kDefaultMaxOrder);

    /// The models of the coordinates of Z followed by those of the interval U (one variable per
    /// generator, then one per coordinate of U), all over the same variables: the state and the
    /// input of a flow f(x, u).
    static std::vector<Taylm> from_zonotope_and_box(const Zonotope &Z, const Interval &U,
                                                    int max_order = kDefaultMaxOrder);

    /// The sum with a model of the same variables.
    Taylm plus(const Taylm &S) const;

    /// The sum with a number.
    Taylm plus(double s) const;

    /// The difference of two models.
    Taylm minus(const Taylm &S) const;

    /// The model minus a number.
    Taylm minus(double s) const;

    /// The negated model.
    Taylm uminus() const;

    /// The n-th power for an integer n >= 0, by repeated products.
    Taylm power(int n) const;

    /// The product with a model of the same variables: the terms above max_order and the
    /// remainders go to the remainder.
    Taylm times(const Taylm &S) const;

    /// The model scaled by a number.
    Taylm times(double s) const;

  private:
    // Private -------------------------------------------------------------------------------------

    Taylm(int64_t vars, int max_order) : vars_(vars), max_order_(max_order) {}

    /// The model over `before + vars_ + after` variables, its own ones in the middle.
    Taylm embedded(int64_t before, int64_t after) const;

    /// The range of the polynomial part alone, by the monomial bounds.
    std::array<double, 2> polynomial_bounds() const;
};


// Operators ---------------------------------------------------------------------------------------

/// The sum of two Taylor models.
Taylm operator+(const Taylm &a, const Taylm &b);

/// The difference of two Taylor models.
Taylm operator-(const Taylm &a, const Taylm &b);

/// The negated Taylor model.
Taylm operator-(const Taylm &a);

/// The product of two Taylor models.
Taylm operator*(const Taylm &a, const Taylm &b);

/// The Taylor model scaled by a number.
Taylm operator*(double s, const Taylm &a);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
