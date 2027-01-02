// taylm - the class of Taylor models
//
//           T = {sum_m c_m a^m + r | a_i in [-1, 1], r in [rl, ru]}
//
// A scalar model is a polynomial sum_m c_m a^m, a^m = prod_i a_i^m_i, of degree at most max_order
// in variables a_i that range over [-1, 1], plus a remainder interval [rl, ru] that holds the rest.
// The sum, the product, the quotient, the integer power and the elementary functions (sin, cos,
// tan, exp, log, sqrt, the inverse and the hyperbolic ones) of models are enclosures: a function f
// is expanded around the constant term c of its argument T, sum_k f^(k)(c)/k! (T - c)^k, plus
// the Lagrange remainder. The range of a model is bounded by the monomial bounds ("int"), branch
// and bound ("bnb", "bnbAdv"), linear-quadratic dominance ("linQuad") or Bernstein polynomials
// ("bernstein"). Affine arithmetic is the model of order 1 (Taylm::affine). An expression is
// evaluated on models with Taylm::evaluate.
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
//           x = Taylm::affine(I);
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
//             followed by those of U over the p + m variables; of order 1 for affine
//
// Operators:
//           A + B, A - B, -A, A * B, s * A, A / B, A / s and s / A
//
// See also: cora/global/expr.h, cora/sets/interval/interval.h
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
// CORA: contSet/@taylm/getCoef.m
// CORA: contSet/@taylm/getRem.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

class ConPolyZono;
class PolyZonotope;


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

    static constexpr double kDefaultEps = 1e-3; ///< bnb's precision NOLINT(tolerance): CORA's eps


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
    const std::map<Monomial, double> &get_coef() const noexcept { return terms_; }

    /// The remainder [lo, hi] that the polynomial part leaves.
    std::array<double, 2> remainder() const noexcept { return {rem_lo_, rem_hi_}; }

    /// The model itself.
    Taylm uplus() const { return *this; }


    // Conversions ---------------------------------------------------------------------------------

    /// The constrained polynomial zonotope of the models, one per coordinate, without a
    /// constraint: the polynomial zonotope of poly_zonotope.
    static ConPolyZono con_poly_zono(const std::vector<Taylm> &T);

    /// The bounds of the model over its variables: the remainder plus the bounds of the monomials.
    std::array<double, 2> bounds() const;

    /// The bounds as an interval of one dimension, by the method "int" (the monomial bounds),
    /// "bnb", "bnbAdv", "linQuad" or "bernstein", the first three to the precision eps.
    Interval interval(const std::string &method = "int", double eps = kDefaultEps) const;

    /// The polynomial zonotope of the models, one per coordinate: the variables are the factors
    /// 1, ..., k, the remainders independent generators.
    static PolyZonotope poly_zonotope(const std::vector<Taylm> &T);


    // Operations ----------------------------------------------------------------------------------

    /// The arccosine, an enclosure; the range of the model lies in (-1, 1).
    Taylm acos() const;

    /// The models of order 1 of the coordinates of a bounded interval: affine arithmetic.
    static std::vector<Taylm> affine(const Interval &I);

    /// The arcsine, an enclosure; the range of the model lies in (-1, 1).
    Taylm asin() const;

    /// The arctangent, an enclosure.
    Taylm atan() const;

    /// The cosine, an enclosure.
    Taylm cos() const;

    /// The hyperbolic cosine, an enclosure.
    Taylm cosh() const;

    /// The determinant of a square matrix of models (rows of models of the same variables).
    static Taylm det(const std::vector<std::vector<Taylm>> &A);

    /// The record of display, repr and to_json: the polynomial and the remainder.
    Record record() const;

    /// The value of the expression f on the models x (one per variable of f): an enclosure of
    /// its range over the variables' box, where the dependency stays as far as f is
    /// n empty models in n variables: no terms, the remainder [1, 0].
    static std::vector<Taylm> empty(int64_t n);

    /// polynomial.
    static Taylm evaluate(const tensor::Expr &f, const std::vector<Taylm> &x);

    /// The exponential, an enclosure.
    Taylm exp() const;

    /// The models x_i = mid + rad a_i of the coordinates of the interval (finite bounds, one
    /// variable per coordinate).
    static std::vector<Taylm> from_interval(const Interval &I, int max_order = kDefaultMaxOrder);

    /// The models of the coordinates of a polynomial zonotope over its factors, then one variable
    /// per independent generator; degrees above max_order move into the remainder.
    static std::vector<Taylm> from_poly_zonotope(const PolyZonotope &pz,
                                                 int max_order = kDefaultMaxOrder);

    /// The models c_i + G(i, :) a of the coordinates of the zonotope (one variable per
    /// generator).
    static std::vector<Taylm> from_zonotope(const Zonotope &Z, int max_order = kDefaultMaxOrder);

    /// The models of the coordinates of Z followed by those of the interval U (one variable per
    /// generator, then one per coordinate of U), all over the same variables: the state and the
    /// input of a flow f(x, u).
    static std::vector<Taylm> from_zonotope_and_box(const Zonotope &Z, const Interval &U,
                                                    int max_order = kDefaultMaxOrder);

    /// The models of a random interval of n (default random) coordinates.
    static std::vector<Taylm> generate_random(Rng &rng,
                                              std::optional<int64_t> dimension = std::nullopt);

    /// The polynomial part as an expression of the variables a_0, ..., a_{vars - 1}.
    tensor::Expr get_syms() const;

    /// The natural logarithm, an enclosure; the range of the model is positive.
    Taylm log() const;

    /// The quotient A B^-1 of the rows of a matrix of models by those of a square one over the
    /// same variables (a 1 by 1 divisor divides every entry), an enclosure.
    static std::vector<std::vector<Taylm>> mrdivide(const std::vector<std::vector<Taylm>> &A,
                                                    const std::vector<std::vector<Taylm>> &B);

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

    /// The n-th power for an integer n, by repeated products; a negative one is that of 1 / T,
    /// whose range excludes 0.
    Taylm power(int n) const;

    /// The power of a multiple of 1/2: an integer as power(int), else that of sqrt(T) (the range
    /// is positive); Error::not_supported for another exponent.
    Taylm power(double exponent) const;

    /// The product of models of the same variables, from the first to the last.
    static Taylm prod(const std::vector<Taylm> &T);

    /// The quotient by a model of the same variables, whose range excludes 0: the product with
    /// the enclosure of its inverse.
    Taylm rdivide(const Taylm &S) const;

    /// The quotient by a nonzero number.
    Taylm rdivide(double s) const;

    /// The quotient of a number by a model whose range excludes 0.
    static Taylm rdivide(double s, const Taylm &S);

    /// The model on the box I of its variables, as a model of new variables on [-1, 1]: the
    /// substitution a_i = mid_i + rad_i b_i.
    Taylm reexpand(const Interval &I) const;

    /// Whether the models are proven to be "emptySet" or "point" (tol, default 0).
    static bool representsa(const std::vector<Taylm> &T, const std::string &type,
                            Tol tol = std::nullopt);

    /// The sine, an enclosure.
    Taylm sin() const;

    /// The hyperbolic sine, an enclosure.
    Taylm sinh() const;

    /// The square root, an enclosure; the range of the model is positive.
    Taylm sqrt() const;

    /// The sum of models of the same variables.
    static Taylm sum(const std::vector<Taylm> &T);

    /// An "upper" (default) or "lower" bound of dir' x over the models.
    static double support_function(const std::vector<Taylm> &T, const Tensor &dir,
                                   const std::string &type = "upper");

    /// The tangent, an enclosure; the range of the model holds no pole of the tangent.
    Taylm tan() const;

    /// The hyperbolic tangent, an enclosure.
    Taylm tanh() const;

    /// The product with a model of the same variables: the terms above max_order and the
    /// remainders go to the remainder.
    Taylm times(const Taylm &S) const;

    /// The model scaled by a number.
    Taylm times(double s) const;

    /// The trace of a square matrix of models: the sum of its diagonal.
    static Taylm trace(const std::vector<std::vector<Taylm>> &A);

    /// Points (p, n) whose convex hull contains the set of the models, one per coordinate.
    static Tensor vertices(const std::vector<Taylm> &T);

  private:
    // Private -------------------------------------------------------------------------------------

    Taylm(int64_t vars, int max_order) : vars_(vars), max_order_(max_order) {}

    /// The model over `before + vars_ + after` variables, its own ones in the middle.
    Taylm embedded(int64_t before, int64_t after) const;

    /// The range of the polynomial part alone, by the monomial bounds.
    std::array<double, 2> polynomial_bounds() const;

    /// The model with the interval r added to its remainder.
    Taylm widened(const std::array<double, 2> &r) const {
        Taylm out = *this;
        out.rem_lo_ += r[0];
        out.rem_hi_ += r[1];
        return out;
    }

    /// The terms of T of degree at most d, and the other terms with the remainder.
    friend std::array<Taylm, 2> priv_split_degree(const Taylm &T, int d);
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

/// The quotient of two Taylor models.
Taylm operator/(const Taylm &a, const Taylm &b);

/// The Taylor model divided by a number.
Taylm operator/(const Taylm &a, double s);

/// A number divided by a Taylor model.
Taylm operator/(double s, const Taylm &a);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
