// taylm - lean::Taylm, a Taylor model computed by CORALean
//
// Syntax:
//           lean::Taylm T(cora_T);
//           lean::Taylm R = T.times(T.plus(2.0), T.max_order());
//           lean::Taylm C = lean::taylm_constant(0.5, 2, 3);
//
// Parts:
//           the terms in the oracle's order (sorted by their exponents, as cora::sets::Taylm's
//           map), the remainder and the error interval that the sound float operations add; at
//           dtype nearest the interval is zero
//
// See also: lean/request.h, cora/sets/taylm/taylm.h

// Authors:       Claude Opus 5.5
// Written:       20-November-2026
// Last update:   15-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/request.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zonotope/zonotope.h"

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

/// A Taylor model computed by CORALean.
class Taylm {
  public:
    /// One term: the exponents of the monomial and the coefficient.
    using Term = std::pair<cora::sets::Taylm::Monomial, double>;

    /// The model of a cora::sets::Taylm, its terms in the order of its map, no error interval.
    explicit Taylm(const cora::sets::Taylm &T);

    /// The number of variables.
    int64_t num_vars() const noexcept { return vars_; }

    /// The largest order of a term.
    int max_order() const noexcept { return max_order_; }

    /// The terms of the polynomial.
    const std::vector<Term> &terms() const noexcept { return terms_; }

    /// The bounds of the remainder.
    std::array<double, 2> remainder() const noexcept { return rem_; }
    /// The error interval: what the roundings of the sound operations cost.
    std::array<double, 2> error() const noexcept { return err_; }


    // Operations -------------------------------------------------------------------------------

    /// The sum and the difference with a model of the same variables, and with a number.
    Taylm plus(const Taylm &Q) const;

    /// The Minkowski sum of the taylm and another set.
    Taylm plus(double s) const;

    /// The difference of the taylm and another one.
    Taylm minus(const Taylm &Q) const;

    /// The difference of the taylm and another one.
    Taylm minus(double s) const;
    /// The negated model and the model itself.
    Taylm uminus() const;

    /// The model itself, CORA's uplus.
    Taylm uplus() const;
    /// The product with a model, truncated at max_order, and with a number.
    Taylm times(const Taylm &Q, int max_order) const;

    /// The product of the taylm and another one.
    Taylm times(double s) const;
    /// The k-th power, k >= 0.
    Taylm power(int k) const;
    /// The range over the variables' box (CORA's interval, method "int").
    std::array<double, 2> bounds() const;
    /// The range by a method of CORA's interval: "int", "bnb", "bnbAdv" or "bernstein".
    std::array<double, 2> bounds(const std::string &method, double eps) const;
    /// The model at m + r b, over new variables b on [-1, 1] (CORA's reexpand).
    Taylm reexpand(const Tensor &m, const Tensor &r) const;

    /// The elementary function `op` (sin, cos, tan, exp, log, asin, acos, atan, sinh, cosh,
    /// tanh) of the model, CORA.cpp's expansion; the oracle refuses a model outside the domain.
    Taylm function(const std::string &op) const;

    /// The quotient with a model of the same variables: CORA's rdivide, or mrdivide.
    Taylm rdivide(const Taylm &Q, bool matrix = false) const;

    /// The quotient with a number.
    Taylm rdivide(double s, bool matrix = false) const;

    /// The quotient of a number by a model.
    static Taylm rdivide(double s, const Taylm &Q, bool matrix = false);

    /// The sum of the models of one list, from the first to the last.
    static Taylm sum(const std::vector<Taylm> &T);

    /// The empty models of n coordinates (`taylm.empty`).
    static std::vector<Taylm> empty(int64_t n);

    /// Whether the models are proven to be `type` (`taylm.representsa`).
    static bool representsa(const std::vector<Taylm> &T, const std::string &type);

    /// The bound of dir' x over the models (`taylm.supportFunc`), dir (n, 1).
    static double support_function(const std::vector<Taylm> &T, const Tensor &dir,
                                   const std::string &type);

    /// The product of the models of one list, each product at the running order.
    static Taylm prod(const std::vector<Taylm> &T);

    /// The sum of the diagonal of a square matrix of models, given as rows.
    static Taylm trace(const std::vector<std::vector<Taylm>> &A);

    /// The determinant of a square matrix of models, given as rows: Laplace's expansion.
    static Taylm det(const std::vector<std::vector<Taylm>> &A);

    /// The models of order 1 of a box, one per coordinate (CORA's affine arithmetic).
    static std::vector<Taylm> affine(const cora::sets::Interval &I);


    // Polynomial zonotopes ------------------------------------------------------------------------

    /// The models of the coordinates of a polynomial zonotope (`taylm.fromPolyZonotope`, CORA.cpp's
    /// Taylm::from_poly_zonotope at nearest): the factors, then one variable per independent
    /// generator.
    static std::vector<Taylm> from_poly_zonotope(const cora::sets::PolyZonotope &P, int max_order);

    /// The models of the coordinates of a zonotope, one variable per generator
    /// (Taylm::from_zonotope; `taylm.fromZonotope`, Zonotope.taylm). Terms of coefficient zero
    /// stay in them.
    static std::vector<Taylm> from_zonotope(const cora::sets::Zonotope &Z, int max_order);

    /// The models of the coordinates of an interval, one variable per coordinate
    /// (Taylm::from_interval; `taylm.fromInterval`, Interval.taylm). Terms of coefficient zero
    /// stay in them.
    static std::vector<Taylm> from_interval(const cora::sets::Interval &I, int max_order);

    /// The polynomial zonotope of the models (`taylm.polyZonotope`, CORA.cpp's poly_zonotope at
    /// nearest), on the identifiers 1..k.
    static PolyZonotope poly_zonotope(const std::vector<Taylm> &T);


    // Wire form -----------------------------------------------------------------------------------

    /// The taylm as JSON, the wire format of the oracle.
    Json to_json() const;
    /// The model of a reply's model object (the `T` form with `Ierr`).
    static Taylm from_model(const Reply &T);

  private:
    Taylm() = default;
    static Taylm from_reply(const Reply &reply);

    int64_t vars_ = 0;
    int max_order_ = 0;
    std::vector<Term> terms_;
    std::array<double, 2> rem_ = {0, 0}, err_ = {0, 0};
};

/// taylm.constant: the model of the number c over `vars` variables (no term for a zero).
Taylm taylm_constant(double c, int64_t vars, int max_order);

/// taylm.fromRange: the model of the range [lo, hi], its middle the constant and its half width
/// the remainder.
Taylm taylm_from_range(double lo, double hi, int64_t vars, int max_order);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
