// taylm - lean::Taylm, a Taylor model computed by CORALean
//
// Syntax:
//           lean::Taylm T(cora_T);
//           lean::Taylm R = T.times(T.plus(2.0), T.max_order());
//           lean::Taylm C = lean::taylm_constant(0.5, 2, 3);
//
// Operations:
//           one method per `taylm.*` op of the oracle, named as CORA.cpp names CORA's; times with
//           a model takes the order the product is truncated at (CORA.cpp's is the first
//           model's)
//
// Parts:
//           the terms in the oracle's order (sorted by their exponents, as cora::sets::Taylm's
//           map), the remainder and the error box that the sound float operations add; at dtype
//           nearest the box is zero
//
// See also: lean/request.h, cora/cont_set/taylm/taylm.h

// Authors:       Claude Opus 5.5
// Written:       20-November-2026
// Last update:   24-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/taylm/taylm.h"
#include "cora/global/oracle/request.h"

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::lean {

/// A Taylor model computed by CORALean.
class Taylm {
  public:
    /// One term: the exponents of the monomial and the coefficient.
    using Term = std::pair<cora::sets::Taylm::Monomial, double>;

    /// The model of a cora::sets::Taylm, its terms in the order of its map, no error box.
    explicit Taylm(const cora::sets::Taylm &T);

    /// The number of variables.
    int64_t num_vars() const noexcept { return vars_; }

    /// The largest order of a term.
    int max_order() const noexcept { return max_order_; }

    /// The terms of the polynomial.
    const std::vector<Term> &terms() const noexcept { return terms_; }

    /// The bounds of the remainder.
    std::array<double, 2> remainder() const noexcept { return rem_; }
    /// The error box: what the roundings of the sound operations cost.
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
