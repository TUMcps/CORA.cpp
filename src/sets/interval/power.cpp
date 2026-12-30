// power - the elementwise power of an interval
//
// For an integer exponent e >= 0 the bounds are the hull of inf^e and sup^e, with the lower bound 0
// for an even e > 0 when inf < 0 < sup; the powers are products of e factors, up to
// numerics::kPowerProduct factors, and computed by pow above that. A negative integer e is the
// power -e of 1 ./ I. For any other exponent the bounds are [inf^e, sup^e]. An interval exponent
// gives the hull of the powers at the four corners (the two ends of the exponent, for a number as
// base). A NaN bound, which is a negative base with a non-integer exponent, is
// Error::out_of_domain.
//
// Syntax:
//           R = I.power(e);
//           R = I.power(exponent);
//           R = I.power(E2);
//           R = Interval::power(base, E2);
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//           e - the exponent, a number
//           exponent - the exponents: one number, or numbers of the shape of the elements, (n) for
//             an interval and (r, c) for an interval matrix; another shape is
//             Error::dimension_mismatch
//           E2 - the exponents, an interval whose bounds broadcast with those of I
//           base - the bases: one number, or numbers (batch..., elem...) of the shape of the bounds
//             of E2
//
// Outputs:
//           R - the interval of x^e with bounds (batch..., elem...)
//
// See also: rdivide, matrix_power

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@interval/power.m
// CORALean: ContSet/Interval/Float/Operations/Power.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "global/format.h"
#include "sets/interval/private/priv_broadcastable.h"
#include "sets/interval/private/priv_check_nan.h"
#include "sets/interval/private/priv_times.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Bounds = std::pair<Tensor, Tensor>;

/// A mask of x (1 where it holds): x compared with the number s.
Tensor aux_compare(const Tensor &x, Tensor::Binary op, double s) { return x.scalar_op(op, s); }

/// The number s with the shape of x.
Tensor aux_fill(const Tensor &x, double s) { return x.full_like(x.shape(), s); }

/// Whether the numbers x are one or have the shape of the elements of I.
bool aux_fits(const Tensor &x, const Interval &I) {
    return x.numel() == 1 || priv_fits_elements(x, I);
}

/// x^k for integers k >= 0: the product 1 * x * ... * x of k factors, up to
/// numerics::kPowerProduct factors and above that by pow.
Tensor aux_integer_power(const Tensor &x, const Tensor &k) {
    Tensor product = x.add(k).ones_like();
    const double most = k.max().item();
    const int64_t steps =
        most > numerics::kPowerProduct ? numerics::kPowerProduct : static_cast<int64_t>(most);
    for (int64_t j = 1; j <= steps; ++j) {
        product = Tensor::where(aux_compare(k, Tensor::Binary::greater_equal, double(j)),
                                product.multiply(x), product);
    }
    if (most <= numerics::kPowerProduct) {
        return product;
    }
    return Tensor::where(aux_compare(k, Tensor::Binary::greater, numerics::kPowerProduct), x.pow(k),
                         product);
}

/// The bounds of [a, b]^e for numbers e: the branches by the sign and the integrality of e.
Bounds aux_numeric_power(const Tensor &a, const Tensor &b, const Tensor &e) {
    // a negative exponent is the positive one of the reciprocal (1 where it is not used)
    const Tensor negative = aux_compare(e, Tensor::Binary::less, 0);
    const Tensor one = a.add(b).ones_like();
    const Interval inverse = Interval::rdivide(
        one, Interval(Tensor::where(negative, a, one), Tensor::where(negative, b, one)));
    const Tensor lo = Tensor::where(negative, inverse.inf(), a);
    const Tensor hi = Tensor::where(negative, inverse.sup(), b);
    const Tensor exponent = e.abs();
    const Tensor rounded = exponent.round();
    const Tensor integral =
        aux_compare(rounded.subtract(exponent).abs(), Tensor::Binary::less_equal, machine_eps());
    // integer exponents: the hull of the two end powers, 0 below an even power over a sign change
    const Tensor k = Tensor::where(integral, rounded, aux_fill(rounded, 0));
    const Tensor p1 = aux_integer_power(lo, k), p2 = aux_integer_power(hi, k);
    const Tensor even = ((k / 2.0).floor() * 2.0).equal(k);
    const Tensor changes_sign = aux_compare(lo, Tensor::Binary::less, 0)
                                    .multiply(aux_compare(hi, Tensor::Binary::greater, 0));
    const Tensor flat =
        even.multiply(aux_compare(k, Tensor::Binary::not_equal, 0)).multiply(changes_sign);
    const Tensor int_lo = Tensor::where(flat, aux_fill(p1, 0), p1.minimum(p2));
    return {Tensor::where(integral, int_lo, lo.pow(exponent)),
            Tensor::where(integral, p1.maximum(p2), hi.pow(exponent))};
}

/// The hull of the powers a^e for numbers a and the bounds of exponents (NaN for a < 0).
Bounds aux_hull_power(const std::vector<Tensor> &bases, const std::vector<Tensor> &exponents) {
    const double quiet_nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<Tensor> values;
    for (const Tensor &a : bases) {
        for (const Tensor &e : exponents) {
            values.push_back(Tensor::where(aux_compare(a, Tensor::Binary::less, 0),
                                           aux_fill(a.pow(e), quiet_nan), a.pow(e)));
        }
    }
    Tensor lo = values[0], hi = values[0];
    for (std::size_t i = 1; i < values.size(); ++i) {
        lo = lo.minimum(values[i]);
        hi = hi.maximum(values[i]);
    }
    return {lo, hi};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::power are wrong.
void aux_check_inputs(const Interval &self, const Tensor &inf, const Tensor &exponent) {
    const bool scalar_base = inf.numel() == 1;
    if (!(scalar_base || aux_fits(exponent, self))) {
        CORA_FAIL(Error::dimension_mismatch, "the exponents " + shape_text(exponent.shape()) +
                                                 " must be one number or match the bounds " +
                                                 shape_text(inf.shape()));
    }
}

/// Raises if the inputs of Interval::power are wrong.
void aux_check_inputs(const Tensor &base, const Interval &exponent) {
    // the base is one number or has the shape of the exponents
    if (!(aux_fits(base, exponent) || exponent.inf().numel() == 1)) {
        CORA_FAIL(Error::dimension_mismatch, "the base " + shape_text(base.shape()) +
                                                 " must be one number or match the exponents " +
                                                 shape_text(exponent.inf().shape()));
    }
}

/// Raises if the inputs of Interval::power are wrong.
void aux_check_power_interval(const Tensor &inf, const Interval &exponent) {
    if (!(priv_broadcastable(inf.shape(), exponent.inf().shape()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the bounds " + shape_text(inf.shape()) + " and the exponents " +
                      shape_text(exponent.inf().shape()) + " must have one shape");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Numbers as exponents ----------------------------------------------------------------------------

Interval Interval::power(double exponent) const {
    // check inputs
    InputChecks checks;

    // 1. a scalar exponent
    return power(inf_.full_like({1}, exponent));
}

Interval Interval::power(const Tensor &exponent) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, inf_, exponent);
    }

    // 1. empty
    if (is_empty()) {
        return *this;
    }
    // 2. the numeric power
    const auto [lo, hi] = aux_numeric_power(inf_, sup_, exponent);
    // 3. nan
    priv_check_nan(lo, hi, "base >= 0");
    // 4. the interval
    const auto [low, high] = priv_real_ends(lo, hi);
    return with(low, high);
}


// Intervals as exponents --------------------------------------------------------------------------

Interval Interval::power(const Tensor &base, const Interval &exponent) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(base, exponent);
    }

    // 1. the hull of the powers at the two ends of the exponent
    const auto [lo, hi] = aux_hull_power({base}, {exponent.inf(), exponent.sup()});
    // 2. nan
    priv_check_nan(lo, hi, "base >= 0");

    // 3. the interval
    const auto [low, high] = priv_real_ends(lo, hi);
    return exponent.with(low, high);
}

Interval Interval::power(const Interval &exponent) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_power_interval(inf_, exponent);
    }

    // 1. the hull of the powers
    const auto [lo, hi] = aux_hull_power({inf_, sup_}, {exponent.inf(), exponent.sup()});
    // 2. nan
    priv_check_nan(lo, hi, "base >= 0");

    // 3. the interval
    const auto [low, high] = priv_real_ends(lo, hi);
    return with(low, high);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
