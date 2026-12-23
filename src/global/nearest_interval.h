// nearest_interval - CORALean interval operations of one coordinate, rounded to nearest
//
// The interval [lo, hi] of doubles with the operations that the ports of CORALean proven steps
// run at nearest: a minimum and a maximum that keep a NaN, the sum, difference, product, quotient
// by the reciprocal, negation, intersection and integer power, each in CORALean order of
// operations (Range and ScalarInterval round or order otherwise).
//
// Syntax:
//           Iv c = priv_times(a, priv_rdivide(b, d));
//
// Inputs:
//           a - the dividend
//           b - the minuend
//           d - the subtrahend
//
// Outputs:
//           c - an interval
//
// See also: global/expr/private/priv_dyn_expr.h, global/scalar_interval.h

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORALean Interval of dimension 1 at nearest
// CORALean: ContSet/Interval/Float/Operations/Basic.lean
// CORA.cpp: coracpp/expr/enclose

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora {

/// The interval [lo, hi] of one coordinate, as a CORALean Interval of dimension 1.
struct Iv {
    double lo = 0, hi = 0;
};

/// The point interval [v, v].
inline Iv priv_point(double v) { return {v, v}; }

/// CORALean maximum: the sum, so a NaN, where the two do not compare.
double priv_max(double a, double b);
/// CORALean minimum: the sum, so a NaN, where the two do not compare.
double priv_min(double a, double b);

/// The sum [a.lo + b.lo, a.hi + b.hi].
Iv priv_plus(const Iv &a, const Iv &b);
/// The difference [a.lo - b.hi, a.hi - b.lo].
Iv priv_minus(const Iv &a, const Iv &b);
/// The product: the least and the greatest of the four products.
Iv priv_times(const Iv &a, const Iv &b);
/// The quotient: a times the reciprocal of b.
Iv priv_rdivide(const Iv &a, const Iv &b);
/// The negation [-a.hi, -a.lo].
Iv priv_neg(const Iv &a);
/// The intersection, empty where the lower end lies above the upper one.
Iv priv_meet(const Iv &a, const Iv &b);
/// The power a^k, k >= 0, by repeated multiplication of the bounds.
Iv priv_int_power(const Iv &a, int k);
/// x^k by repeated multiplication from one.
double priv_repeated(double x, int k);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
