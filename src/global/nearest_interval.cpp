// nearest_interval - CORALean interval operations of one coordinate, rounded to nearest
//
// See also: nearest_interval.h

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORALean Interval of dimension 1 at nearest
// CORA.cpp: coracpp/expr/enclose

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/nearest_interval.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORALean absolute value: the maximum of a and -a.
double aux_abs(double a) { return priv_max(a, -a); }

/// A lower value of x^k: an odd power keeps the sign of x.
double aux_below(double x, int k) {
    if (k % 2 == 0) {
        return priv_repeated(aux_abs(x), k);
    }
    return 0 <= x ? priv_repeated(x, k) : -priv_repeated(aux_abs(x), k);
}

/// An upper value of x^k, the magnitude's power where x does not compare with 0.
double aux_above(double x, int k) {
    if (k % 2 == 0 || !(0 <= x || x <= 0)) {
        return priv_repeated(aux_abs(x), k);
    }
    return 0 <= x ? priv_repeated(x, k) : -priv_repeated(aux_abs(x), k);
}

} // namespace


// ===========================================  MAIN  =========================================== //

double priv_max(double a, double b) { return a <= b ? b : b < a ? a : a + b; }

double priv_min(double a, double b) { return a <= b ? a : b < a ? b : a + b; }

Iv priv_plus(const Iv &a, const Iv &b) { return {a.lo + b.lo, a.hi + b.hi}; }

Iv priv_minus(const Iv &a, const Iv &b) { return {a.lo - b.hi, a.hi - b.lo}; }

Iv priv_times(const Iv &a, const Iv &b) {
    // 1. the four products of the ends
    const double p = a.lo * b.lo, q = a.lo * b.hi, r = a.hi * b.lo, s = a.hi * b.hi;
    // 2. the least and the greatest of them
    return {priv_min(priv_min(p, q), priv_min(r, s)), priv_max(priv_max(p, q), priv_max(r, s))};
}

Iv priv_rdivide(const Iv &a, const Iv &b) {
    // 1. the reciprocal of b, by its sign
    const Iv reciprocal = 0 < b.lo ? Iv{1 / b.hi, 1 / b.lo} : Iv{-(1 / -b.hi), -(1 / -b.lo)};
    // 2. a times the reciprocal
    return priv_times(a, reciprocal);
}

Iv priv_neg(const Iv &a) { return {-a.hi, -a.lo}; }

Iv priv_meet(const Iv &a, const Iv &b) { return {priv_max(a.lo, b.lo), priv_min(a.hi, b.hi)}; }

double priv_repeated(double x, int k) {
    // 1. k factors x, multiplied from one
    double p = 1;
    // 2. one multiplication per step
    for (int i = 0; i < k; ++i) {
        p *= x;
    }
    // 3. the power
    return p;
}

Iv priv_int_power(const Iv &a, int k) {
    // 1. an even power of a range with 0 inside starts at 0
    const bool from_zero = k % 2 == 0 && k != 0 && !(0 <= a.lo || a.hi <= 0);
    // 2. the powers of the two bounds, below and above
    return {from_zero ? 0.0 : priv_min(aux_below(a.lo, k), aux_below(a.hi, k)),
            priv_max(aux_above(a.lo, k), aux_above(a.hi, k))};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
