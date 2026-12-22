// nearest_interval - CORALean's interval operations of one coordinate, rounded to nearest
//
// See also: nearest_interval.h

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORALean's Interval of dimension 1 at nearest
// CORA.cpp: coracpp/expr/enclose

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/nearest_interval.h"

namespace cora::tensor {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORALean's absolute value: the maximum of a and -a.
double aux_abs(double a) { return priv_max(a, -a); }

} // namespace


// ===========================================  MAIN  =========================================== //

double priv_max(double a, double b) { return a <= b ? b : b < a ? a : a + b; }

double priv_min(double a, double b) { return a <= b ? a : b < a ? b : a + b; }

Iv priv_plus(const Iv &a, const Iv &b) { return {a.lo + b.lo, a.hi + b.hi}; }

Iv priv_minus(const Iv &a, const Iv &b) { return {a.lo - b.hi, a.hi - b.lo}; }

Iv priv_times(const Iv &a, const Iv &b) {
    const double p = a.lo * b.lo, q = a.lo * b.hi, r = a.hi * b.lo, s = a.hi * b.hi;
    return {priv_min(priv_min(p, q), priv_min(r, s)), priv_max(priv_max(p, q), priv_max(r, s))};
}

Iv priv_rdivide(const Iv &a, const Iv &b) {
    const Iv reciprocal = 0 < b.lo ? Iv{1 / b.hi, 1 / b.lo}
                                   : Iv{-(1 / -b.hi), -(1 / -b.lo)};
    return priv_times(a, reciprocal);
}

Iv priv_neg(const Iv &a) { return {-a.hi, -a.lo}; }

Iv priv_meet(const Iv &a, const Iv &b) { return {priv_max(a.lo, b.lo), priv_min(a.hi, b.hi)}; }

double priv_repeated(double x, int k) {
    double p = 1;
    for (int i = 0; i < k; ++i) {
        p *= x;
    }
    return p;
}

Iv priv_int_power(const Iv &a, int k) {
    // the powers of one bound, below and above: odd powers keep the sign
    const bool even = k % 2 == 0;
    const auto below = [&](double x) {
        if (even) {
            return priv_repeated(aux_abs(x), k);
        }
        return 0 <= x ? priv_repeated(x, k) : -priv_repeated(aux_abs(x), k);
    };
    const auto above = [&](double x) {
        if (even) {
            return priv_repeated(aux_abs(x), k);
        }
        if (0 <= x) {
            return priv_repeated(x, k);
        }
        return x <= 0 ? -priv_repeated(aux_abs(x), k) : priv_repeated(aux_abs(x), k);
    };
    // an even power of a range with 0 inside starts at 0
    const bool from_zero = even && k != 0 && !(0 <= a.lo || a.hi <= 0);
    return {from_zero ? 0.0 : priv_min(below(a.lo), below(a.hi)),
            priv_max(above(a.lo), above(a.hi))};
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
