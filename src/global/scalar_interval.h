// scalar_interval - one closed interval of doubles on the host, for the scalar interval arithmetics
//
// The level-set contractor and quadratic evaluation and the Taylor model remainder compute with
// single intervals of numbers, where an Interval of tensors would cost a tensor per operation.
// They share this type. The corner products come in the two conventions the callers need: times
// takes IEEE products (0 * Inf is NaN), times_zero_inf takes a corner 0 * Inf as 0; a NaN operand
// of either gives NaN. A hull keeps the first of equal corners and a NaN in the first corner, as
// std::min and std::max do.
// All of them round to nearest; the directed operations are in directed_rounding.h.
//
// Syntax:
//           ScalarInterval a{lo, hi};
//           ScalarInterval s = a + b;
//           ScalarInterval d = a - b;
//           ScalarInterval n = -a;
//           ScalarInterval p = times(a, b);
//           ScalarInterval q = times_zero_inf(a, b);
//           ScalarInterval r = power(a, e);
//
// See also: directed_rounding.h, cora/sets/interval/interval.h (the Interval of tensors)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       17-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA computes these with its interval class; here a host type serves the callers
// CORA.cpp: coracpp/global/scalar_interval

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

namespace cora::detail {

/// The interval [lo, hi] of doubles; empty if lo > hi.
struct ScalarInterval {
    double lo = 0, hi = 0;

    bool empty() const { return lo > hi; }
    bool has_zero() const { return lo <= 0 && hi >= 0; }
    double center() const { return 0.5 * (lo + hi); }
    double rad() const { return 0.5 * (hi - lo); }

    /// The whole line (-Inf, Inf).
    static ScalarInterval whole() {
        constexpr double kInf = std::numeric_limits<double>::infinity();
        return {-kInf, kInf};
    }
};


// Operations --------------------------------------------------------------------------------------

inline ScalarInterval operator+(const ScalarInterval &a, const ScalarInterval &b) {
    return {a.lo + b.lo, a.hi + b.hi};
}
inline ScalarInterval operator-(const ScalarInterval &a, const ScalarInterval &b) {
    return {a.lo - b.hi, a.hi - b.lo};
}
inline ScalarInterval operator-(const ScalarInterval &a) { return {-a.hi, -a.lo}; }

/// The intersection of two intervals (empty if they do not meet).
inline ScalarInterval meet(const ScalarInterval &a, const ScalarInterval &b) {
    return {std::max(a.lo, b.lo), std::min(a.hi, b.hi)};
}

/// The hull of the four corners, in the order (lo lo, lo hi, hi lo, hi hi).
inline ScalarInterval hull_of_corners(const std::array<double, 4> &v) {
    double lo = v[0], hi = v[0];
    for (std::size_t i = 1; i < v.size(); ++i) {
        lo = std::min(lo, v[i]);
        hi = std::max(hi, v[i]);
    }
    return {lo, hi};
}

/// Whether an end of a or b is NaN: the hull of the corners would drop it.
inline bool has_nan(const ScalarInterval &a, const ScalarInterval &b) {
    return std::isnan(a.lo) || std::isnan(a.hi) || std::isnan(b.lo) || std::isnan(b.hi);
}

/// The interval of NaN: what a product of a NaN operand is.
inline ScalarInterval nan_interval() {
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    return {kNaN, kNaN};
}

/// The product with IEEE corner products: 0 * Inf is NaN. A NaN operand gives NaN.
inline ScalarInterval times(const ScalarInterval &a, const ScalarInterval &b) {
    if (has_nan(a, b)) {
        return nan_interval();
    }
    return hull_of_corners({a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi});
}

/// The product with a corner 0 * Inf taken as 0 (an exact 0 factor), as the matrix product of
/// intervals does.
inline ScalarInterval times_zero_inf(const ScalarInterval &a, const ScalarInterval &b) {
    if (has_nan(a, b)) {
        return nan_interval();
    }
    const auto corner = [](double x, double y) { return x == 0.0 || y == 0.0 ? 0.0 : x * y; };
    return hull_of_corners(
        {corner(a.lo, b.lo), corner(a.lo, b.hi), corner(a.hi, b.lo), corner(a.hi, b.hi)});
}

/// The square: nonnegative, 0 at the lower end if the interval holds 0.
inline ScalarInterval square(const ScalarInterval &a) {
    const double lo = a.lo * a.lo, hi = a.hi * a.hi;
    if (a.lo >= 0) {
        return {lo, hi};
    }
    if (a.hi <= 0) {
        return {hi, lo};
    }
    return {0.0, std::max(lo, hi)};
}

/// x^e of an interval for an integer e >= 0; an even power of an interval around 0 starts at 0.
inline ScalarInterval power(const ScalarInterval &x, int e) {
    const double a = std::pow(x.lo, e), b = std::pow(x.hi, e);
    ScalarInterval r = {std::min(a, b), std::max(a, b)};
    if (e % 2 == 0 && e != 0 && x.lo < 0 && x.hi > 0) {
        r.lo = 0;
    }
    return r;
}

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
