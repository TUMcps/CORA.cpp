// scalar_interval - one closed interval of doubles on the host, for the scalar interval arithmetics
//
// The level-set contractor and quadratic evaluation and the Taylor model remainder compute with
// single intervals of numbers, where an Interval of tensors would cost a tensor per operation.
// They share this type. The corner products come in the two conventions the callers need: times
// takes IEEE products (0 * Inf is NaN), times_zero_inf takes a corner 0 * Inf as 0; a NaN operand
// of either gives NaN. A hull keeps the first of equal corners and a NaN in the first corner, as
// std::min and std::max do.
// The directed operations give the nearest double below or above the exact result (IEEE). A result
// that is not finite is NaN, which fails every comparison. A file that calls them is compiled
// without fused multiply-adds.
//
// Syntax:
//           ScalarInterval a{lo, hi};
//           ScalarInterval s = a + b;
//           ScalarInterval d = a - b;
//           ScalarInterval n = -a;
//           ScalarInterval p = times(a, b);
//           ScalarInterval q = times_zero_inf(a, b);
//           double hi = add_up(x, y);
//           double lo = mul_down(x, y);
//           double lo = div_down(x, y);
//
// See also: cora/sets/interval/interval.h (the Interval of tensors)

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

/// Widened by one ulp on both sides, against the rounding of a root or a logarithm.
inline ScalarInterval widen(const ScalarInterval &a) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    return {std::nextafter(a.lo, -kInf), std::nextafter(a.hi, kInf)};
}


// Directed rounding -------------------------------------------------------------------------------

/// The rounded result r moved to the next double above if the exact one is r + error, error > 0;
/// NaN if either is not finite.
inline double step_up(double r, double error) {
    if (!std::isfinite(r) || !std::isfinite(error)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return error > 0 ? std::nextafter(r, std::numeric_limits<double>::infinity()) : r;
}

/// The least double that is at least a + b.
inline double add_up(double a, double b) {
    // the error of the rounded sum is a double (Knuth's two-sum)
    const double s = a + b, t = s - a;
    return step_up(s, (a - (s - t)) + (b - t));
}

/// The largest double that is at most a + b.
inline double add_down(double a, double b) { return -add_up(-a, -b); }

/// The least double that is at least a - b.
inline double sub_up(double a, double b) { return add_up(a, -b); }

/// The largest double that is at most a - b.
inline double sub_down(double a, double b) { return -add_up(-a, b); }

/// The least double that is at least a b.
inline double mul_up(double a, double b) {
    const double p = a * b;
    if (!(std::abs(p) < 0x1p-900) || a == 0 || b == 0) {
        return step_up(p, std::fma(a, b, -p));
    }
    // a product that vanishes: the exact one is below the least double
    if (p == 0) {
        return (a > 0) == (b > 0) ? std::numeric_limits<double>::denorm_min() : p;
    }
    // the error can be below the least double: the smaller factor and the product times 2^600
    const bool first = std::abs(a) < std::abs(b);
    const double small_factor = std::ldexp(first ? a : b, 600), other = first ? b : a;
    return step_up(p, std::fma(small_factor, other, -std::ldexp(p, 600)));
}

/// The largest double that is at most a b.
inline double mul_down(double a, double b) { return -mul_up(-a, b); }

/// A double at most a / b for b > 0, the largest such one but for |a| < 2^-900; NaN for another b.
inline double div_down(double a, double b) {
    if (!(b > 0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    // the exact quotient lies below q if q b - a, which is a double, is positive
    const double q = a / b;
    // for a tiny a the residual can vanish: always one double below
    if (a != 0 && std::abs(a) < 0x1p-900 && std::isfinite(b)) {
        return std::nextafter(q, -std::numeric_limits<double>::infinity());
    }
    return -step_up(-q, std::fma(q, b, -a));
}

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
