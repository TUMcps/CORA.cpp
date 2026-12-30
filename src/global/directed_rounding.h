// directed_rounding - sums, differences, products and quotients of doubles rounded down or up
//
// The directed operations give the nearest double below or above the exact result (IEEE). A result
// that is not finite is NaN, which fails every comparison. A file that calls them is compiled
// without fused multiply-adds. widen moves both ends of an interval one double outward.
//
// Syntax:
//           double hi = add_up(x, y);
//           double lo = add_down(x, y);
//           double hi = sub_up(x, y);
//           double lo = sub_down(x, y);
//           double hi = mul_up(x, y);
//           double lo = mul_down(x, y);
//           double lo = div_down(x, y);
//           ScalarInterval w = widen(a);
//
// Inputs:
//           x - the left operand
//           y - the right operand; positive for div_down
//           a - widen moves its lower end down and its upper end up
//
// Outputs:
//           hi - the least double at least the exact result
//           lo - the largest double at most the exact result (div_down: see the function)
//           w - the interval one double wider at both ends
//
// See also: scalar_interval.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA computes these with its interval class; split from scalar_interval.h
// CORALean: Global/Float/DirectedNear.lean
// CORA.cpp: coracpp/global/directed_rounding

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/scalar_interval.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace cora::detail {

/// Widened by one ulp on both sides, against the rounding of a root or a logarithm.
inline ScalarInterval widen(const ScalarInterval &a) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    return {std::nextafter(a.lo, -kInf), std::nextafter(a.hi, kInf)};
}


// Directed rounding -------------------------------------------------------------------------------

/// The next double above a finite r, std::nextafter without the call.
inline double next_up(double r) {
    if (r == 0) {
        return std::numeric_limits<double>::denorm_min();
    }
    const auto bits = std::bit_cast<std::uint64_t>(r);
    return std::bit_cast<double>(r > 0 ? bits + 1 : bits - 1);
}

/// The rounded result r moved to the next double above if the exact one is r + error, error > 0;
/// NaN if either is not finite.
inline double step_up(double r, double error) {
    if (!std::isfinite(r) || !std::isfinite(error)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return error > 0 ? next_up(r) : r;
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
