// priv_inverse - the operand of an operation from its value, at nearest
//
// See also: priv_inverse.h

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       22-December-2026
// Last update:   28-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: specification/syntaxTree.m:backpropagation
// CORALean: Specification/SyntaxTree/Operations/PeriodicFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/level_set/private/priv_inverse.h"
#include "global/expr/private/priv_dyn_expr.h"
#include "global/nearest_interval.h"

#include "global/exact_rational.h"

#include <cmath>
#include <optional>

using cora::Iv;
using cora::tensor::DynNode;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The Newton (here bisection) steps of the roots, CORALean default.
constexpr int kSteps = 60;


// The roots ---------------------------------------------------------------------------------------

/// A lower (upper = false) or upper bound of the k-th root of x >= 0 by bisection of [0, max(1,
/// x)].
double aux_root_bound(double x, int k, bool upper) {
    double lo = 0, hi = priv_max(1.0, x);
    for (int i = 0; i < kSteps; ++i) {
        const double mid = priv_max(0.0, 0.5 * (lo + hi));
        const double power = priv_repeated(mid, k);
        if (upper ? x <= power : !(power <= x)) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return upper ? hi : lo;
}

/// An interval that holds the real k-th root of x, k >= 1.
Iv aux_nthroot(double x, int k) {
    if (0 <= x) {
        return {aux_root_bound(x, k, false), aux_root_bound(x, k, true)};
    }
    if (x <= 0) {
        return {-aux_root_bound(-x, k, true), -aux_root_bound(-x, k, false)};
    }
    const double a = priv_max(x, -x);
    return {-aux_root_bound(a, k, true), aux_root_bound(a, k, true)};
}


// The periodic functions --------------------------------------------------------------------------

/// R shifted by m periods of 2 pi.
Iv aux_shift(const Iv &R, double m) {
    const double two_pi = priv_pi() + priv_pi();
    return priv_plus(R, priv_times({m, m}, {two_pi, two_pi}));
}

/// The number of periods (b - end) / (2 pi), rounded up or down in exact rationals.
double aux_periods(double b, double end, bool up) {
    const ExactRational q = (ExactRational::from_double(b) - ExactRational::from_double(end)) /
                            ExactRational::from_double(priv_pi() + priv_pi());
    const ExactInt k = up ? q.ceil() : q.floor();
    return k.negative() ? -k.nearest_bits() : k.nearest_bits();
}

/// The upper bound below b that a branch R + 2 pi k allows; b where it cannot be counted.
double aux_upper(const Iv &R, double b) {
    if (!std::isfinite(b) || !std::isfinite(R.hi)) {
        return b;
    }
    const double k = aux_periods(b, R.hi, true);
    return b < aux_shift(R, k).lo ? aux_shift(R, k - 1).hi : b;
}

/// The lower bound above a that a branch R + 2 pi k allows; a where it cannot be counted.
double aux_lower(const Iv &R, double a) {
    if (!std::isfinite(a) || !std::isfinite(R.lo)) {
        return a;
    }
    const double k = aux_periods(a, R.lo, false);
    return aux_shift(R, k).hi < a ? aux_shift(R, k + 1).lo : a;
}

/// The part of prev whose points lie in a branch r1 or r2 shifted by whole periods.
Iv aux_periodic(const Iv &r1, const Iv &r2, const Iv &prev) {
    const double hi = priv_min(prev.hi, priv_max(aux_upper(r1, prev.hi), aux_upper(r2, prev.hi)));
    const double lo = priv_max(prev.lo, priv_min(aux_lower(r1, prev.lo), aux_lower(r2, prev.lo)));
    return {lo, hi};
}

} // namespace


// ===========================================  MAIN  =========================================== //

double priv_pi() {
    // 1. both ends 2 acos(0)
    return std::acos(0.0) + std::acos(0.0);
}

Iv priv_signed_roots(double a, double b, const Iv &prev) {
    // 1. the positive ones
    if (0 <= prev.lo) {
        return {priv_min(a, b), priv_max(a, b)};
    }
    // 2. the negative ones
    if (prev.hi <= 0) {
        return {-priv_max(a, b), -priv_min(a, b)};
    }
    // 3. the hull of both
    return {-priv_max(a, b), priv_max(a, b)};
}

std::optional<Iv> priv_inverse_power(int k, const Iv &t, const Iv &prev) {
    // 1. an odd power has one root
    if (k % 2 != 0) {
        return priv_meet(prev, {aux_nthroot(t.lo, k).lo, aux_nthroot(t.hi, k).hi});
    }
    // 2. an even one reaches no negative value
    if (t.hi < 0) {
        return std::nullopt;
    }
    // 3. the roots of either sign that prev allows
    const double a = aux_nthroot(priv_max(t.lo, 0.0), k).lo, b = aux_nthroot(t.hi, k).hi;
    return priv_meet(prev, priv_signed_roots(a, b, prev));
}

std::optional<Iv> priv_inverse_sqrt(const Iv &t, const Iv &prev) {
    // 1. no square root is negative
    if (t.hi < 0) {
        return std::nullopt;
    }
    // 2. the squares
    return priv_meet(prev, priv_int_power({priv_max(t.lo, 0.0), t.hi}, 2));
}

std::optional<Iv> priv_inverse_exp(const Iv &t, const Iv &prev) {
    // 1. no exponential is negative
    const double lo = priv_max(t.lo, 0.0);
    // 2. a negative target
    if (t.hi < 0) {
        return std::nullopt;
    }
    // 3. the logarithm where it is certified
    return priv_meet(prev, {1 <= lo ? std::log(lo) : prev.lo, 0 < t.hi ? std::log(t.hi) : prev.hi});
}

std::optional<Iv> priv_inverse_atan(const Iv &t, const Iv &prev) {
    // 1. no arctangent is below -pi/2
    const double half_pi = 0.5 * priv_pi();
    // 2. a target below the range
    if (t.hi < -half_pi) {
        return std::nullopt;
    }
    // 3. the tangent of the ends inside (-pi/2, pi/2)
    const double lo = -half_pi < t.lo && 0 < std::cos(t.lo) ? std::tan(t.lo) : prev.lo;
    const double hi = t.hi < half_pi && 0 < std::cos(t.hi) ? std::tan(t.hi) : prev.hi;
    return priv_meet(prev, {lo, hi});
}

Iv priv_inverse_periodic(DynNode::Op op, const Iv &t, const Iv &prev) {
    // 1. the branches of the arctangent
    const double pi = priv_pi();
    // 2. the tangent repeats after pi
    if (op == DynNode::Op::tan) {
        const Iv r1 = {std::atan(t.lo), std::atan(t.hi)};
        return aux_periodic(r1, {r1.lo + pi, r1.hi + pi}, prev);
    }
    // 3. the values of sine and cosine
    const Iv cut = priv_meet(t, {-1.0, 1.0});
    // 4. those of the arcsine
    if (op == DynNode::Op::sin) {
        const Iv r1 = {std::asin(cut.lo), std::asin(cut.hi)};
        return aux_periodic(r1, {pi - r1.hi, pi - r1.lo}, prev);
    }
    // 5. those of the arccosine
    const Iv r1 = {std::acos(cut.hi), std::acos(cut.lo)};
    return aux_periodic(r1, priv_neg(r1), prev);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
