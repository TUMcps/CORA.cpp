// priv_directed_enclosure - see priv_directed_enclosure.h
//
// Interval arithmetic over the trees with directed rounding (global/directed_rounding.h): sums,
// products, quotients, integer powers, square roots by Newton steps from above, sine and cosine by
// 40 halvings of the argument and as many doublings, tangent as their quotient, arctangent by
// bisection. The other operations (exp, log, the hyperbolic functions, asin, acos, a real power)
// have no certified enclosure in doubles.
//
// Syntax:
//           std::optional<std::vector<ScalarInterval>> r = priv_directed_enclosure(exprs, z);
//
// Inputs:
//           exprs - the expressions
//           z - the point, one number per variable
//
// Outputs:
//           r - an interval around the exact value of each expression, NaN where an operation is
//             not certified to be defined at the point; empty with an operation without an
//             enclosure
//
// See also: priv_linearize_distance, priv_sampled_distance

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA has no directed rounding
// CORALean: ContDynamics/NonlinearSys/Operations/DynExprEncloseFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/nonlinear_sys/private/priv_directed_enclosure.h"
#include "cora/global/expr.h"
#include "global/directed_rounding.h"
#include "global/scalar_interval.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using cora::detail::add_down;
using cora::detail::add_up;
using cora::detail::div_down;
using cora::detail::mul_down;
using cora::detail::mul_up;
using cora::detail::nan_interval;
using cora::detail::ScalarInterval;
using cora::detail::sub_down;
using cora::detail::sub_up;


// Numbers -----------------------------------------------------------------------------------------

/// The lesser of a and b; NaN if one is.
double aux_min(double a, double b) { return std::isnan(a) || a < b ? a : b; }

/// The greater of a and b; NaN if one is.
double aux_max(double a, double b) { return std::isnan(a) || a > b ? a : b; }

/// Whether a < b with a margin of 2^-64.
bool aux_less(double a, double b) { return add_up(a, 0x1p-64) <= b; }

/// A double at least a / b for b > 0; NaN for another b.
double aux_div_up(double a, double b) { return -div_down(-a, b); }

/// Into [-1, 1].
double aux_clamp(double a) { return aux_max(-1, aux_min(1, a)); }

/// a^k for a >= 0 from below.
double aux_pow_down(double a, int k) {
    double r = 1;
    for (int i = 0; i < k; ++i) {
        r = mul_down(r, a);
    }
    return r;
}

/// a^k for a >= 0 from above.
double aux_pow_up(double a, int k) {
    double r = 1;
    for (int i = 0; i < k; ++i) {
        r = mul_up(r, a);
    }
    return r;
}


// Arithmetic --------------------------------------------------------------------------------------

/// The product of two intervals: the least and the greatest of the four corners.
ScalarInterval aux_times(const ScalarInterval &a, const ScalarInterval &b) {
    return {aux_min(aux_min(mul_down(a.lo, b.lo), mul_down(a.lo, b.hi)),
                    aux_min(mul_down(a.hi, b.lo), mul_down(a.hi, b.hi))),
            aux_max(aux_max(mul_up(a.lo, b.lo), mul_up(a.lo, b.hi)),
                    aux_max(mul_up(a.hi, b.lo), mul_up(a.hi, b.hi)))};
}

/// a / b by the reciprocal of b; NaN if b holds 0.
ScalarInterval aux_over(const ScalarInterval &a, const ScalarInterval &b) {
    if (aux_less(0, b.lo)) {
        return aux_times(a, {div_down(1, b.hi), aux_div_up(1, b.lo)});
    }
    if (aux_less(b.hi, 0)) {
        return aux_times(a, {-aux_div_up(1, -b.hi), -div_down(1, -b.lo)});
    }
    return nan_interval();
}

/// The k-th power of the number a, k >= 0, from below and from above.
ScalarInterval aux_power_of(double a, int k) {
    if (k % 2 == 0 || a >= 0) {
        return {aux_pow_down(std::abs(a), k), aux_pow_up(std::abs(a), k)};
    }
    return {-aux_pow_up(-a, k), -aux_pow_down(-a, k)};
}

/// a^k for an integer k.
ScalarInterval aux_power(const ScalarInterval &a, int k) {
    if (k < 0) {
        return aux_over({1, 1}, aux_power(a, -k));
    }
    const ScalarInterval low = aux_power_of(a.lo, k), high = aux_power_of(a.hi, k);
    const bool around = k % 2 == 0 && k != 0 && !(a.lo >= 0) && !(a.hi <= 0);
    return {around ? 0.0 : aux_min(low.lo, high.lo), aux_max(low.hi, high.hi)};
}

/// The square root of a > 0 from above: Newton steps, which stay above it.
double aux_sqrt_up(double a) {
    double s = 0.5 * add_up(a, 1);
    for (int i = 0; i < kDirectedPrecision && aux_less(0, s); ++i) {
        s = aux_min(s, 0.5 * add_up(s, aux_div_up(a, s)));
    }
    return s;
}

/// The square root; NaN unless a > 0.
ScalarInterval aux_sqrt(const ScalarInterval &a) {
    if (!aux_less(0, a.lo)) {
        return nan_interval();
    }
    const double s = aux_sqrt_up(a.lo);
    return {aux_less(0, s) ? div_down(a.lo, s) : 0.0, aux_sqrt_up(a.hi)};
}


// Sine and cosine ---------------------------------------------------------------------------------

/// The sine and the cosine of one angle.
struct SinCos {
    ScalarInterval s, c;
};

/// sin t for 0 <= t <= 1: t - t^3 / 6 with t^5 / 64 on both sides.
ScalarInterval aux_sin_seed(double t) {
    const double t2 = aux_max(0, mul_down(t, t));
    double low = aux_max(0, mul_down(t2, t)), high = mul_up(mul_up(t, t), t);
    for (const int k : {1, 2, 3}) {
        low = div_down(low, k);
        high = aux_div_up(high, k);
    }
    const double e = aux_pow_up(t, 5) * 0x1p-6;
    return {sub_down(sub_down(t, high), e), add_up(sub_up(t, low), e)};
}

/// cos t for 0 <= t <= 1: from 1 - t^2 / 2 to 1 - t^2 / 2 + t^4 / 16.
ScalarInterval aux_cos_seed(double t) {
    const double low = aux_max(0, mul_down(t, t)), high = mul_up(t, t);
    return {sub_down(1, 0.5 * high), add_up(sub_up(1, 0.5 * low), aux_pow_up(t, 4) * 0x1p-4)};
}

/// Both at y, [-1, 1] for |y| > 1; the sine is odd.
SinCos aux_seed(double y) {
    const double t = std::abs(y);
    if (!(t <= 1)) {
        return {{-1, 1}, {-1, 1}};
    }
    const ScalarInterval s = aux_sin_seed(t);
    return {y >= 0 ? s : ScalarInterval{-s.hi, -s.lo}, aux_cos_seed(t)};
}

/// From an angle to twice the angle.
SinCos aux_double(const SinCos &a) {
    const ScalarInterval p = aux_times(a.s, a.c);
    ScalarInterval q = aux_times(a.s, a.s), r = aux_times(a.c, a.c);
    q.lo = aux_max(0, q.lo);
    r.lo = aux_max(0, r.lo);
    return {{aux_clamp(add_down(p.lo, p.lo)), aux_clamp(add_up(p.hi, p.hi))},
            {aux_clamp(aux_max(sub_down(1, add_up(q.hi, q.hi)), sub_down(add_down(r.lo, r.lo), 1))),
             aux_clamp(aux_min(sub_up(1, add_down(q.lo, q.lo)), sub_up(add_up(r.hi, r.hi), 1)))}};
}

/// Both at the number a.
SinCos aux_sin_cos(double a) {
    SinCos r = aux_seed(std::ldexp(a, -kDirectedPrecision));
    for (int i = 0; i < kDirectedPrecision; ++i) {
        r = aux_double(r);
    }
    return r;
}

/// The range over [l, u] of a function between lo and hi that solves g'' = -g, from its values L
/// and U at the ends and the signs of its slope there.
ScalarInterval aux_arch(const ScalarInterval &g, const ScalarInterval &L, const ScalarInterval &U,
                        const ScalarInterval &slope_l, const ScalarInterval &slope_u) {
    if (g.lo >= 0) {
        // above 0 it is concave: the slope falls
        if (slope_l.hi <= 0) {
            return {U.lo, L.hi};
        }
        return slope_u.lo >= 0 ? ScalarInterval{L.lo, U.hi}
                               : ScalarInterval{aux_min(L.lo, U.lo), 1};
    }
    if (g.hi <= 0) {
        // below 0 it is convex: the slope rises
        if (slope_l.lo >= 0) {
            return {L.lo, U.hi};
        }
        return slope_u.hi <= 0 ? ScalarInterval{U.lo, L.hi}
                               : ScalarInterval{-1, aux_max(L.hi, U.hi)};
    }
    return {aux_max(-1, g.lo), aux_min(1, g.hi)};
}

/// The range over I of a function with the values L, M, U at the ends and in the middle and the
/// slopes there, r the radius of I.
ScalarInterval aux_trig(double r, const ScalarInterval &L, const ScalarInterval &M,
                        const ScalarInterval &U, const ScalarInterval &slope_l,
                        const ScalarInterval &slope_m, const ScalarInterval &slope_u) {
    // 1. the slope keeps its sign over I
    if (sub_down(slope_m.lo, r) >= 0) {
        return {L.lo, U.hi};
    }
    if (add_up(slope_m.hi, r) <= 0) {
        return {U.lo, L.hi};
    }
    // 2. one arch, or the middle and the radius
    return aux_arch({sub_down(M.lo, r), add_up(M.hi, r)}, L, U, slope_l, slope_u);
}

/// The sine and the cosine over an interval.
SinCos aux_sin_cos(const ScalarInterval &a) {
    const double m = 0.5 * add_up(a.lo, a.hi);
    const double r = aux_max(sub_up(a.hi, m), sub_up(m, a.lo));
    const SinCos l = aux_sin_cos(a.lo), c = aux_sin_cos(m), u = aux_sin_cos(a.hi);
    const auto minus = [](const ScalarInterval &x) { return ScalarInterval{-x.hi, -x.lo}; };
    return {aux_trig(r, l.s, c.s, u.s, l.c, c.c, u.c),
            aux_trig(r, l.c, c.c, u.c, minus(l.s), minus(c.s), minus(u.s))};
}

/// The tangent; NaN unless the cosine is certified to keep its sign.
ScalarInterval aux_tan(const ScalarInterval &a) {
    const SinCos l = aux_sin_cos(a.lo), u = aux_sin_cos(a.hi);
    if (!aux_less(sub_up(a.hi, a.lo), 3.125)) {
        return nan_interval();
    }
    if (aux_less(0, l.c.lo) && aux_less(0, u.c.lo)) {
        return {aux_min(div_down(l.s.lo, l.c.lo), div_down(l.s.lo, l.c.hi)),
                aux_max(aux_div_up(u.s.hi, u.c.lo), aux_div_up(u.s.hi, u.c.hi))};
    }
    if (aux_less(l.c.hi, 0) && aux_less(u.c.hi, 0)) {
        return {aux_min(div_down(-l.s.hi, -l.c.hi), div_down(-l.s.hi, -l.c.lo)),
                aux_max(aux_div_up(-u.s.lo, -u.c.hi), aux_div_up(-u.s.lo, -u.c.lo))};
    }
    return nan_interval();
}


// Arctangent --------------------------------------------------------------------------------------

/// The arctangent of z in [-1, 1] by bisection: tan m against z with the sine and the cosine of m.
ScalarInterval aux_atan_bracket(double z) {
    z = aux_clamp(z);
    ScalarInterval b{-1, 1};
    for (int i = 0; i < kDirectedPrecision; ++i) {
        const double m = aux_clamp(0.5 * add_up(b.lo, b.hi));
        const SinCos t = aux_sin_cos(m);
        if (aux_clamp(t.s.hi) <= aux_min(mul_down(z, t.c.lo), mul_down(z, t.c.hi))) {
            b.lo = m;
        } else if (aux_max(mul_up(z, t.c.lo), mul_up(z, t.c.hi)) <= aux_clamp(t.s.lo)) {
            b.hi = m;
        }
    }
    return b;
}

/// The arctangent of the number y: twice that of y / (1 + sqrt(1 + y^2)).
ScalarInterval aux_atan(double y) {
    const double below = add_down(1, mul_down(y, y));
    const double low = aux_max(1, add_down(1, aux_sqrt({below, below}).lo));
    const double high = add_up(1, aux_sqrt_up(add_up(1, mul_up(y, y))));
    const double z_low = aux_min(div_down(y, low), div_down(y, high));
    const double z_high = aux_max(aux_div_up(y, low), aux_div_up(y, high));
    const double a = aux_atan_bracket(z_low).lo, b = aux_atan_bracket(z_high).hi;
    return {add_down(a, a), add_up(b, b)};
}


// The trees ---------------------------------------------------------------------------------------

/// The enclosures of the nodes of the trees at the point z, a node met before looked up.
struct DirectedEvaluator {
    const std::vector<double> &z;                          ///< the point
    bool covered = true;                                   ///< whether every operation has a rule
    std::unordered_map<const void *, ScalarInterval> memo; ///< the nodes done

    ScalarInterval of(const Expr &e) {
        if (const auto found = memo.find(e.id()); found != memo.end()) {
            return found->second;
        }
        const ScalarInterval r = node(e.view());
        memo.emplace(e.id(), r);
        return r;
    }

    // a leaf or an operation
    ScalarInterval node(const ExprView &v) {
        switch (v.op) {
        case ExprOp::constant:
            return {v.value, v.value};
        case ExprOp::var:
            return {z[std::size_t(v.index)], z[std::size_t(v.index)]};
        case ExprOp::add:
        case ExprOp::sub:
        case ExprOp::mul:
        case ExprOp::div:
            return binary(v.op, of(v.a), of(v.b));
        default:
            return unary(v, of(v.a));
        }
    }

    // the operations of two arguments
    static ScalarInterval binary(ExprOp op, const ScalarInterval &a, const ScalarInterval &b) {
        switch (op) {
        case ExprOp::add:
            return {add_down(a.lo, b.lo), add_up(a.hi, b.hi)};
        case ExprOp::sub:
            return {sub_down(a.lo, b.hi), sub_up(a.hi, b.lo)};
        case ExprOp::mul:
            return aux_times(a, b);
        default:
            return aux_over(a, b);
        }
    }

    // the operations of one argument; another one leaves the trees without an enclosure
    ScalarInterval unary(const ExprView &v, const ScalarInterval &a) {
        switch (v.op) {
        case ExprOp::neg:
            return {-a.hi, -a.lo};
        case ExprOp::pow:
            return aux_power(a, v.index);
        case ExprOp::sin:
            return aux_sin_cos(a).s;
        case ExprOp::cos:
            return aux_sin_cos(a).c;
        case ExprOp::tan:
            return aux_tan(a);
        case ExprOp::atan:
            return {aux_atan(a.lo).lo, aux_atan(a.hi).hi};
        default:
            break;
        }
        if (v.op == ExprOp::rpow && v.value == 0.5) {
            return aux_sqrt(a);
        }
        covered = false;
        return nan_interval();
    }
};

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<std::vector<ScalarInterval>> priv_directed_enclosure(const std::vector<Expr> &exprs,
                                                                   const std::vector<double> &z) {
    // 1. every tree, shared nodes once
    DirectedEvaluator evaluate{z, true, {}};
    std::vector<ScalarInterval> out(exprs.size());
    std::transform(exprs.begin(), exprs.end(), out.begin(),
                   [&](const Expr &e) { return evaluate.of(e); });
    // 2. none with an operation without an enclosure
    return evaluate.covered ? std::optional(std::move(out)) : std::nullopt;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
