// priv_taylor_coefficients - the Taylor coefficients of an elementary function over an interval
//
// The coefficients a_k = f^(k)(x)/k!, k = 0..n, for every x in the interval X, each an interval.
// Where the derivatives have a closed form, a_k is the range of that form over X, which is exact:
//
//           sin, cos:    sin(x + k pi/2)/k!, cos(x + k pi/2)/k!     exp:   exp(x)/k!
//           sinh, cosh:  sinh or cosh by the parity of k, over k!   log:   (-1)^(k+1)/(k x^k)
//           sqrt:        C(1/2, k) sqrt(x) / x^k                    1/x:   (-1)^k/x^(k+1)
//           atan:        cos(t)^k sin(k (t + pi/2))/k, t = atan(x)
//
// tan, tanh and asin follow the recurrences of automatic differentiation in Taylor mode: k t_k =
// v_(k-1) with v = 1 +- t^2 for t = tan, tanh, and k a_k = b_(k-1) for asin, with b = 1/w and w =
// sqrt(1 - x^2) as series; acos has the coefficients of asin with the sign changed (k >= 1). The
// recurrences evaluate interval products of one variable, so they enclose with some width to spare.
//
// Syntax:
//           a = priv_taylor_coefficients(f, X, n);
//
// Inputs:
//           f - the function, a TaylorFunction
//           X - the interval of x, inside the domain of f and its derivatives
//           n - the highest order, nonnegative
//
// Outputs:
//           a - the n + 1 intervals of the coefficients, a_0 the range of f over X
//
// Guarantee: outer
//
// See also: priv_compose
//
// References:
//    [1] K. Makino, M. Berz. "Taylor models and other validated functional inclusion methods",
//        International Journal of Pure and Applied Mathematics, 2003.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA writes the derivatives out in each function (sin.m, exp.m, log.m, ...)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "global/scalar_interval.h"
#include "global/trig_peaks.h"
#include "sets/taylm/private/priv_compose.h"

#include <cmath>
#include <cstddef>
#include <functional>
#include <numbers>
#include <optional>
#include <vector>

using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Bounds = cora::detail::ScalarInterval;

/// The k-th derivative of a function of x, an expression.
using Derivative = std::function<Expr(const Expr &, int)>;

/// The interval scaled by a number.
Bounds aux_scale(const Bounds &a, double s) { return cora::detail::times_zero_inf(a, {s, s}); }

/// The product of two intervals.
Bounds aux_mul(const Bounds &a, const Bounds &b) { return cora::detail::times_zero_inf(a, b); }

/// The quotient of two intervals, the divisor without 0.
Bounds aux_div(const Bounds &a, const Bounds &b) {
    if (cora::detail::has_nan(a, b)) {
        return cora::detail::nan_interval();
    }
    return cora::detail::hull_of_corners({a.lo / b.lo, a.lo / b.hi, a.hi / b.lo, a.hi / b.hi});
}

/// The range of the function f of the variable 0 over X.
CORA_FROM_NUMBERS Bounds aux_range(const Expr &f, const Bounds &X) {
    const Range r =
        f.enclose({Range(Tensor::from_data({X.lo}, {1, 1}), Tensor::from_data({X.hi}, {1, 1}))});
    return {r.lo.data()[0], r.hi.data()[0]};
}


// The closed forms and the recurrences ------------------------------------------------------------

/// The coefficients of the closed form g(x, k)/k!, g(x, k) the k-th derivative as an expression.
std::vector<Bounds> aux_closed(const Bounds &X, int n, const Derivative &g) {
    std::vector<Bounds> a;
    double factorial = 1.0;
    for (int k = 0; k <= n; ++k) {
        factorial *= k > 0 ? double(k) : 1.0;
        a.push_back(aux_scale(aux_range(g(Expr::var(0), k), X), 1.0 / factorial));
    }
    return a;
}


// Powers and roots --------------------------------------------------------------------------------

/// The range of x^n over X with the powers of the Taylor models.
CORA_FROM_NUMBERS Bounds aux_int_power(const Bounds &X, int n) {
    const Range r = cora::detail::power_by_squares(
        Range(Tensor::from_data({X.lo}, {1, 1}), Tensor::from_data({X.hi}, {1, 1})), n);
    return {r.lo.data()[0], r.hi.data()[0]};
}

/// The root of 1 - x^2 over X, the roots of the two ends.
CORA_FROM_NUMBERS Bounds aux_root(const Bounds &X) {
    const Bounds g = aux_range(1.0 - pow(Expr::var(0), 2), X);
    const Range r = cora::detail::root_of_ends(
        Range(Tensor::from_data({g.lo}, {1, 1}), Tensor::from_data({g.hi}, {1, 1})));
    return {r.lo.data()[0], r.hi.data()[0]};
}


// Sine and cosine ---------------------------------------------------------------------------------

/// The range of sin, or of cos, of the argument g of the variable 0 over X.
CORA_FROM_NUMBERS Bounds aux_peaks(const Expr &g, const Bounds &X, bool cosine) {
    const Bounds a = aux_range(g, X);
    const Range r = cora::detail::trig_over_peaks(
        Range(Tensor::from_data({a.lo}, {1, 1}), Tensor::from_data({a.hi}, {1, 1})), cosine);
    return {r.lo.data()[0], r.hi.data()[0]};
}

/// The coefficients of sin or cos: the function of x + k pi/2 over k!.
std::vector<Bounds> aux_sin_cos(const Bounds &X, int n, bool cosine) {
    std::vector<Bounds> a;
    double factorial = 1.0;
    for (int k = 0; k <= n; ++k) {
        factorial *= k > 0 ? double(k) : 1.0;
        const Expr shifted = Expr::var(0) + double(k) * std::numbers::pi / 2;
        a.push_back(aux_scale(aux_peaks(shifted, X, cosine), 1.0 / factorial));
    }
    return a;
}

/// The coefficients of tan (sign 1) or tanh (sign -1): k t_k = v_(k-1), v = 1 + sign t^2.
std::vector<Bounds> aux_tan(const Bounds &X, int n, double sign) {
    std::vector<Bounds> t = {aux_range(sign > 0 ? tan(Expr::var(0)) : tanh(Expr::var(0)), X)};
    for (int k = 1; k <= n; ++k) {
        // v_(k-1) = [k = 1] + sign sum_j t_j t_(k-1-j), the square of the middle term nonnegative
        const auto m = std::size_t(k - 1);
        Bounds sum = m % 2 == 0 ? cora::detail::square(t[m / 2]) : Bounds{0.0, 0.0};
        for (std::size_t j = 0; 2 * j < m; ++j) {
            sum = sum + aux_scale(aux_mul(t[j], t[m - j]), 2.0);
        }
        const Bounds v = aux_scale(sum, sign) + Bounds{m == 0 ? 1.0 : 0.0, m == 0 ? 1.0 : 0.0};
        t.push_back(aux_scale(v, 1.0 / double(k)));
    }
    return t;
}

/// The coefficients of asin: k a_k = b_(k-1) with b = 1/w, w = sqrt(g), g = 1 - x^2 as series.
std::vector<Bounds> aux_asin(const Bounds &X, int n) {
    const Expr x = Expr::var(0);
    // the series of g = 1 - (x + t)^2: 1 - x^2, -2x, -1
    const std::vector<Bounds> g = {aux_range(1.0 - pow(x, 2), X), aux_scale(X, -2.0), {-1.0, -1.0}};
    std::vector<Bounds> w = {aux_root(X)}, b = {aux_div({1.0, 1.0}, w[0])};
    std::vector<Bounds> a = {aux_range(asin(x), X)};
    for (int k = 1; k <= n; ++k) {
        // w_k = (g_k - sum_{j=1}^{k-1} w_j w_(k-j)) / (2 w_0), then b_(k-1) from w
        const auto m = std::size_t(k);
        Bounds s = m < g.size() ? g[m] : Bounds{0.0, 0.0};
        for (std::size_t j = 1; j < m; ++j) {
            s = s - aux_mul(w[j], w[m - j]);
        }
        w.push_back(aux_div(s, aux_scale(w[0], 2.0)));
        Bounds r = {0.0, 0.0};
        for (std::size_t i = 1; i < m; ++i) {
            r = r + aux_mul(w[i], b[m - 1 - i]);
        }
        if (m > 1) {
            b.push_back(aux_div(-r, w[0]));
        }
        a.push_back(aux_scale(b[m - 1], 1.0 / double(k)));
    }
    return a;
}

/// The coefficients of atan: cos(t)^k sin(k (t + pi/2)) / k for k >= 1, t = atan(x).
std::vector<Bounds> aux_atan(const Bounds &X, int n) {
    const Bounds t = aux_range(atan(Expr::var(0)), X);
    std::vector<Bounds> a = {t};
    for (int k = 1; k <= n; ++k) {
        const Bounds c = aux_int_power(aux_peaks(Expr::var(0), t, true), k);
        const Bounds s = aux_peaks(double(k) * (Expr::var(0) + std::numbers::pi / 2), t, false);
        a.push_back(aux_scale(aux_mul(c, s), 1.0 / double(k)));
    }
    return a;
}

/// The coefficients of x^p, p = -1: the inverse (first = 0) and, from k = 1 on, the logarithm
/// (first = 1): p (p - 1) ... (p - j + 1) x^(p - j) / k! with j = k - first.
std::vector<Bounds> aux_reciprocal(const Bounds &X, int n, int first) {
    std::vector<Bounds> a;
    double factorial = 1.0;
    for (int k = 0; k <= n; ++k) {
        factorial *= k > 0 ? double(k) : 1.0;
        if (k < first) {
            a.push_back(aux_scale(aux_range(log(Expr::var(0)), X), 1.0 / factorial));
            continue;
        }
        double c = 1.0;
        for (int i = 0; i < k - first; ++i) {
            c *= -1.0 - double(i);
        }
        const Bounds power = aux_int_power(X, -1 - (k - first));
        a.push_back(aux_scale(aux_scale(power, c), 1.0 / factorial));
    }
    return a;
}

/// The coefficients of sqrt: the k-th derivative (1/2)(1/2 - 1)... sqrt(x) / x^k over k!, with x^k
/// as the repeated product (((x x) x) ...): only correctly rounded operations. The function
/// sqrt(x) / x^k is increasing for k = 0, decreasing for k >= 1, so its range is at the bounds.
std::vector<Bounds> aux_sqrt(const Bounds &X, int n) {
    // 1. the base of the power is positive (nonnegative for k = 0)
    if (!(X.lo > 0 || (X.lo >= 0 && n == 0))) {
        CORA_FAIL(Error::out_of_domain,
                  "the square root takes a Taylor expansion over an interval that is not positive");
    }
    std::vector<Bounds> a;
    double c = 1.0, factorial = 1.0, xk_lo = 1.0, xk_hi = 1.0;
    for (int k = 0; k <= n; ++k) {
        // 2. the factor C(1/2, k) k!, the k-th power of the bounds
        if (k > 0) {
            c *= 0.5 - double(k - 1);
            factorial *= double(k);
            xk_lo *= X.lo;
            xk_hi *= X.hi;
        }
        // 3. the range of sqrt(x) / x^k over X
        const Bounds range = k == 0 ? Bounds{std::sqrt(X.lo), std::sqrt(X.hi)}
                                    : Bounds{std::sqrt(X.hi) / xk_hi, std::sqrt(X.lo) / xk_lo};
        // 4. scaled by the factor, then by 1 / k!
        a.push_back(aux_scale(aux_scale(range, c), 1.0 / factorial));
    }
    return a;
}

/// The coefficients of acos: those of asin with the sign changed, the range of acos first.
std::vector<Bounds> aux_acos(const Bounds &X, int n) {
    std::vector<Bounds> a = aux_asin(X, n);
    for (Bounds &ak : a) {
        ak = -ak;
    }
    a[0] = aux_range(acos(Expr::var(0)), X);
    return a;
}


// The choice of the function ----------------------------------------------------------------------

/// The k-th derivative of f(x) as an expression, where it has a closed form.
std::optional<Derivative> aux_derivative(TaylorFunction f) {
    switch (f) {
    case TaylorFunction::exp:
        return [](const Expr &x, int) { return exp(x); };
    case TaylorFunction::sinh:
        return [](const Expr &x, int k) { return k % 2 == 0 ? sinh(x) : cosh(x); };
    case TaylorFunction::cosh:
        return [](const Expr &x, int k) { return k % 2 == 0 ? cosh(x) : sinh(x); };
    default:
        return std::nullopt;
    }
}

/// The coefficients of sin, cos and the functions without a closed form of their derivatives.
std::vector<Bounds> aux_recurrence(TaylorFunction f, const Bounds &X, int n) {
    // the logarithm and the inverse by powers, the others by their series
    switch (f) {
    case TaylorFunction::log:
        return aux_reciprocal(X, n, 1);
    case TaylorFunction::inverse:
        return aux_reciprocal(X, n, 0);
    case TaylorFunction::sin:
        return aux_sin_cos(X, n, false);
    case TaylorFunction::cos:
        return aux_sin_cos(X, n, true);
    case TaylorFunction::tan:
        return aux_tan(X, n, 1.0);
    case TaylorFunction::tanh:
        return aux_tan(X, n, -1.0);
    // the inverse functions and the square root
    case TaylorFunction::atan:
        return aux_atan(X, n);
    case TaylorFunction::sqrt:
        return aux_sqrt(X, n);
    case TaylorFunction::asin:
        return aux_asin(X, n);
    case TaylorFunction::acos:
        return aux_acos(X, n);
    default:
        CORA_FAIL(Error::report_to_dev, "a function without Taylor coefficients");
    }
}


} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Bounds> priv_taylor_coefficients(TaylorFunction f, const Bounds &X, int n) {
    // 1. the closed form of the derivatives, if the function has one
    const std::optional<Derivative> form = aux_derivative(f);
    // 2. the ranges of the closed form
    if (form) {
        return aux_closed(X, n, *form);
    }
    // 3. else the recurrences
    return aux_recurrence(f, X, n);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
