// priv_chi2_quantile - the quantile of the chi-squared distribution
//
// The x with P(k/2, x/2) = p, P the regularized lower incomplete gamma function (its series below
// a + 1, its continued fraction above), found by bisection to the last bit.
//
// Syntax:
//           double q = priv_chi2_quantile(p, k);
//
// Inputs:
//           p - a probability in (0, 1)
//           k - the degrees of freedom, at least 1
//
// Outputs:
//           q - the quantile, a number
//
// See also: priv_gaussian_points

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB's chi2inv, which the gaussian sampling calls

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"
#include "dynamics/dynamics/private/priv_simulate_random.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cora::dynamics::priv {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The series of P(a, x), below a + 1, without its factor.
double aux_series(double a, double x) {
    double term = 1 / a, sum = term;
    for (int n = 1; n < 1000 && std::abs(term) > std::abs(sum) * machine_eps(); ++n) {
        term *= x / (a + n);
        sum += term;
    }
    return sum;
}

/// The continued fraction of Q = 1 - P(a, x), above a + 1, without its factor (modified Lentz).
double aux_fraction(double a, double x) {
    double b = x + 1 - a, c = 1 / numerics::kTiny, d = 1 / b, h = d;
    for (int i = 1; i < 1000; ++i) {
        const double an = -i * (i - a);
        b += 2;
        d = an * d + b;
        d = std::abs(d) < numerics::kTiny ? numerics::kTiny : d;
        c = b + an / c;
        c = std::abs(c) < numerics::kTiny ? numerics::kTiny : c;
        d = 1 / d;
        h *= d * c;
        if (std::abs(d * c - 1) < machine_eps()) {
            break;
        }
    }
    return h;
}

/// The regularized lower incomplete gamma function P(a, x).
double aux_gamma_p(double a, double x) {
    if (x <= 0) {
        return 0;
    }
    const double front = std::exp(-x + a * std::log(x) - std::lgamma(a));
    return x < a + 1 ? aux_series(a, x) * front : 1 - aux_fraction(a, x) * front;
}

/// A bound hi with P(a, hi / 2) >= p: max(1, 2a), doubled until it holds.
double aux_upper_bound(double a, double p) {
    double hi = std::max(1.0, 2 * a);
    while (aux_gamma_p(a, hi / 2) < p) {
        hi *= 2;
    }
    return hi;
}

/// The middle of the last bracket of the bisection of [0, hi] for P(a, x / 2) = p.
double aux_bisect(double a, double p, double hi) {
    double lo = 0;
    for (int i = 0; i < 200 && hi - lo > machine_eps() * hi; ++i) {
        const double mid = (lo + hi) / 2;
        (aux_gamma_p(a, mid / 2) < p ? lo : hi) = mid;
    }
    return (lo + hi) / 2;
}

} // namespace


// ===========================================  MAIN  =========================================== //

double priv_chi2_quantile(double p, int64_t k) {
    // 1. an upper bound of the quantile
    const double a = double(k) / 2;
    const double hi = aux_upper_bound(a, p);
    // 2. bisection of [0, hi] to the last bit
    return aux_bisect(a, p, hi);
}

} // namespace cora::dynamics::priv

// ---------------------------------------  END OF CODE  ---------------------------------------- //
