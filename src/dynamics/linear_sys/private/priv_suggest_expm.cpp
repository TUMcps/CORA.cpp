// priv_suggest_expm - an approximate matrix exponential on the host, for suggestions only
//
// The lean backend has no expm. Where a value of e^M only proposes (the witnesses of a
// falsification, which the proven pass checks, and the distances that choose the error bounds of
// the zonotope verification), this one is taken: the Taylor series of order 16 at M / 2^s with
// ||M / 2^s|| <= 1/2, squared s times.
//
// Syntax:
//           std::vector<double> E = priv_suggest_expm(M, n);
//
// Inputs:
//           M - matrix (n, n), row-major
//           n - its number of rows
//
// Outputs:
//           E - approximation of e^M, row-major; NaN entries if M is not finite
//
// See also: priv_verify_ra_zonotope.cpp

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/linearSys/suggest_expm

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_suggest_expm.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kOrder = 16; // terms of the series: 0.5^17 / 17! is below the rounding

/// The function a test set (none: the series).
std::function<std::vector<double>(const std::vector<double> &, int64_t)> g_expm;

/// The product of two row-major (n, n) matrices.
std::vector<double> aux_mul(const std::vector<double> &a, const std::vector<double> &b,
                            std::size_t n) {
    std::vector<double> out(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = 0; k < n; ++k) {
            const double x = a[i * n + k];
            for (std::size_t j = 0; x != 0 && j < n; ++j) {
                out[i * n + j] += x * b[k * n + j];
            }
        }
    }
    return out;
}

/// The infinity norm of the row-major (n, n) matrix M, NaN if an entry is.
double aux_norm(const std::vector<double> &M, std::size_t n) {
    double norm = 0;
    for (std::size_t i = 0; i < n; ++i) {
        double row = 0;
        for (std::size_t j = 0; j < n; ++j) {
            row += std::abs(M[i * n + j]);
        }
        norm = row > norm || std::isnan(row) ? row : norm;
    }
    return norm;
}

/// The series of e^B up to kOrder by Horner's rule: E = I + B E / k from the last order down.
std::vector<double> aux_series(const std::vector<double> &B, std::size_t n) {
    std::vector<double> E(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        E[i * n + i] = 1.0;
    }
    for (int k = kOrder; k >= 1; --k) {
        E = aux_mul(B, E, n);
        for (double &v : E) {
            v /= k;
        }
        for (std::size_t i = 0; i < n; ++i) {
            E[i * n + i] += 1.0;
        }
    }
    return E;
}

/// e^M for finite M: the series at M / 2^s with norm / 2^s <= 1/2, squared s times.
std::vector<double> aux_scaled_series(const std::vector<double> &M, double norm, std::size_t n) {
    int exponent = 0;
    std::frexp(norm, &exponent); // norm < 2^exponent
    const int s = std::max(0, exponent + 1);
    std::vector<double> B(M);
    for (double &v : B) {
        v = std::ldexp(v, -s);
    }
    std::vector<double> E = aux_series(B, n);
    for (int i = 0; i < s; ++i) {
        E = aux_mul(E, E, n);
    }
    return E;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<double> priv_suggest_expm(const std::vector<double> &M, int64_t n) {
    // 1. a function that a test set
    if (g_expm) {
        return g_expm(M, n);
    }
    // 2. the infinity norm of M
    const auto N = std::size_t(n);
    const double norm = aux_norm(M, N);
    // 3. a matrix that is not finite has no exponential
    if (!std::isfinite(norm)) {
        return std::vector<double>(N * N, std::numeric_limits<double>::quiet_NaN());
    }
    // 4. the series of the halved matrix, squared back
    return aux_scaled_series(M, norm, N);
}

void priv_suggest_expm_set(
    std::function<std::vector<double>(const std::vector<double> &, int64_t)> expm) {
    // 1. the exponential of the suggestions from now on
    g_expm = std::move(expm);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
