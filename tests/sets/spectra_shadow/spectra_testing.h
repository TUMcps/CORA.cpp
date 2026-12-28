// spectra_testing - what the tests of the spectrahedral shadows share
//
// A solution of the matrix inequality shows that a point is in the set; a positive semidefinite
// diagonal multiplier X with <A_j, X> = -g_j'd bounds d'x by d'c + <A_0, X> for all points x.
//
// Syntax:
//           bool inside = test::holds(S, {0.5});
//           Tensor x = test::point(S, {0.5});
//           double bound = test::bound(S, {1.0}, {{0, 1.0}});
//           std::vector<double> beta = test::hull_variables(S1, beta1, S2, beta2, l);
//
// Inputs:
//           S - a spectrahedral shadow of m variables
//
// Outputs:
//           inside - whether the variables given solve its matrix inequality
//           x - the point of the variables
//           bound - the bound of d'x that the diagonal entries of X prove; infinite if they do not
//
// See also: test_spectra_shadow_spectra_shadow

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: helpers of the tests

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>

namespace test {

/// Whether A_0 + sum beta_j A_j is positive semidefinite, up to 1e-9.
inline bool holds(const cora::sets::SpectraShadow &S, const std::vector<double> &beta) {
    cora::Tensor M = S.A().slice(0, 0, 1).squeeze(0);
    for (std::size_t j = 0; j < beta.size(); ++j) {
        const auto k = int64_t(j) + 1;
        M = M + S.A().slice(0, k, k + 1).squeeze(0) * beta[j];
    }
    return int64_t(beta.size()) == S.num_generators() && M.eigh().first.min().item() >= -1e-9;
}

/// The point c + G' beta.
inline cora::Tensor point(const cora::sets::SpectraShadow &S, const std::vector<double> &beta) {
    const cora::Tensor b = cora::Tensor::from_data(beta, {1, int64_t(beta.size())});
    return S.c() + b.matmul(S.generators()).squeeze(0);
}

/// The bound of d'x by the multiplier with the diagonal entries X, all nonnegative.
inline double bound(const cora::sets::SpectraShadow &S, const std::vector<double> &d,
                    const std::map<int64_t, double> &X) {
    const std::vector<double> A = S.A().data(), G = S.generators().data(), c = S.c().data();
    const int64_t k = S.A().size(1), n = S.dim();
    const auto product = [&](int64_t j) {
        double sum = 0;
        for (const auto &[i, x] : X) {
            sum += x * A[std::size_t((j * k + i) * k + i)];
        }
        return sum;
    };
    double value = product(0);
    for (int64_t i = 0; i < n; ++i) {
        value += d[std::size_t(i)] * c[std::size_t(i)];
    }
    // the multiplier must cancel every variable
    for (int64_t j = 0; j < S.num_generators(); ++j) {
        double g = product(j + 1);
        for (int64_t i = 0; i < n; ++i) {
            g += d[std::size_t(i)] * G[std::size_t(j * n + i)];
        }
        if (std::abs(g) > 1e-9) {
            return std::numeric_limits<double>::infinity();
        }
    }
    return value;
}

/// The variables of the point l x1 + (1 - l) x2 in the hull, for the points x1, x2 of beta1, beta2.
inline std::vector<double> hull_variables(const cora::sets::SpectraShadow &S1,
                                          const std::vector<double> &beta1,
                                          const cora::sets::SpectraShadow &S2,
                                          const std::vector<double> &beta2, double l) {
    std::vector<double> beta;
    // the cone of each set: its weight s, s beta, s for the height, and t >= s (|x|^2 + 1)
    const auto cone = [&](const std::vector<double> &own, const std::vector<double> &x, double s) {
        beta.push_back(s);
        double t = 1;
        for (const double b : own) {
            beta.push_back(s * b);
        }
        for (const double xi : x) {
            t += xi * xi;
        }
        beta.push_back(s);
        beta.push_back(s * t);
    };
    const std::vector<double> x1 = point(S1, beta1).data(), x2 = point(S2, beta2).data();
    cone(beta1, x1, l);
    cone(beta2, x2, 1 - l);
    // the point on the plane of height 1, then with its height
    for (std::size_t i = 0; i < x1.size(); ++i) {
        beta.push_back(l * x1[i] + (1 - l) * x2[i]);
    }
    for (std::size_t i = 0; i < x1.size(); ++i) {
        beta.push_back(l * x1[i] + (1 - l) * x2[i]);
    }
    beta.push_back(1);
    return beta;
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
