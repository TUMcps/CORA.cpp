// priv_verify_growth - a growth rate with its weight for the verification by supports
//
// The growth bound e^{mu t} of a log norm mu > 0 overstates systems whose states turn, shear or
// swing. For the rate r = max(0, spectral abscissa) + 1 / t_final the Lyapunov equation
// (A - rI)'P + P(A - rI) = -I has a positive definite solution P, in whose norm e^{tA} grows by at
// most e^{rt}. P is only proposed, by the methods of priv_lyapunov_solve one after the other, and
// priv_verify_growth_of_weight checks it.
//
// Syntax:
//           auto g = priv_verify_growth(a, s, n, t_final);
//
// Inputs:
//           a - (n, n) system matrix, row-major
//           s - positive scales of the run
//           n - number of states
//           t_final - time horizon
//
// Outputs:
//           g - the rate, the weight and the factor kappa; empty if no proposal is accepted
//
// See also: priv_verify_energy.h, priv_krylov.h, priv_verify_ra_support_function.cpp

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the rate and the weight that are proposed to the proven check
// CORA.cpp: coracpp/linearSys/verify_energy

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_verify_growth.h"

#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_verify_energy.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The dense weight P as the rows of the check, no index factored apart.
EnergyWeight aux_rows(const std::vector<double> &P, int64_t n) {
    EnergyWeight w{n, EnergyRows(static_cast<std::size_t>(n))};
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            const double v = P[std::size_t(i * n + j)];
            if (v != 0 || i == j) {
                w.P[std::size_t(i)].emplace_back(j, v);
            }
        }
    }
    return w;
}

/// Whether the matrix and the scales are finite and the scales positive.
bool aux_usable(const std::vector<double> &a, const std::vector<double> &s) {
    return std::all_of(a.begin(), a.end(), [](double x) { return std::isfinite(x); }) &&
           std::all_of(s.begin(), s.end(), [](double x) { return 0 < x && std::isfinite(x); });
}

/// The weight of the method at the rate, if e^{rate t_final} is finite and the check accepts it.
std::optional<VerifyGrowth> aux_checked(const SparseMatrix &A, const std::vector<double> &a,
                                        const std::vector<double> &s, double t_final,
                                        LyapunovMethod method, double rate) {
    if (!(rate > 0) || !std::isfinite(std::exp(rate * t_final))) {
        return std::nullopt;
    }
    LyapunovWeight weight = priv_lyapunov_solve(A, method, rate);
    if (weight.P.empty()) {
        return std::nullopt;
    }
    const auto n = static_cast<int64_t>(s.size());
    const std::optional<double> kappa =
        priv_verify_growth_of_weight(a, s, n, rate, aux_rows(weight.P, n));
    if (!kappa || !std::isfinite(*kappa)) {
        return std::nullopt;
    }
    return VerifyGrowth{rate, std::move(weight.P), *kappa};
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS std::optional<VerifyGrowth> priv_verify_growth(const std::vector<double> &a,
                                                                 const std::vector<double> &s,
                                                                 int64_t n, double t_final) {
    // 1. no weight for entries or scales that are not finite, or a scale that is not positive
    if (!aux_usable(a, s)) {
        return std::nullopt;
    }
    // 2. the matrix of the Lyapunov equation, and nothing accepted yet
    const SparseMatrix A = SparseMatrix::from_dense(Tensor::from_data(a, {n, n}));
    std::optional<VerifyGrowth> out;
    // 3. the first accepted weight at the rate above the spectral abscissa, if e^{rate T} is finite
    priv_lyapunov_propose(A, t_final, [&](LyapunovMethod method, double rate) {
        out = aux_checked(A, a, s, t_final, method, rate);
        return out.has_value();
    });
    // 4. the rate, the weight and its factor
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
