// priv_verify_over_input - the outer solution of an input set over one step, for the second loop
//
// The terms T_j = A^j GU dt^(j+1) / (j+1)! side by side, up to a term as small as the rounding of
// their sum, and a box for all later ones. MATLAB CORA has no such box: a small term can be
// followed by large ones where A GU cancels. In the balanced scales s the later terms are bounded
// by |S^-1 T| (q + q^2 + ...) = |S^-1 T| q / (1 - q) with q = |S^-1 A S| dt / (j + 2), so the
// series runs on until q <= 1/2. The rounding errors of the terms are not enclosed.
//
// Syntax:
//           P = priv_verify_over_input(A, GU, scales, time_step);
//
// Inputs:
//           A - (n, n) system matrix
//           GU - (n, m) generators of the input set, as columns
//           scales - n positive scales that balance A
//           time_step - step size
//
// Outputs:
//           P - (n, m k) or (n, m k + n) generators as columns; none after kMaxTerms terms
//
// See also: priv_verify_ra_support_function
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using reachability
//        analysis with support functions", HSCC 2023.

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_verifyRA_supportFunc.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_verify_over_input.h"

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/linear_sys/private/priv_verify_exp_ball.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kMaxTerms = 75;

/// The sum of the absolute values of each row.
std::vector<double> aux_row_sums(const Tensor &T) { return T.abs().sum(-1, true).data(); }

/// Whether every entry of the term is as small as the rounding of the sum so far, which it joins.
bool aux_negligible(const std::vector<double> &term, std::vector<double> &sum) {
    bool small = true;
    for (std::size_t i = 0; i < sum.size(); ++i) {
        small = small && term[i] <= machine_eps() * sum[i];
        sum[i] += term[i];
    }
    return small;
}

/// The box s_i |S^-1 T| q / (1 - q) of the terms after T, whose row sums are given, as generators.
Tensor aux_rest(const Tensor &A, const std::vector<double> &row_sums,
                const std::vector<double> &scales, double q) {
    const auto n = static_cast<int64_t>(scales.size());
    double norm = 0;
    for (std::size_t i = 0; i < scales.size(); ++i) {
        norm = std::max(norm, row_sums[i] / scales[i]);
    }
    std::vector<double> box(scales.size() * scales.size(), 0.0);
    for (std::size_t i = 0; i < scales.size(); ++i) {
        box[i * scales.size() + i] = scales[i] * norm * (q / (1 - q));
    }
    return Tensor::like(A, box, {n, n});
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<Tensor> priv_verify_over_input(const Tensor &A, const Tensor &GU,
                                             const std::vector<double> &scales, double time_step) {
    // 1. the first term GU dt and the row sums of the terms so far
    std::vector<Tensor> parts{GU * time_step};
    std::vector<double> sum = aux_row_sums(parts[0]);
    const double norm = priv_verify_scaled_norm_up(A.data(), scales, A.shape()[0]) * time_step;
    // 2. the further terms, until one is negligible and the later ones shrink by half
    for (int j = 1; j < kMaxTerms; ++j) {
        parts.push_back(A.matmul(parts.back()) * (time_step / (j + 1)));
        const double q = norm / (j + 2);
        if (aux_negligible(aux_row_sums(parts.back()), sum) && q <= 0.5) {
            parts.push_back(aux_rest(A, aux_row_sums(parts.back()), scales, q));
            return Tensor::concat(parts, -1);
        }
    }
    // 3. none if the terms stay large
    return std::nullopt;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
