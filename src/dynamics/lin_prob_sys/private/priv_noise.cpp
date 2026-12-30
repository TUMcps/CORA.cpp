// priv_noise - the covariance and the exponential of a step of a linear probabilistic system
//
// priv_noise encloses N(t) = int_0^t e^(A s) C C' e^(A' s) ds and e^(A t) by interval matrices: one
// exponential of the blocks [-A CC'; 0 A'] h gives both over a short time h, and N(2 h) = N(h) +
// e^(A h) N(h) e^(A h)' doubles them up to t. priv_covariance_above is the middle of an interval
// matrix with the distances of each row to its bounds added on the diagonal: its difference to
// every symmetric matrix between the bounds is positive semidefinite.
//
// Syntax:
//           Noise noise = priv_noise(A, C, t);
//           Tensor S = priv_covariance_above(covariances);
//
// Inputs:
//           A - the system matrix (n, n)
//           C - the noise matrix (n, k)
//           t - the time, finite and not negative
//           covariances - bounds of covariances, an interval matrix (n, n)
//
// Outputs:
//           noise - the bounds of N(t) and of e^(A t)
//           S - the matrix above the covariances (n, n), symmetric
//
// See also: LinProbSys::noise_covariance
//
// References:
//    [1] C. F. Van Loan. "Computing integrals involving the matrix exponential", IEEE Transactions
//        on Automatic Control 23(3), 1978, pp. 395-404.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/private/priv_inputSolution.m
// CORALean: ContDynamics/LinProbSys/Operations/NoiseCovarianceFloat.lean
// CORALean: ContSet/Interval/Float/Operations/LoewnerUpper.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "dynamics/lin_prob_sys/private/priv.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The order of the series of the exponential, exact to rounding for a matrix of the norm 1.
constexpr int kNoiseOrder = 20;

/// The box of the blocks [-A CC'; 0 A'].
Interval aux_blocks(const Tensor &A, const Tensor &C) {
    const Tensor At = A.matrix_transpose(), Ct = C.matrix_transpose();
    const Interval CC = Interval::matrix(Ct, Ct).linear_map(C);
    const Tensor bottom = Tensor::concat({At.zeros_like(), At}, 1);
    auto blocks = [&](const Tensor &Q) {
        return Tensor::concat({Tensor::concat({A * -1.0, Q}, 1), bottom}, 0);
    };
    return Interval::matrix(blocks(CC.inf()), blocks(CC.sup()));
}

/// The exponential of M over 2^k; raises if it is not finite. t is the time, for the message.
Interval aux_exponential(const Interval &M, int k, double t) {
    std::optional<Interval> E =
        mat_exp::expm_taylor_horner_scaling(M * std::ldexp(1.0, -k), kNoiseOrder, 0, 0);
    if (!E) {
        CORA_FAIL(Error::not_converged, "the matrices of the system are too large for the noise "
                                        "over the time " +
                                            std::to_string(t));
    }
    return *std::move(E);
}

/// The right blocks (n, n) of the exponential (2 n, 2 n): the upper one G and the lower one F'.
Interval aux_block(const Interval &E, int64_t n, int64_t row) {
    return Interval::matrix(E.inf().slice(1, n, 2 * n).slice(0, row, row + n),
                            E.sup().slice(1, n, 2 * n).slice(0, row, row + n));
}

/// The covariance and the exponential over 2^k times their time.
Noise aux_doubled(Interval N, Interval F, int k) {
    for (int i = 0; i < k; ++i) {
        N = N.plus(F.matmul(N).matmul(F.transpose()));
        F = F.matmul(F);
    }
    return {std::move(N), std::move(F)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Noise priv_noise(const Tensor &A, const Tensor &C, double t) {
    // 1. the blocks over a time h = t / 2^k at which their norm is at most 1
    const Interval M = aux_blocks(A, C) * t;
    const double norm = M.infinity_norm().item();
    const int k = norm > 1 ? int(std::ceil(std::log2(norm))) : 0;
    // 2. their exponential is [. G; 0 F'] with F = e^(A h) and N(h) = F G
    const Interval E = aux_exponential(M, k, t);
    const Interval F = aux_block(E, A.size(0), A.size(0)).transpose();
    // 3. both doubled k times
    return aux_doubled(F.matmul(aux_block(E, A.size(0), 0)), F, k);
}

Tensor priv_covariance_above(const Interval &S) {
    // 1. the centers above the diagonal, on both sides of it
    const Tensor center = S.center();
    const Tensor middle = center.triu() + center.triu(1).matrix_transpose();
    // 2. the distances of each row to its bounds, on the diagonal
    const Interval rows = S.minus(middle).abs();
    const Tensor distance = rows.matmul(middle.ones_like().slice(1, 0, 1)).sup();
    // 3. their sum
    return middle + distance.diag();
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
