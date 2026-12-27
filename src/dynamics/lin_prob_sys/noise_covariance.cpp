// noise_covariance - the covariance that the noise adds over a time
//
//           N(t) = int_0^t e^(A s) C C' e^(A' s) ds
//
// One matrix exponential of the blocks [-A CC'; 0 A'] h [2] gives the integral over a short time h,
// and N(2 h) = N(h) + e^(A h) N(h) e^(A h)' doubles it up to t. No inverse and no eigenvalues of A
// enter, so A may be singular or have eigenvalues of sum 0. For x' = a x + c w it is
// c^2 (e^(2 a t) - 1) / (2 a), and c^2 t for a = 0.
//
// Syntax:
//           Tensor N = sys.noise_covariance(t);
//
// Inputs:
//           sys - a linear system driven by white noise
//           t - the time, finite and not negative
//
// Outputs:
//           N - the covariance (n, n), symmetric and positive semidefinite
//
// See also: reach, simulate
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Safety assessment for stochastic linear systems using
//        enclosing hulls of probability density functions", ECC 2009.
//    [2] C. F. Van Loan. "Computing integrals involving the matrix exponential", IEEE Transactions
//        on Automatic Control 23(3), 1978, pp. 395-404.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/private/priv_inputSolution.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The integral N(h) and the flow e^(A h).
std::pair<Tensor, Tensor> aux_van_loan(const Tensor &A, const Tensor &C, double h) {
    const int64_t n = A.size(0);
    const Tensor At = A.matrix_transpose(), CC = C.matmul(C.matrix_transpose());
    const Tensor top = Tensor::concat({A * -1.0, CC}, 1);
    const Tensor bottom = Tensor::concat({At.zeros_like(), At}, 1);
    // the exponential is [. G; 0 F] with F = e^(A' h) and N = F' G
    const Tensor E = (Tensor::concat({top, bottom}, 0) * h).expm();
    const Tensor right = E.slice(1, n, 2 * n);
    const Tensor flow = right.slice(0, n, 2 * n).matrix_transpose();
    return {flow.matmul(right.slice(0, 0, n)), flow};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinProbSys::noise_covariance are wrong.
void aux_check_inputs(double t) {
    if (!(std::isfinite(t) && t >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "the time must be finite and not negative, got " + std::to_string(t));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor LinProbSys::noise_covariance(double t) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(t);
    }

    // 1. a time h = t / 2^k with ||A h|| <= 1
    const double norm = A_.abs_sum().max().item() * t;
    const int k = norm > 1 ? int(std::ceil(std::log2(norm))) : 0;
    // 2. the integral and the flow over h
    auto [N, flow] = aux_van_loan(A_, C_, std::ldexp(t, -k));
    // 3. both doubled k times
    for (int i = 0; i < k; ++i) {
        N = N + flow.matmul(N).matmul(flow.matrix_transpose());
        flow = flow.matmul(flow);
    }
    // 4. the symmetric part
    return (N + N.matrix_transpose()) * 0.5;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
