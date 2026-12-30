// noise_covariance - the covariance that the noise adds over a time
//
//           N(t) = int_0^t e^(A s) C C' e^(A' s) ds
//
// One matrix exponential of the blocks [-A CC'; 0 A'] h [2] gives the integral over a short time h,
// and N(2 h) = N(h) + e^(A h) N(h) e^(A h)' doubles it up to t. No inverse and no eigenvalues of A
// enter, so A may be singular or have eigenvalues of sum 0. For x' = a x + c w it is
// c^2 (e^(2 a t) - 1) / (2 a), and c^2 t for a = 0. The exponential and the doublings are interval
// matrices, and the result is a matrix above all symmetric ones of the last: the difference to N(t)
// is positive semidefinite and of the size of the rounding errors.
//
// Syntax:
//           Tensor N = sys.noise_covariance(t);
//
// Inputs:
//           sys - a linear system driven by white noise
//           t - the time, finite and not negative
//
// Outputs:
//           N - the covariance (n, n), symmetric, above the exact one by rounding errors
//
// Guarantee: outer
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
// CORALean: ContDynamics/LinProbSys/Operations/NoiseCovarianceFloat.lean
// CORALean: ContSet/Interval/Float/Operations/LoewnerUpper.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/lin_prob_sys/private/priv.h"

#include <cmath>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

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

    // 1. a matrix above the covariances of the box
    return priv_covariance_above(priv_noise(A_, C_, t).covariance);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
