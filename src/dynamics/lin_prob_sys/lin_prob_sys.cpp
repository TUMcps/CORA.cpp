// lin_prob_sys - the constructor of a linear system driven by white noise
//
//           x' = A x + B u + C w, w white noise of the covariance I
//
// The noise matrix need not be square: its columns are the independent sources of the noise.
//
// Syntax:
//           LinProbSys sys(A);
//           LinProbSys sys(A, B);
//           LinProbSys sys(A, B, C);
//
// Inputs:
//           A - the system matrix (n, n)
//           B - the input matrix (n, m); optional, default: none, a system without inputs
//           C - the noise matrix (n, q); optional, default: the identity
//
// Outputs:
//           sys - the system
//
// See also: linear_sys, reach
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Safety assessment for stochastic linear systems using
//        enclosing hulls of probability density functions", ECC 2009.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/linProbSys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Whether M is a finite matrix of n rows.
bool aux_is_matrix(const Tensor &M, int64_t n) {
    return M.ndim() == 2 && M.size(0) == n && (M.numel() == 0 || M.isfinite().min().item() == 1);
}

/// Raises if the inputs of LinProbSys::LinProbSys are wrong.
void aux_check_inputs(const Tensor &A, const std::optional<Tensor> &B,
                      const std::optional<Tensor> &C) {
    if (!(A.ndim() == 2 && A.size(0) >= 1 && A.size(1) == A.size(0) &&
          aux_is_matrix(A, A.size(0)))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("A must be a square matrix with finite entries"));
    }
    if ((B && !aux_is_matrix(*B, A.size(0))) || (C && !aux_is_matrix(*C, A.size(0)))) {
        CORA_FAIL(Error::wrong_input_in_constructor, "B and C must be finite matrices of " +
                                                         std::to_string(A.size(0)) +
                                                         " rows, one per state");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinProbSys::LinProbSys(Tensor A, std::optional<Tensor> B, std::optional<Tensor> C)
    : ContDynamics("LinProbSys"), A_(std::move(A)), B_(std::move(B)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A_, B_, C);
    }

    // 1. the noise matrix: given, else the identity
    C_ = C ? *C : A_.eye_like(A_.size(0));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
