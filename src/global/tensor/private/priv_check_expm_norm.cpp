// priv_check_expm_norm - the refusal of a matrix whose exponential has no accurate value
//
// The rounding of scaling and squaring grows with the norm: a diagonal entry 1 of the exponential
// of [[0, 1e18], [0, 0]] comes out as e^{-16}. A diagonal matrix is exact enough.
//
// Syntax:
//           priv_check_expm_norm(A);
//
// Inputs:
//           A - the matrices (..., n, n)
//
// Outputs:
//           -
//
// See also: Tensor::expm

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA calls expm as it is

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_check_expm_norm.h"

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

void priv_check_expm_norm(const Tensor &A) {
    // 1. square matrices; the backend refuses the others
    if (A.ndim() < 2 || A.size(-1) != A.size(-2) || A.numel() == 0) {
        return;
    }
    // 2. the absolute entries
    const Tensor entries = A.detach().abs();
    // 3. a 1-norm up to 2^32 keeps the rounding below 2^-20
    if (entries.sum(-2).max().item() <= 0x1p32) {
        return;
    }
    // 4. beyond it only a diagonal matrix
    if (entries.multiply(1.0 - A.detach().eye_like()).max().item() > 0) {
        CORA_FAIL(Error::reach_set_explosion,
                  "the 1-norm of the matrix is beyond 2^32, where the exponential loses its "
                  "accuracy; for a reachable set take a smaller time_step");
    }
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
