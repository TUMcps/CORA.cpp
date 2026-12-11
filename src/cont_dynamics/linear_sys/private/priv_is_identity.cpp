// priv_is_identity - whether a matrix is the identity
//
// Syntax:
//           bool res = priv_is_identity(M);
//
// Inputs:
//           M - matrix (n, n)
//
// Outputs:
//           res - whether M is square and every entry equals the identity's
//
// See also: is_canonical_form, nonlinear_sys

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA writes all(M == eye(n),'all').

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <vector>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

bool priv_is_identity(const Tensor &M) {
    // 1. the shape of M
    const std::vector<int64_t> s = M.shape();
    // 2. M is square and equals the identity in every entry
    return s.size() == 2 && s[0] == s[1] && M.equal(M.eye_like()).min().item() != 0;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
