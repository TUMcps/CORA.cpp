// is_canonical_form - whether B and C are identity matrices of the size of the state
//
// The system is canonical if B is the n x n identity matrix and C is the n x n identity matrix or
// absent (then y = x). Without B the system has no inputs and is not canonical. The comparison with
// the identity is exact.
//
// Syntax:
//           bool res = sys.is_canonical_form();
//
// Inputs:
//           sys - a linear system
//
// Outputs:
//           res - whether the system is in canonical form
//
// See also: canonical_form

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/isCanonicalForm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/global/settings.h"

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

bool LinearSys::is_canonical_form() const {
    // check inputs
    InputChecks checks;

    // 1. the input matrix is n x n, so the system has as many inputs as states
    if (!B_ || !priv_is_identity(*B_) || B_->shape()[0] != dim()) {
        return false;
    }
    // 2. the output matrix is the identity too
    return !C_ || (priv_is_identity(*C_) && C_->shape()[0] == dim());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
