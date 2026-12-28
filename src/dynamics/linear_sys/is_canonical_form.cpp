// is_canonical_form - whether a system reads x' = A x + u, y = C x + v
//
// The system is canonical if B is the n x n identity matrix, c, D, k and E are absent or zero, and
// F has as many columns as outputs; without B the system has no inputs and is not canonical. The
// output matrix does not matter: canonical_form keeps it, and CORA, which
// asks for C = I too, rejects the system it returns (CORALean LinearSys.canonicalForm_C_ne_one).
// The comparison with the identity is exact.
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
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/isCanonicalForm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/settings.h"
#include "dynamics/dynamics/private/priv_linear_terms.h"
#include "dynamics/linear_sys/private/priv.h"

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

bool LinearSys::is_canonical_form() const {
    // check inputs
    InputChecks checks;

    // 1. the input matrix is n x n, so the system has as many inputs as states
    const bool inputs = B_ && priv_is_identity(*B_) && B_->shape()[0] == dim();
    // 2. no other term of the states or of the outputs, and one noise per output
    return inputs && priv_zero_term(c_) && priv_zero_term(E_) && priv_zero_term(D_) &&
           priv_zero_term(k_) && (!F_ || noise_dim() == output_dim());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
