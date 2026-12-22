// is_full_dim - whether an ellipsoid has a nonempty interior
//
// Where the answers are checked (on the lean backend, or LinProgCheckScope("on")) true is
// a proof: Q is exactly symmetric and its approximate
// Cholesky factor shows it positive definite; the tolerance plays no role, and false refutes
// nothing. Elsewhere Q has rank n, where singular values up to tol times the largest count as zero.
// The empty ellipsoid is not full-dimensional. For a batch the answer is true if every member is.
//
// Syntax:
//           res = E.is_full_dim();
//           res = E.is_full_dim(tol);
//
// Inputs:
//           E - ellipsoid of dimension n
//           tol - unchecked only: relative size below which a singular value of Q is zero;
//             optional, default: the tolerance of E
//
// Outputs:
//           res - true if the ellipsoid has an interior
//
// See also: is_bounded, generators

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@ellipsoid/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/cont_set/private/priv_certificates.h"
#include "sets/ellipsoid/private/priv.h"

#include <cstdint>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::is_full_dim are wrong.
void aux_check_inputs(const Tol &tol, const Tensor &Q) { check_tol(tol, Q.dtype()); }

} // namespace


// ===========================================  MAIN  =========================================== //

bool Ellipsoid::is_full_dim(Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol, Q_);
    }

    // 1. not checked: the numerical rank
    if (!linprog_checked()) {
        return priv_is_full_dim_tolerance(*this, tol ? resolve_tol(tol, Q_.dtype()) : tol_);
    }
    // 2. empty: no
    if (priv_is_empty(*this)) {
        return false;
    }
    // 3. checked: every member by the Cholesky certificate
    const int64_t n = dim(), members = n == 0 ? 0 : Q_.numel() / (n * n);
    const Tensor Q = Q_.reshape({members, n, n});
    // 4. a member without a proof says no
    for (int64_t i = 0; i < members; ++i) {
        if (!priv_ellipsoid_full_dim_certificate(Q.slice(0, i, i + 1).reshape({n, n}))) {
            return false;
        }
    }
    // 5. every member is proved
    return true;
}

bool Ellipsoid::is_full_dim_impl(Tol tol) const { return is_full_dim(tol); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
