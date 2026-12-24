// is_full_dim - whether an ellipsoid has a nonempty interior
//
// Q has rank n, where singular values up to tol times the largest count as zero. While the answers
// are checked (linprog_checked: by default on the lean backend) a true must in addition be proved:
// Q is exactly symmetric and its approximate Cholesky factor shows it positive definite; a false
// then refutes nothing. The empty ellipsoid is not full-dimensional. For a batch the answer is true
// if every member is.
//
// Syntax:
//           res = E.is_full_dim();
//           res = E.is_full_dim(tol);
//
// Inputs:
//           E - ellipsoid of dimension n
//           tol - relative size below which a singular value of Q is zero;
//             optional, default: the tolerance of E
//
// Outputs:
//           res - true if the ellipsoid has an interior
//
// See also: is_bounded, generators

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   23-December-2026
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


// The proof ---------------------------------------------------------------------------------------

/// Whether the Cholesky certificate proves every member of Q (..., n, n) positive definite.
bool aux_proved(const Tensor &Q, int64_t n) {
    const int64_t members = n == 0 ? 0 : Q.numel() / (n * n);
    const Tensor all = Q.reshape({members, n, n});
    for (int64_t i = 0; i < members; ++i) {
        if (!priv_ellipsoid_full_dim_certificate(all.slice(0, i, i + 1).reshape({n, n}))) {
            return false;
        }
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Ellipsoid::is_full_dim(Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol, Q_);
    }

    // 1. the numerical rank
    const bool full = priv_is_full_dim_tolerance(*this, tol ? resolve_tol(tol, Q_.dtype()) : tol_);
    // 2. checked: a true only with the Cholesky certificate of every member
    return full && (!linprog_checked() || aux_proved(Q_, dim()));
}

bool Ellipsoid::is_full_dim_impl(Tol tol) const { return is_full_dim(tol); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
