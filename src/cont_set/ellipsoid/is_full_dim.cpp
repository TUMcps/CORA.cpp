// is_full_dim - whether an ellipsoid has a nonempty interior
//
// The ellipsoid is full-dimensional if Q has rank n, where singular values up to tol times the
// largest count as zero. The empty ellipsoid is not. For a batch the answer is true if every member
// is.
//
// Syntax:
//           res = E.is_full_dim();
//           res = E.is_full_dim(tol);
//
// Inputs:
//           E - ellipsoid of dimension n
//           tol - relative size below which a singular value of Q is zero; optional, default: the
//             tolerance of E
//
// Outputs:
//           res - true if the rank of Q is n
//
// See also: is_bounded, generators

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@ellipsoid/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::is_full_dim are wrong.
void aux_check_inputs(const Tol &tol, const Tensor &Q) { check_tol(tol, Q.dtype(), "is_full_dim"); }

} // namespace


// ===========================================  MAIN  =========================================== //

bool Ellipsoid::is_full_dim(Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol, Q_);
    }

    // 1. tolerance
    const double t = tol ? resolve_tol(tol, Q_.dtype()) : tol_;

    // 2. empty: no
    if (priv_is_empty(*this)) {
        return false;
    }
    // 3. full rank
    const Tensor full = priv_rank(Q_, t).equal(Q_.ones_like({1, 1}) * double(dim()));
    // 4. all members
    return full.reshape({full.numel()}).all(0).item() != 0.0;
}

bool Ellipsoid::is_full_dim_impl(Tol tol) const { return is_full_dim(tol); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
