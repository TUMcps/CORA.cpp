// isequal - whether two ellipsoids are equal
//
// The shape matrices and the centers agree entrywise up to tol, or both ellipsoids are empty;
// ellipsoids of another dimension differ. For a batch the answer is whether every member agrees.
//
// Syntax:
//           res = E.isequal(S);
//           res = E.isequal(S, tol);
//
// Inputs:
//           E - ellipsoid
//           S - ellipsoid
//           tol - what counts as equal; optional, default: the smaller tolerance of the two
//             ellipsoids
//
// Outputs:
//           res - whether they are equal
//
// See also: is_bigger, Capsule::isequal

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"

#include <algorithm>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::isequal are wrong.
void aux_check_inputs(const Tol &tol_arg, double tol_, const Ellipsoid &S, const Tensor &Q) {
    check_tol(tol_arg ? tol_arg : Tol(std::min(tol_, S.tol())), Q.dtype(), "isequal");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Ellipsoid::isequal(const Ellipsoid &S, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, tol_, S, Q_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg ? tol_arg : Tol(std::min(tol_, S.tol())), Q_.dtype());

    // 2. another dimension
    if (dim() != S.dim()) {
        return false;
    }
    // 3. empty and nonempty differ; two empty ellipsoids are equal
    if (priv_is_empty(*this) || priv_is_empty(S)) {
        return priv_is_empty(*this) && priv_is_empty(S);
    }
    // 4. other shapes
    if (Q_.shape() != S.Q_.shape()) {
        return false;
    }
    // 5. equal centers and shapes
    return within_tol(Q_, S.Q_, tol).min().item() != 0.0 &&
           within_tol(q_, S.q_, tol).min().item() != 0.0;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
