// is_full_dim - whether a set has a nonempty interior, as CORA's contSet.isFullDim
//
// Syntax:
//           res = S.is_full_dim();
//           res = S.is_full_dim(tol);
//
// Inputs:
//           S - set
//           tol - relaxes the width or rank test of the class; default: the repository tolerance
//
// Outputs:
//           res - true if the set is not contained in a lower-dimensional subspace
//
// See also: is_bounded, Interval::is_full_dim, Zonotope::is_full_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_noops.h"
#include "cora/cont_set/cont_set.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::is_full_dim are wrong.
void aux_check_inputs(const Tol &tol, const Tensor &center_impl) {
    check_tol(tol, center_impl.dtype(), "is_full_dim");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool ContSet::is_full_dim(Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol, center_impl());
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return is_full_dim_impl(tol);
}

bool ContSet::is_full_dim_impl(Tol) const { priv_noops("is_full_dim", *this); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
