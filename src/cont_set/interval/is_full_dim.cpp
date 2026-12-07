// is_full_dim - whether a box has a nonempty interior, as CORA's interval.isFullDim
//
// The comparison is within_tol.
//
// Syntax:
//           bool b = I.is_full_dim();
//           bool b = I.is_full_dim(tol);
//
// Inputs:
//           tol - how close to zero a radius may be; default: the repository tolerance
//
// Outputs:
//           b - false for an empty interval, else true if no radius is within tol of zero (a mask)
//
// See also: is_bounded, isequal

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@interval/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_present.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/within_tol.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::is_full_dim are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &inf) {
    check_tol(tol_arg, inf.dtype(), "is_full_dim");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask Interval::is_full_dim(Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, inf_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, inf_.dtype());

    // 2. half-widths
    const Tensor r = half_width();
    // 3. no radius within tol of zero, and not empty
    const Tensor wide = r.ones_like() - within_tol(r, r.zeros_like(), tol);
    // 4. the mask
    return Mask(priv_all_entries(wide, *this).minimum(priv_present(*this)));
}

bool Interval::is_full_dim_impl(Tol tol) const { return is_full_dim(tol).all(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
